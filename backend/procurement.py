"""15-minute utility power procurement, ToD DAM pricing, BESS peak-shaving & overload risk engine."""

from __future__ import annotations

from typing import Any

import numpy as np

SLOTS_PER_DAY = 96


def build_tod_dam_curve(base_dam_rate: float, use_tod_pricing: bool = True) -> np.ndarray:
    """Return 96-slot Time-of-Day (ToD) Day-Ahead Market price curve (INR/MWh)."""
    if not use_tod_pricing:
        return np.full(SLOTS_PER_DAY, float(base_dam_rate), dtype=np.float64)

    slots = np.arange(SLOTS_PER_DAY, dtype=np.float64)
    hour = (slots * 15.0) / 60.0

    # Off-peak night discount, midday solar depression, steep evening peak surge
    mult = np.full(SLOTS_PER_DAY, 0.88, dtype=np.float64)
    mult += 0.22 * np.exp(-0.5 * ((hour - 8.25) / 1.5) ** 2)    # morning ramp
    mult -= 0.14 * np.exp(-0.5 * ((hour - 13.0) / 2.2) ** 2)    # solar midday dip
    mult += 0.56 * np.exp(-0.5 * ((hour - 19.75) / 2.0) ** 2)   # evening peak surge
    mult -= 0.12 * np.exp(-0.5 * ((hour - 2.75) / 2.0) ** 2)    # deep night trough

    # Normalize so daily mean equals base_dam_rate
    mult = mult / np.mean(mult)
    return np.round(mult * float(base_dam_rate), 1)


def _simulate_bess_dispatch(
    p50_mw: np.ndarray,
    base_ppa_mw: float,
    dam_prices: np.ndarray,
    capacity_mwh: float,
    power_mw: float,
    efficiency: float = 0.88,
    initial_soc_pct: float = 25.0,
) -> dict[str, np.ndarray]:
    """Simulate 96-slot BESS arbitrage & peak-shaving with strict SoC and efficiency bounds."""
    n = len(p50_mw)
    dispatch_mw = np.zeros(n, dtype=np.float64)  # + = discharge (shaves demand), - = charge (adds load)
    soc_pct = np.full(n, float(initial_soc_pct), dtype=np.float64)

    if capacity_mwh <= 0.01 or power_mw <= 0.01:
        return {"dispatch_mw": dispatch_mw, "soc_pct": soc_pct}

    dt = 0.25
    eta = float(np.sqrt(np.clip(efficiency, 0.5, 0.99)))
    min_soc = 0.10 * capacity_mwh
    max_soc = 0.95 * capacity_mwh
    soc = float(np.clip((initial_soc_pct / 100.0) * capacity_mwh, min_soc, max_soc))

    low_price_thresh = float(np.percentile(dam_prices, 40))
    high_price_thresh = float(np.percentile(dam_prices, 78))
    peak_shave_thresh = float(np.percentile(p50_mw, 84))
    charge_ceiling_mw = float(np.max(p50_mw)) * 0.94

    for i in range(n):
        price = dam_prices[i]
        load = p50_mw[i]

        if (price <= low_price_thresh or load < base_ppa_mw) and load < charge_ceiling_mw and soc < max_soc - 1e-6:
            # Charge from grid/PPA surplus without exceeding peak-shaving ceiling
            headroom_mwh = max_soc - soc
            max_grid_charge_mw = headroom_mwh / (dt * eta)
            grid_room_mw = max(0.0, charge_ceiling_mw - load)
            charge_mw = min(power_mw, max_grid_charge_mw, grid_room_mw)
            if charge_mw > 0.01:
                soc += charge_mw * dt * eta
                dispatch_mw[i] = -charge_mw
        elif (price >= high_price_thresh or load >= peak_shave_thresh) and soc > min_soc + 1e-6:
            # Discharge to shave expensive evening peak & ToD surge demand
            avail_mwh = soc - min_soc
            max_grid_discharge_mw = (avail_mwh * eta) / dt
            shave_cap = max(0.0, load - base_ppa_mw)
            discharge_mw = min(power_mw, max_grid_discharge_mw, shave_cap if shave_cap > 0.05 else power_mw * 0.5)
            soc -= (discharge_mw * dt) / eta
            dispatch_mw[i] = discharge_mw

        soc = float(np.clip(soc, min_soc, max_soc))
        soc_pct[i] = (soc / capacity_mwh) * 100.0

    return {"dispatch_mw": dispatch_mw, "soc_pct": soc_pct}


def compute_procurement_plan(
    feeder_results: dict[str, dict[str, Any]],
    selected_feeders: list[str] | None = None,
    day_offset: int = 0,
    confidence_tier: str = "p75",
    base_ppa_mw: float | None = None,
    ppa_rate_per_mwh: float = 4200.0,
    dam_rate_per_mwh: float = 5400.0,
    dsm_penalty_per_mwh: float = 9200.0,
    use_tod_pricing: bool = True,
    bess_capacity_mwh: float = 6.0,
    bess_power_mw: float = 2.0,
    bess_efficiency: float = 0.88,
) -> dict[str, Any]:
    """Compute 96-slot (24h) supply schedule with ToD DAM prices, BESS dispatch, alerts, and savings."""
    if not feeder_results:
        raise ValueError("No feeders available for procurement planning.")

    chosen_ids = [fid for fid in (selected_feeders or list(feeder_results.keys())) if fid in feeder_results]
    if not chosen_ids:
        chosen_ids = list(feeder_results.keys())

    tier_key_map = {"p50": "p50_kw", "p75": "p75_kw", "p90": "p90_kw"}
    target_key = tier_key_map.get(confidence_tier.lower(), "p75_kw")

    first_f = feeder_results[chosen_ids[0]]
    horizon_days = int(first_f["forecast"]["horizon_days"])
    day_offset = max(0, min(day_offset, horizon_days - 1))
    sl = slice(day_offset * SLOTS_PER_DAY, (day_offset + 1) * SLOTS_PER_DAY)

    timestamps = first_f["forecast"]["timestamps"][sl]

    agg_p10_kw = np.zeros(SLOTS_PER_DAY, dtype=np.float64)
    agg_p50_kw = np.zeros(SLOTS_PER_DAY, dtype=np.float64)
    agg_p75_kw = np.zeros(SLOTS_PER_DAY, dtype=np.float64)
    agg_p90_kw = np.zeros(SLOTS_PER_DAY, dtype=np.float64)
    agg_target_kw = np.zeros(SLOTS_PER_DAY, dtype=np.float64)
    agg_naive_kw = np.zeros(SLOTS_PER_DAY, dtype=np.float64)
    agg_rated_kw = 0.0

    feeder_alerts: list[dict[str, Any]] = []
    for fid in chosen_ids:
        fr = feeder_results[fid]
        fc = fr["forecast"]
        p10 = np.array(fc["p10_kw"][sl], dtype=np.float64)
        p50 = np.array(fc["p50_kw"][sl], dtype=np.float64)
        p75 = np.array(fc["p75_kw"][sl], dtype=np.float64)
        p90 = np.array(fc["p90_kw"][sl], dtype=np.float64)
        target = np.array(fc[target_key][sl], dtype=np.float64)

        agg_p10_kw += p10
        agg_p50_kw += p50
        agg_p75_kw += p75
        agg_p90_kw += p90
        agg_target_kw += target
        agg_rated_kw += float(fr["rated_kw"])

        hist = fr["_imputed_kw"]
        n_hist = len(hist)
        ref_start = max(0, n_hist - (7 - (day_offset % 7)) * SLOTS_PER_DAY)
        ref_end = ref_start + SLOTS_PER_DAY
        agg_naive_kw += hist[ref_start:ref_end] if ref_end <= n_hist else hist[-SLOTS_PER_DAY:]

        rated = float(fr["rated_kw"])
        peak_p50 = float(np.max(p50))
        peak_p90 = float(np.max(p90))
        peak_slot = int(np.argmax(p90))
        peak_time = timestamps[peak_slot][11:16]
        load_pct_p50 = (peak_p50 / max(rated, 1.0)) * 100.0
        load_pct_p90 = (peak_p90 / max(rated, 1.0)) * 100.0
        max_ramp_kw = float(np.max(np.abs(np.diff(p50)))) if len(p50) > 1 else 0.0

        risk_level = "NOMINAL"
        if load_pct_p90 >= 95.0 or load_pct_p50 >= 90.0:
            risk_level = "CRITICAL"
        elif load_pct_p90 >= 85.0 or load_pct_p50 >= 80.0:
            risk_level = "ELEVATED"

        feeder_alerts.append({
            "feeder_id": fid,
            "substation_zone": fr["substation_zone"],
            "inferred_archetype": fr["profile"]["inferred_archetype"],
            "rated_kw": round(rated, 1),
            "forecast_peak_p50_kw": round(peak_p50, 1),
            "forecast_peak_p90_kw": round(peak_p90, 1),
            "peak_time": peak_time,
            "loading_pct_p50": round(load_pct_p50, 1),
            "loading_pct_p90": round(load_pct_p90, 1),
            "max_15m_ramp_kw": round(max_ramp_kw, 1),
            "energy_mwh": round(float(np.sum(p50) * 0.25 / 1000.0), 2),
            "risk_level": risk_level,
        })

    p10_mw = agg_p10_kw / 1000.0
    p50_mw = agg_p50_kw / 1000.0
    p90_mw = agg_p90_kw / 1000.0
    target_mw = agg_target_kw / 1000.0
    naive_mw = agg_naive_kw / 1000.0

    min_p50_mw = float(np.min(p50_mw))
    if base_ppa_mw is None:
        base_ppa_mw = round(max(0.5, min_p50_mw * 0.85), 2)
    else:
        base_ppa_mw = max(0.0, float(base_ppa_mw))

    dam_prices = build_tod_dam_curve(dam_rate_per_mwh, use_tod_pricing=use_tod_pricing)
    bess = _simulate_bess_dispatch(
        p50_mw,
        base_ppa_mw=base_ppa_mw,
        dam_prices=dam_prices,
        capacity_mwh=max(0.0, float(bess_capacity_mwh)),
        power_mw=max(0.0, float(bess_power_mw)),
        efficiency=float(bess_efficiency),
    )
    bess_disp_mw = bess["dispatch_mw"]
    bess_soc_pct = bess["soc_pct"]

    # Net grid demand after BESS peak-shaving (+discharge reduces grid need, -charge adds charging load)
    net_p50_mw = np.maximum(0.0, p50_mw - bess_disp_mw)
    net_target_mw = np.maximum(0.0, target_mw - bess_disp_mw)

    dam_bid_mw = np.maximum(0.0, net_p50_mw - base_ppa_mw)
    reserve_mw = np.maximum(0.0, net_target_mw - np.maximum(net_p50_mw, base_ppa_mw))
    total_scheduled_mw = base_ppa_mw + dam_bid_mw + reserve_mw

    slot_hours = 0.25
    demand_mwh_total = float(np.sum(p50_mw) * slot_hours)
    ppa_mwh_total = float(np.sum(np.full(SLOTS_PER_DAY, base_ppa_mw)) * slot_hours)
    dam_mwh_total = float(np.sum(dam_bid_mw) * slot_hours)
    reserve_mwh_total = float(np.sum(reserve_mw) * slot_hours)
    bess_discharged_mwh = float(np.sum(np.maximum(0.0, bess_disp_mw)) * slot_hours)

    net_p90_mw = np.maximum(0.0, p90_mw - bess_disp_mw)
    model_imbalance_mwh = float(
        np.sum(np.maximum(0.0, net_p50_mw - total_scheduled_mw)) * slot_hours
        + 0.25 * np.sum(np.maximum(0.0, net_p90_mw - total_scheduled_mw)) * slot_hours
    )
    model_surplus_mwh = float(np.sum(np.maximum(0.0, base_ppa_mw - net_p50_mw)) * slot_hours)

    # Naive baseline has no BESS optimization & pays slot-by-slot ToD DAM prices
    naive_dam_mw = np.maximum(0.0, naive_mw - base_ppa_mw)
    naive_shortfall_mw = np.maximum(0.0, p50_mw - np.maximum(base_ppa_mw, naive_mw)) + 0.25 * np.maximum(
        0.0, p90_mw - np.maximum(base_ppa_mw, naive_mw)
    )
    naive_surplus_mw = np.maximum(0.0, np.maximum(base_ppa_mw, naive_mw) - p50_mw)

    ppa_cost_val = float(ppa_mwh_total * ppa_rate_per_mwh)
    dam_cost_val = float(np.sum(dam_bid_mw * slot_hours * dam_prices))
    reserve_cost_val = float(np.sum(reserve_mw * slot_hours * (dam_prices * 0.22)))
    dsm_risk_cost_val = float(model_imbalance_mwh * dsm_penalty_per_mwh)
    surplus_cost_val = float(model_surplus_mwh * (ppa_rate_per_mwh * 0.20))

    naive_dam_cost_val = float(np.sum(naive_dam_mw * slot_hours * dam_prices))
    naive_dsm_cost_val = float(np.sum(naive_shortfall_mw * slot_hours) * dsm_penalty_per_mwh)
    naive_surplus_cost_val = float(np.sum(naive_surplus_mw * slot_hours * (dam_prices * 0.35)))

    plan_cost = ppa_cost_val + dam_cost_val + reserve_cost_val + dsm_risk_cost_val + surplus_cost_val
    naive_cost = ppa_cost_val + naive_dam_cost_val + naive_dsm_cost_val + naive_surplus_cost_val
    daily_savings = max(0.0, naive_cost - plan_cost)

    schedule_slots: list[dict[str, Any]] = []
    for i in range(SLOTS_PER_DAY):
        ts = timestamps[i]
        schedule_slots.append({
            "slot": i + 1,
            "time": ts[11:16],
            "timestamp": ts,
            "p10_mw": round(float(p10_mw[i]), 3),
            "p50_mw": round(float(p50_mw[i]), 3),
            "p90_mw": round(float(p90_mw[i]), 3),
            "net_p50_mw": round(float(net_p50_mw[i]), 3),
            "target_mw": round(float(target_mw[i]), 3),
            "base_ppa_mw": round(float(base_ppa_mw), 3),
            "dam_bid_mw": round(float(dam_bid_mw[i]), 3),
            "reserve_mw": round(float(reserve_mw[i]), 3),
            "total_bid_mw": round(float(total_scheduled_mw[i]), 3),
            "bess_mw": round(float(bess_disp_mw[i]), 3),
            "bess_soc_pct": round(float(bess_soc_pct[i]), 1),
            "dam_price_mwh": round(float(dam_prices[i]), 1),
            "energy_mwh": round(float(net_target_mw[i] * slot_hours), 3),
        })

    risk_rank = {"CRITICAL": 0, "ELEVATED": 1, "NOMINAL": 2}
    feeder_alerts.sort(key=lambda a: (risk_rank[a["risk_level"]], -a["loading_pct_p90"]))

    return {
        "date": timestamps[0][:10],
        "day_offset": day_offset,
        "confidence_tier": confidence_tier.upper(),
        "selected_feeders": chosen_ids,
        "fleet_rated_mw": round(agg_rated_kw / 1000.0, 2),
        "use_tod_pricing": use_tod_pricing,
        "bess_config": {
            "capacity_mwh": round(float(bess_capacity_mwh), 2),
            "power_mw": round(float(bess_power_mw), 2),
            "efficiency": round(float(bess_efficiency), 2),
        },
        "summary": {
            "peak_p50_mw": round(float(np.max(p50_mw)), 2),
            "net_peak_mw": round(float(np.max(net_p50_mw)), 2),
            "peak_shaved_mw": round(max(0.0, float(np.max(p50_mw) - np.max(net_p50_mw))), 2),
            "peak_p90_mw": round(float(np.max(p90_mw)), 2),
            "min_p50_mw": round(min_p50_mw, 2),
            "peak_time": timestamps[int(np.argmax(p50_mw))][11:16],
            "total_demand_mwh": round(demand_mwh_total, 2),
            "base_ppa_mw": round(float(base_ppa_mw), 2),
            "ppa_energy_mwh": round(ppa_mwh_total, 2),
            "dam_energy_mwh": round(dam_mwh_total, 2),
            "reserve_energy_mwh": round(reserve_mwh_total, 2),
            "bess_discharged_mwh": round(bess_discharged_mwh, 2),
            "planned_cost": round(plan_cost, 0),
            "naive_cost": round(naive_cost, 0),
            "daily_savings": round(daily_savings, 0),
            "annualized_savings": round(daily_savings * 365.0, 0),
            "critical_feeders": sum(1 for a in feeder_alerts if a["risk_level"] == "CRITICAL"),
            "elevated_feeders": sum(1 for a in feeder_alerts if a["risk_level"] == "ELEVATED"),
        },
        "cost_breakdown": {
            "ppa_cost": round(ppa_cost_val, 0),
            "dam_cost": round(dam_cost_val, 0),
            "reserve_cost": round(reserve_cost_val, 0),
            "dsm_risk_cost": round(dsm_risk_cost_val, 0),
            "surplus_cost": round(surplus_cost_val, 0),
            "naive_dam_cost": round(naive_dam_cost_val, 0),
            "naive_dsm_cost": round(naive_dsm_cost_val, 0),
            "naive_surplus_cost": round(naive_surplus_cost_val, 0),
        },
        "feeder_alerts": feeder_alerts,
        "schedule": schedule_slots,
    }


def compute_multiday_procurement_plan(
    feeder_results: dict[str, dict[str, Any]],
    selected_feeders: list[str] | None = None,
    confidence_tier: str = "p75",
    base_ppa_mw: float | None = None,
    ppa_rate_per_mwh: float = 4200.0,
    dam_rate_per_mwh: float = 5400.0,
    dsm_penalty_per_mwh: float = 9200.0,
    use_tod_pricing: bool = True,
    bess_capacity_mwh: float = 6.0,
    bess_power_mw: float = 2.0,
    bess_efficiency: float = 0.88,
) -> list[dict[str, Any]]:
    """Compute full 7-day (672-slot) procurement schedule across the entire forecast horizon."""
    first_f = next(iter(feeder_results.values()))
    horizon_days = int(first_f["forecast"]["horizon_days"])
    rows: list[dict[str, Any]] = []
    for d in range(horizon_days):
        day_plan = compute_procurement_plan(
            feeder_results,
            selected_feeders=selected_feeders,
            day_offset=d,
            confidence_tier=confidence_tier,
            base_ppa_mw=base_ppa_mw,
            ppa_rate_per_mwh=ppa_rate_per_mwh,
            dam_rate_per_mwh=dam_rate_per_mwh,
            dsm_penalty_per_mwh=dsm_penalty_per_mwh,
            use_tod_pricing=use_tod_pricing,
            bess_capacity_mwh=bess_capacity_mwh,
            bess_power_mw=bess_power_mw,
            bess_efficiency=bess_efficiency,
        )
        for item in day_plan["schedule"]:
            item_copy = dict(item)
            item_copy["day_index"] = d + 1
            item_copy["date"] = day_plan["date"]
            rows.append(item_copy)
    return rows
