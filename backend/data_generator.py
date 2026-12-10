"""Synthetic 1-year masked 11kV feeder meter generator and CSV parser.

Generates 365 days x 96 (15-minute) slots = 35,040 readings per masked 11kV feeder
with realistic utility load profiles, weather sensitivity, scheduled outages,
telemetry dropouts, and meter-freeze anomalies.
"""

from __future__ import annotations

import csv
import io
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

import numpy as np

SLOTS_PER_DAY = 96
DAYS_PER_YEAR = 365
TOTAL_SLOTS = SLOTS_PER_DAY * DAYS_PER_YEAR  # 35,040


@dataclass(frozen=True)
class FeederSpec:
    feeder_id: str
    substation_zone: str
    rated_kva: float
    power_factor: float
    archetype_hidden: str
    base_kw: float
    amplitude_kw: float
    mask_rate: float


# Masked feeder IDs conceal the underlying consumer mix, while rated MVA and
# anonymized meter telemetry are exposed to the forecasting system.
DEFAULT_FEEDER_SPECS: tuple[FeederSpec, ...] = (
    FeederSpec("FDR_11KV_01", "SUB_NORTH_A", 5000.0, 0.92, "Residential Urban", 1350.0, 1450.0, 0.045),
    FeederSpec("FDR_11KV_02", "SUB_NORTH_A", 6300.0, 0.94, "Commercial IT Park", 1750.0, 2150.0, 0.035),
    FeederSpec("FDR_11KV_03", "SUB_EAST_B", 5000.0, 0.89, "Industrial 2-Shift", 2100.0, 1250.0, 0.040),
    FeederSpec("FDR_11KV_04", "SUB_SOUTH_C", 3150.0, 0.86, "Agricultural Roster", 520.0, 1650.0, 0.075),
    FeederSpec("FDR_11KV_05", "SUB_CENTRAL_D", 5000.0, 0.95, "Hospital & Essential", 2450.0, 620.0, 0.025),
    FeederSpec("FDR_11KV_06", "SUB_WEST_E", 5000.0, 0.91, "Mixed Urban Retail", 1480.0, 1620.0, 0.055),
    FeederSpec("FDR_11KV_07", "SUB_EAST_B", 4000.0, 0.90, "Cold Storage & Logistics", 1680.0, 740.0, 0.038),
    FeederSpec("FDR_11KV_08", "SUB_SOUTH_C", 4000.0, 0.91, "Suburban Evening", 980.0, 1420.0, 0.060),
)


def _diurnal_shape(archetype: str, slot_idx: np.ndarray, is_weekend: np.ndarray) -> np.ndarray:
    """Return normalized [0..1.3] intraday shape for each 15-minute slot index (0..95)."""
    hour = (slot_idx * 15.0) / 60.0

    if archetype == "Residential Urban":
        morning = 0.45 * np.exp(-0.5 * ((hour - 8.25) / 1.4) ** 2)
        afternoon = 0.28 * np.exp(-0.5 * ((hour - 14.5) / 2.6) ** 2)
        evening = 0.98 * np.exp(-0.5 * ((hour - 20.5) / 2.1) ** 2)
        night_base = 0.14
        shape = night_base + morning + afternoon + evening
        shape = np.where(is_weekend, shape * 1.07 + 0.05 * np.exp(-0.5 * ((hour - 11.0) / 2.2) ** 2), shape)
        return shape

    if archetype == "Commercial IT Park":
        work_ramp = 0.96 / (1.0 + np.exp(-(hour - 8.0) * 1.8)) * (1.0 / (1.0 + np.exp((hour - 19.2) * 1.4)))
        lunch_dip = -0.09 * np.exp(-0.5 * ((hour - 13.25) / 0.65) ** 2)
        hvac_afternoon = 0.16 * np.exp(-0.5 * ((hour - 15.0) / 2.0) ** 2)
        shape = 0.12 + work_ramp + lunch_dip + hvac_afternoon
        shape = np.where(is_weekend, 0.22 + 0.18 * work_ramp, shape)
        return shape

    if archetype == "Industrial 2-Shift":
        shift1 = 0.86 / (1.0 + np.exp(-(hour - 6.0) * 2.4)) * (1.0 / (1.0 + np.exp((hour - 14.0) * 2.2)))
        shift2 = 0.82 / (1.0 + np.exp(-(hour - 14.2) * 2.4)) * (1.0 / (1.0 + np.exp((hour - 22.0) * 2.2)))
        changeover = -0.15 * np.exp(-0.5 * ((hour - 14.0) / 0.35) ** 2)
        shape = 0.20 + shift1 + shift2 + changeover
        shape = np.where(is_weekend, shape * 0.62, shape)
        return shape

    if archetype == "Agricultural Roster":
        # Utilities often supply 3-phase agricultural feeders in morning + late-night slots
        morning_pump = 0.95 * np.exp(-0.5 * ((hour - 7.0) / 1.8) ** 2)
        night_pump = 0.72 * np.exp(-0.5 * ((hour - 2.0) / 1.6) ** 2) + 0.35 * np.exp(-0.5 * ((hour - 23.0) / 1.0) ** 2)
        shape = 0.06 + morning_pump + night_pump
        return shape

    if archetype == "Hospital & Essential":
        day_bump = 0.55 * np.exp(-0.5 * ((hour - 13.0) / 4.2) ** 2)
        evening_bump = 0.25 * np.exp(-0.5 * ((hour - 19.5) / 2.2) ** 2)
        shape = 0.45 + day_bump + evening_bump
        shape = np.where(is_weekend, shape * 0.96, shape)
        return shape

    if archetype == "Mixed Urban Retail":
        midday = 0.62 * np.exp(-0.5 * ((hour - 13.0) / 2.8) ** 2)
        retail_eve = 0.95 * np.exp(-0.5 * ((hour - 19.75) / 2.2) ** 2)
        morning = 0.32 * np.exp(-0.5 * ((hour - 9.5) / 1.3) ** 2)
        shape = 0.16 + morning + midday + retail_eve
        shape = np.where(is_weekend, shape * 1.11, shape)
        return shape

    if archetype == "Cold Storage & Logistics":
        day_loading = 0.62 * np.exp(-0.5 * ((hour - 14.0) / 3.8) ** 2)
        dawn_dispatch = 0.45 * np.exp(-0.5 * ((hour - 5.5) / 1.4) ** 2)
        shape = 0.38 + day_loading + dawn_dispatch
        shape = np.where(is_weekend, shape * 0.88, shape)
        return shape

    # Suburban Evening
    morning = 0.38 * np.exp(-0.5 * ((hour - 7.75) / 1.3) ** 2)
    evening = 1.02 * np.exp(-0.5 * ((hour - 20.75) / 1.9) ** 2)
    shape = 0.11 + morning + evening
    shape = np.where(is_weekend, shape * 1.09, shape)
    return shape


def generate_yearly_dataset(
    seed: int = 42,
    start_date_str: str = "2025-12-10",
    extra_mask_rate: float = 0.0,
) -> dict[str, Any]:
    """Generate 1 full year (35,040 15-minute slots) of masked 11kV feeder telemetry."""
    rng = np.random.default_rng(seed)
    start_dt = datetime.strptime(start_date_str, "%Y-%m-%d")

    slot_indices = np.arange(TOTAL_SLOTS, dtype=np.int32)
    day_idx = slot_indices // SLOTS_PER_DAY
    slot_of_day = slot_indices % SLOTS_PER_DAY
    dow = (start_dt.weekday() + day_idx) % 7
    is_weekend = dow >= 5

    # Synthetic ambient temperature proxy (deg C): seasonal summer/winter + diurnal + weather waves
    annual_phase = 2.0 * np.pi * (day_idx - 150) / 365.0
    diurnal_temp = 5.5 * np.sin(2.0 * np.pi * (slot_of_day - 36) / SLOTS_PER_DAY)
    weather_wave = np.repeat(
        np.convolve(rng.normal(0.0, 2.2, DAYS_PER_YEAR + 6), np.ones(7) / 7.0, mode="valid")[:DAYS_PER_YEAR],
        SLOTS_PER_DAY,
    )
    ambient_temp_c = 26.5 + 8.5 * np.cos(annual_phase) + diurnal_temp + weather_wave

    timestamps: list[str] = [
        (start_dt + timedelta(minutes=15 * int(i))).strftime("%Y-%m-%dT%H:%M")
        for i in range(TOTAL_SLOTS)
    ]

    feeders_data: dict[str, dict[str, Any]] = {}
    for spec in DEFAULT_FEEDER_SPECS:
        rated_kw = spec.rated_kva * spec.power_factor
        diurnal = _diurnal_shape(spec.archetype_hidden, slot_of_day, is_weekend)

        # Seasonal load multiplier (summer cooling or agricultural irrigation shift)
        if spec.archetype_hidden in ("Residential Urban", "Commercial IT Park", "Mixed Urban Retail", "Suburban Evening"):
            seasonal = 1.0 + 0.16 * np.cos(annual_phase) + 0.014 * np.maximum(0.0, ambient_temp_c - 28.0)
        elif spec.archetype_hidden == "Agricultural Roster":
            seasonal = 1.0 + 0.25 * np.sin(2.0 * np.pi * (day_idx - 20) / 365.0)
        else:
            seasonal = 1.0 + 0.07 * np.cos(annual_phase)

        # Slow multi-month organic load growth (+4% YoY)
        growth = 1.0 + 0.04 * (day_idx / DAYS_PER_YEAR)

        # Autocorrelated stochastic demand fluctuations (AR(1) noise)
        eps = rng.normal(0.0, 1.0, TOTAL_SLOTS)
        ar_noise = np.zeros(TOTAL_SLOTS, dtype=np.float64)
        rho = 0.82
        for t in range(1, TOTAL_SLOTS):
            ar_noise[t] = rho * ar_noise[t - 1] + eps[t]
        ar_noise = ar_noise * (0.025 * spec.amplitude_kw)

        raw_kw = (spec.base_kw + spec.amplitude_kw * diurnal) * seasonal * growth + ar_noise
        # Clamp within realistic meter bounds [40 kW .. 108% rated_kw]
        true_kw = np.clip(raw_kw, 40.0, rated_kw * 1.08)
        true_kw = np.round(true_kw, 2)

        # Construct masked meter readings:
        # 1) Scattered single-slot dropouts
        # 2) Multi-slot communication outage blocks (4 to 20 slots)
        # 3) Meter freeze flatline runs (rare 8-16 slots repeating stale reading)
        effective_mask_rate = min(0.35, spec.mask_rate + extra_mask_rate)
        is_masked = np.zeros(TOTAL_SLOTS, dtype=bool)

        scatter_prob = effective_mask_rate * 0.45
        is_masked |= rng.random(TOTAL_SLOTS) < scatter_prob

        num_blocks = max(6, int((effective_mask_rate * 0.55 * TOTAL_SLOTS) / 10))
        for _ in range(num_blocks):
            start_b = int(rng.integers(0, TOTAL_SLOTS - 24))
            length_b = int(rng.integers(4, 21))
            is_masked[start_b : start_b + length_b] = True

        # Keep the final 24h mostly unmasked? No, keep realistic masking even near the end,
        # except ensure at least slot 0 has a valid reading or imputer handles edge slots cleanly.
        masked_kw = true_kw.copy()
        masked_kw[is_masked] = np.nan

        # Inject a couple of meter-freeze glitches (detected via flatline detector)
        freeze_starts = rng.integers(100, TOTAL_SLOTS - 200, size=3)
        for fs in freeze_starts:
            flen = int(rng.integers(8, 14))
            val = float(true_kw[max(0, int(fs) - 1)])
            masked_kw[fs : fs + flen] = val
            # Mark ground-truth freeze mask only in metadata? Actually keep masked_kw as frozen values
            # so our imputer demonstrates catching frozen meters too!

        feeders_data[spec.feeder_id] = {
            "feeder_id": spec.feeder_id,
            "substation_zone": spec.substation_zone,
            "rated_kva": spec.rated_kva,
            "power_factor": spec.power_factor,
            "rated_kw": round(rated_kw, 2),
            "true_archetype": spec.archetype_hidden,
            "masked_kw": masked_kw,
            "true_kw": true_kw,
            "explicit_mask": is_masked,
        }

    return {
        "source": "Synthetic 1-Year Masked 11kV Telemetry (35,040 slots/feeder)",
        "start_date": start_date_str,
        "timestamps": timestamps,
        "ambient_temp_c": np.round(ambient_temp_c, 2),
        "feeders": feeders_data,
        "has_ground_truth": True,
    }


def _parse_kw_value(raw: str) -> float:
    text = (raw or "").strip().replace(",", "")
    if not text or text.upper() in {"NA", "N/A", "NULL", "NONE", "NAN", "MASK", "MASKED", "ERR", "-"}:
        return float("nan")
    val = float(text)
    if not np.isfinite(val) or val < 0:
        return float("nan")
    return val


def _parse_timestamp_str(raw_ts: str) -> datetime:
    text = raw_ts.strip().rstrip("Z")
    for candidate in (text, text.replace(" ", "T")):
        try:
            dt = datetime.fromisoformat(candidate)
            # Snap to nearest 15-minute boundary
            mins = (dt.minute // 15) * 15
            return dt.replace(minute=mins, second=0, microsecond=0, tzinfo=None)
        except ValueError:
            pass
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y/%m/%d %H:%M", "%d-%m-%Y %H:%M", "%d/%m/%Y %H:%M"):
        try:
            dt = datetime.strptime(text, fmt)
            mins = (dt.minute // 15) * 15
            return dt.replace(minute=mins, second=0, microsecond=0)
        except ValueError:
            continue
    raise ValueError(f"Unrecognized timestamp format: '{raw_ts}'")


def parse_uploaded_csv(csv_text: str) -> dict[str, Any]:
    """Parse user-uploaded CSV of masked 11kV feeder meter readings.

    Supported columns (case-insensitive aliases):
    - timestamp / datetime / time  (or date + slot)
    - feeder_id / feeder / meter_id (optional; defaults to FDR_UPLOAD_01)
    - load_kw / demand_kw / kw / value  (or load_mw / mw -> multiplied by 1000)
    - rated_kva / capacity_kw (optional)
    - is_masked / masked (optional 0/1/true)
    """
    reader = csv.DictReader(io.StringIO(csv_text.strip()))
    if not reader.fieldnames:
        raise ValueError("CSV file is empty or missing a header row.")

    cols = {c.strip().lower(): c for c in reader.fieldnames if c}

    def pick(*names: str) -> str | None:
        for name in names:
            if name in cols:
                return cols[name]
        return None

    ts_col = pick("timestamp", "datetime", "time", "ts")
    date_col = pick("date")
    slot_col = pick("slot", "slot_idx", "block", "interval")
    feeder_col = pick("feeder_id", "feeder", "meter_id", "id")
    kw_col = pick("load_kw", "demand_kw", "kw", "reading_kw", "value", "load")
    mw_col = pick("load_mw", "demand_mw", "mw")
    mask_col = pick("is_masked", "masked", "mask")
    cap_col = pick("rated_kw", "capacity_kw", "rated_kva")
    temp_col = pick("temp_c", "temperature", "temp")

    if not kw_col and not mw_col:
        raise ValueError("CSV must contain a demand column such as 'load_kw', 'demand_kw', 'kw', or 'load_mw'.")
    if not ts_col and not (date_col and slot_col):
        raise ValueError("CSV must contain a 'timestamp' column (or both 'date' and 'slot' columns).")

    per_feeder_rows: dict[str, list[tuple[datetime, float, float | None, float | None]]] = {}

    for row in reader:
        fid = (row[feeder_col].strip() if feeder_col and row[feeder_col] else "FDR_UPLOAD_01") or "FDR_UPLOAD_01"
        if ts_col:
            dt = _parse_timestamp_str(row[ts_col])
        else:
            d_str = row[date_col].strip()  # type: ignore[index]
            s_val = int(float(row[slot_col]))  # type: ignore[index]
            # Support 1-based (1..96) or 0-based (0..95) slots
            zero_slot = s_val - 1 if 1 <= s_val <= 96 else s_val
            dt = datetime.strptime(d_str[:10], "%Y-%m-%d") + timedelta(minutes=15 * zero_slot)

        val_kw = float("nan")
        if mask_col and (row[mask_col] or "").strip().lower() in {"1", "true", "yes", "masked", "y"}:
            val_kw = float("nan")
        elif kw_col:
            val_kw = _parse_kw_value(row[kw_col])
        elif mw_col:
            mw_v = _parse_kw_value(row[mw_col])
            val_kw = mw_v * 1000.0 if not np.isnan(mw_v) else float("nan")

        cap_v: float | None = None
        if cap_col and (row[cap_col] or "").strip():
            try:
                cap_v = float(row[cap_col])
                if cap_col.lower() == "rated_kva":
                    cap_v *= 0.90
            except ValueError:
                cap_v = None

        temp_v: float | None = None
        if temp_col and (row[temp_col] or "").strip():
            try:
                temp_v = float(row[temp_col])
            except ValueError:
                temp_v = None

        per_feeder_rows.setdefault(fid, []).append((dt, val_kw, cap_v, temp_v))

    if not per_feeder_rows:
        raise ValueError("No valid data rows were found in the CSV.")

    # Build a uniform 15-minute grid from min to max timestamp so omitted rows become masked NaNs
    raw_dts = [item[0] for rows in per_feeder_rows.values() for item in rows]
    min_dt, max_dt = min(raw_dts), max(raw_dts)
    total_steps = int((max_dt - min_dt).total_seconds() // 900) + 1
    if total_steps < 96 * 14:
        raise ValueError(
            f"Uploaded CSV spans only {total_steps} 15-min slots. Provide at least 14 days (1,344 slots) for training and backtesting."
        )
    if total_steps > 366 * 96:
        raise ValueError("Uploaded CSV exceeds 1 year (366 days) of 15-minute slots.")

    all_dts = [min_dt + timedelta(minutes=15 * i) for i in range(total_steps)]
    dt_to_idx = {dt: idx for idx, dt in enumerate(all_dts)}
    n_slots = len(all_dts)
    timestamps = [dt.strftime("%Y-%m-%dT%H:%M") for dt in all_dts]

    ambient_temp_c = np.full(n_slots, np.nan, dtype=np.float64)
    feeders_data: dict[str, dict[str, Any]] = {}

    for fid, rows in per_feeder_rows.items():
        arr = np.full(n_slots, np.nan, dtype=np.float64)
        cap_candidates: list[float] = []
        for dt, val_kw, cap_v, temp_v in rows:
            idx = dt_to_idx[dt]
            arr[idx] = val_kw
            if cap_v is not None:
                cap_candidates.append(cap_v)
            if temp_v is not None and np.isnan(ambient_temp_c[idx]):
                ambient_temp_c[idx] = temp_v

        valid_vals = arr[~np.isnan(arr)]
        peak_obs = float(np.nanpercentile(valid_vals, 99)) if len(valid_vals) > 0 else 3000.0
        rated_kw = float(np.median(cap_candidates)) if cap_candidates else round(max(1000.0, peak_obs * 1.18), 2)
        rated_kva = round(rated_kw / 0.90, 2)

        feeders_data[fid] = {
            "feeder_id": fid,
            "substation_zone": "UPLOADED_GRID",
            "rated_kva": rated_kva,
            "power_factor": 0.90,
            "rated_kw": round(rated_kw, 2),
            "true_archetype": "Uploaded Feeder",
            "masked_kw": arr,
            "true_kw": None,
            "explicit_mask": np.isnan(arr),
        }

    # Fill missing temperature proxy synthetically if not provided in CSV
    if np.all(np.isnan(ambient_temp_c)):
        day_idx = np.arange(n_slots) // SLOTS_PER_DAY
        slot_of_day = np.arange(n_slots) % SLOTS_PER_DAY
        ambient_temp_c = 26.0 + 7.0 * np.cos(2.0 * np.pi * (day_idx - 150) / 365.0) + 5.0 * np.sin(
            2.0 * np.pi * (slot_of_day - 36) / SLOTS_PER_DAY
        )
    else:
        valid_t = ~np.isnan(ambient_temp_c)
        ambient_temp_c = np.interp(np.arange(n_slots), np.flatnonzero(valid_t), ambient_temp_c[valid_t])

    return {
        "source": f"Uploaded CSV ({len(feeders_data)} feeders, {n_slots:,} slots)",
        "start_date": all_dts[0].strftime("%Y-%m-%d"),
        "timestamps": timestamps,
        "ambient_temp_c": np.round(ambient_temp_c, 2),
        "feeders": feeders_data,
        "has_ground_truth": False,
    }
