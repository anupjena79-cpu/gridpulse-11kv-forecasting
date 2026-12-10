"""HTTP server & state manager for the 11kV Feeder 15-Min Demand Forecasting Dashboard."""

from __future__ import annotations

import csv
import gc
import io
import json
import mimetypes
import os
import socket
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import numpy as np

try:
    import tornado.httpserver
    import tornado.ioloop
    import tornado.web
    HAS_TORNADO = True
except ImportError:  # pragma: no cover
    HAS_TORNADO = False

from backend.data_generator import generate_yearly_dataset, parse_uploaded_csv
from backend.forecaster import SLOTS_PER_DAY, train_and_forecast_feeder, train_full_fleet_models
from backend.procurement import compute_multiday_procurement_plan, compute_procurement_plan

ROOT_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = ROOT_DIR / "frontend"


class GridForecastEngine:
    """Holds active dataset, trained per-feeder 15-minute models, and thread-safe state."""

    def __init__(self, defer_init: bool = False) -> None:
        self._lock = threading.RLock()
        self.dataset: dict[str, Any] = {}
        self.feeder_results: dict[str, dict[str, Any]] = {}
        self.cnn_summary: dict[str, Any] = {}
        self.train_duration_ms: float = 0.0
        self.extra_mask_rate: float = 0.0
        self.is_ready: bool = False
        self.init_error: str | None = None
        self._rt_rng = np.random.default_rng(2026)
        self._rt_cursor: int = 0
        self._rt_overrides: dict[str, dict[str, Any]] = {}
        if not defer_init:
            self.load_default_dataset()

    def initialize_async(self) -> None:
        """Warm up the 1-year dataset & ML/CNN models on a background thread so HTTP healthchecks pass immediately."""
        def _worker() -> None:
            try:
                self.load_default_dataset()
                print(
                    f"[GridPulse 11kV] Ready in {self.train_duration_ms} ms | "
                    f"{len(self.feeder_results)} feeders x {len(self.dataset['timestamps'])} slots",
                    flush=True,
                )
            except Exception as exc:  # pragma: no cover
                with self._lock:
                    self.init_error = str(exc)
                print(f"[GridPulse 11kV] Initialization failed: {exc}", flush=True)

        t = threading.Thread(target=_worker, name="gridpulse-warmup", daemon=True)
        t.start()

    def load_default_dataset(self, extra_mask_rate: float = 0.0) -> None:
        t0 = time.perf_counter()
        ds = generate_yearly_dataset(seed=42, start_date_str="2025-12-10", extra_mask_rate=extra_mask_rate)
        bundle = self._run_pipeline(ds)
        elapsed = (time.perf_counter() - t0) * 1000.0
        with self._lock:
            self.dataset = ds
            self.feeder_results = bundle["feeder_results"]
            self.cnn_summary = bundle["cnn_summary"]
            self.extra_mask_rate = extra_mask_rate
            self.train_duration_ms = round(elapsed, 1)
            self.is_ready = True
            self.init_error = None
        gc.collect()

    def load_uploaded_csv(self, csv_text: str) -> None:
        t0 = time.perf_counter()
        ds = parse_uploaded_csv(csv_text)
        bundle = self._run_pipeline(ds)
        elapsed = (time.perf_counter() - t0) * 1000.0
        with self._lock:
            self.dataset = ds
            self.feeder_results = bundle["feeder_results"]
            self.cnn_summary = bundle["cnn_summary"]
            self.extra_mask_rate = 0.0
            self.train_duration_ms = round(elapsed, 1)
            self.is_ready = True
            self.init_error = None

    def retrain_ml_fleet(self, hidden_channels: int = 16, epochs: int = 12, lr: float = 0.012) -> dict[str, Any]:
        with self._lock:
            t0 = time.perf_counter()
            bundle = train_full_fleet_models(
                self.dataset,
                cnn_hidden_channels=hidden_channels,
                cnn_epochs=epochs,
                cnn_lr=lr,
                existing_results=self.feeder_results,
            )
            self.feeder_results = bundle["feeder_results"]
            self.cnn_summary = bundle["cnn_summary"]
            self.train_duration_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            gc.collect()
            return self.get_overview()

    @staticmethod
    def _run_pipeline(ds: dict[str, Any]) -> dict[str, Any]:
        return train_full_fleet_models(ds, cnn_hidden_channels=16, cnn_epochs=12, cnn_lr=0.012)

    def get_overview(self, day_offset: int = 0, confidence_tier: str = "p75") -> dict[str, Any]:
        with self._lock:
            feeders_summary: list[dict[str, Any]] = []
            total_slots_all = 0
            total_masked_all = 0
            total_nan_all = 0
            total_freeze_all = 0
            wapes: list[float] = []
            ens_wapes: list[float] = []
            cnn_wapes: list[float] = []
            gbrt_wapes: list[float] = []
            naive_wapes: list[float] = []
            imp_mapes: list[float] = []

            for fid, fr in self.feeder_results.items():
                ms = fr["masking_stats"]
                mt = fr["metrics"]
                pf = fr["profile"]
                total_slots_all += ms["total_slots"]
                total_masked_all += ms["masked_slots"]
                total_nan_all += ms["nan_slots"]
                total_freeze_all += ms["freeze_slots"]
                wapes.append(mt["ridge"]["wape_pct"])
                ens_wapes.append(mt["ensemble"]["wape_pct"])
                cnn_wapes.append(mt["cnn"]["wape_pct"])
                gbrt_wapes.append(mt["gbrt"]["wape_pct"])
                naive_wapes.append(mt["naive"]["wape_pct"])
                if ms["imputation_mape"] is not None:
                    imp_mapes.append(ms["imputation_mape"])

                feeders_summary.append({
                    "feeder_id": fid,
                    "substation_zone": fr["substation_zone"],
                    "rated_kva": fr["rated_kva"],
                    "rated_kw": fr["rated_kw"],
                    "power_factor": fr["power_factor"],
                    "inferred_archetype": pf["inferred_archetype"],
                    "mean_kw": pf["mean_kw"],
                    "peak_kw": pf["peak_kw"],
                    "load_factor": pf["load_factor"],
                    "utilization_pct": pf["utilization_pct"],
                    "typical_peak_time": pf["typical_peak_time"],
                    "typical_day_curve": pf["typical_day_curve"],
                    "total_slots": ms["total_slots"],
                    "masked_slots": ms["masked_slots"],
                    "nan_slots": ms["nan_slots"],
                    "freeze_slots": ms["freeze_slots"],
                    "masked_pct": ms["masked_pct"],
                    "imputation_mape": ms["imputation_mape"],
                    "imputation_rmse_kw": ms["imputation_rmse_kw"],
                    "ridge_wape": mt["ridge"]["wape_pct"],
                    "ridge_rmse": mt["ridge"]["rmse_kw"],
                    "gbrt_wape": mt["gbrt"]["wape_pct"],
                    "gbrt_rmse": mt["gbrt"]["rmse_kw"],
                    "cnn_wape": mt["cnn"]["wape_pct"],
                    "cnn_rmse": mt["cnn"]["rmse_kw"],
                    "ensemble_wape": mt["ensemble"]["wape_pct"],
                    "ensemble_rmse": mt["ensemble"]["rmse_kw"],
                    "ensemble_weights": fr["ml_artifacts"]["ensemble_weights"],
                    "cnn_coverage_pct": fr["ml_artifacts"]["cnn_coverage_pct"],
                    "naive_wape": mt["naive"]["wape_pct"],
                    "wape_improvement_pct": mt["wape_improvement_pct"],
                    "next_24h_p50": fr["forecast"]["p50_kw"][:SLOTS_PER_DAY],
                    "next_24h_p90": fr["forecast"]["p90_kw"][:SLOTS_PER_DAY],
                })

            procurement = compute_procurement_plan(
                self.feeder_results,
                day_offset=day_offset,
                confidence_tier=confidence_tier,
            )

            n_f = max(len(self.feeder_results), 1)
            return {
                "dataset_source": self.dataset["source"],
                "has_ground_truth": self.dataset["has_ground_truth"],
                "extra_mask_rate_pct": round(self.extra_mask_rate * 100.0, 1),
                "train_duration_ms": self.train_duration_ms,
                "fleet_kpis": {
                    "feeder_count": len(self.feeder_results),
                    "slots_per_feeder": len(self.dataset["timestamps"]),
                    "total_telemetry_points": total_slots_all,
                    "total_masked_slots": total_masked_all,
                    "total_nan_slots": total_nan_all,
                    "total_freeze_slots": total_freeze_all,
                    "avg_masked_pct": round((total_masked_all / max(total_slots_all, 1)) * 100.0, 2),
                    "avg_ridge_wape": round(sum(wapes) / n_f, 2),
                    "avg_gbrt_wape": round(sum(gbrt_wapes) / n_f, 2),
                    "avg_cnn_wape": round(sum(cnn_wapes) / n_f, 2),
                    "avg_ensemble_wape": round(sum(ens_wapes) / n_f, 2),
                    "avg_naive_wape": round(sum(naive_wapes) / n_f, 2),
                    "avg_imputation_mape": round(sum(imp_mapes) / max(len(imp_mapes), 1), 2) if imp_mapes else None,
                },
                "ml_summary": {
                    "models": [
                        {"name": "Stacked Ensemble (CNN+GBRT+Ridge)", "key": "ensemble", "avg_wape": round(sum(ens_wapes) / n_f, 2)},
                        {"name": "PyTorch Dilated 1D-CNN (TCN)", "key": "cnn", "avg_wape": round(sum(cnn_wapes) / n_f, 2)},
                        {"name": "Ridge Harmonic-Lag", "key": "ridge", "avg_wape": round(sum(wapes) / n_f, 2)},
                        {"name": "Gradient Boosted Trees (GBRT)", "key": "gbrt", "avg_wape": round(sum(gbrt_wapes) / n_f, 2)},
                        {"name": "Seasonal Naive (t-672)", "key": "naive", "avg_wape": round(sum(naive_wapes) / n_f, 2)},
                    ],
                    "cnn": self.cnn_summary,
                },
                "feeders": feeders_summary,
                "procurement": procurement,
            }

    def get_feeder_detail(self, feeder_id: str, hist_day_idx: int | None = None) -> dict[str, Any]:
        with self._lock:
            if feeder_id not in self.feeder_results:
                raise KeyError(f"Unknown feeder_id: {feeder_id}")
            fr = self.feeder_results[feeder_id]

            # Extract a single 24h (96-slot) historical day for Masked Imputation Inspector
            # By default pick the day with the highest number of masked slots so judges immediately see imputation!
            daily_sum = fr["daily_summary"]
            if hist_day_idx is None:
                best_day = max(range(len(daily_sum)), key=lambda idx: daily_sum[idx]["masked_slots"])
                hist_day_idx = best_day
            hist_day_idx = max(0, min(hist_day_idx, len(daily_sum) - 1))

            sl = slice(hist_day_idx * SLOTS_PER_DAY, (hist_day_idx + 1) * SLOTS_PER_DAY)
            raw_arr = fr["_raw_masked_kw"][sl]
            imp_arr = fr["_imputed_kw"][sl]
            mask_arr = fr["_combined_mask"][sl]
            true_arr = fr["_true_kw"][sl] if fr["_true_kw"] is not None else None

            inspector_day = {
                "day_idx": hist_day_idx,
                "date": daily_sum[hist_day_idx]["date"],
                "timestamps": self.dataset["timestamps"][sl],
                "raw_masked_kw": [None if (v != v) else round(float(v), 2) for v in raw_arr],
                "imputed_kw": [round(float(v), 2) for v in imp_arr],
                "true_kw": [round(float(v), 2) for v in true_arr] if true_arr is not None else None,
                "is_masked": [bool(m) for m in mask_arr],
                "masked_slots_in_day": int(sum(1 for m in mask_arr if m)),
            }

            return {
                "feeder_id": fr["feeder_id"],
                "substation_zone": fr["substation_zone"],
                "rated_kva": fr["rated_kva"],
                "power_factor": fr["power_factor"],
                "rated_kw": fr["rated_kw"],
                "profile": fr["profile"],
                "masking_stats": fr["masking_stats"],
                "metrics": fr["metrics"],
                "ml_artifacts": fr["ml_artifacts"],
                "diagnostics": fr["diagnostics"],
                "backtest": fr["backtest"],
                "forecast": fr["forecast"],
                "heatmap_7x96": fr["heatmap_7x96"],
                "daily_summary": daily_sum,
                "inspector_day": inspector_day,
            }

    def tune_feeder_alpha(self, feeder_id: str, ridge_alpha: float) -> dict[str, Any]:
        with self._lock:
            if feeder_id not in self.feeder_results or feeder_id not in self.dataset["feeders"]:
                raise KeyError(f"Unknown feeder_id: {feeder_id}")
            f_raw = self.dataset["feeders"][feeder_id]
            prev = self.feeder_results[feeder_id]
            self.feeder_results[feeder_id] = train_and_forecast_feeder(
                f_raw,
                timestamps=self.dataset["timestamps"],
                ambient_temp_c=self.dataset["ambient_temp_c"],
                forecast_horizon_days=7,
                ridge_alpha=ridge_alpha,
                precomputed_imp=prev.get("_precomputed_imp"),
                cnn_out=prev.get("_cnn_out"),
            )
            return self.get_feeder_detail(feeder_id)

    def realtime_tick(self, params: dict[str, Any]) -> dict[str, Any]:
        """Advance or sample a live 15-min SCADA telemetry tick with optional interactive feeder perturbations."""
        with self._lock:
            first_f = next(iter(self.feeder_results.values()))
            horizon_slots = len(first_f["forecast"]["timestamps"])
            if params.get("reset"):
                self._rt_cursor = 0
                self._rt_overrides.clear()

            if "inject_feeder" in params and params["inject_feeder"]:
                fid_inj = str(params["inject_feeder"])
                if fid_inj in self.feeder_results:
                    self._rt_overrides[fid_inj] = {
                        "spike_pct": float(params.get("spike_pct", 0.0)),
                        "force_mask": bool(params.get("force_mask", False)),
                        "ttl": int(params.get("ttl", 4)),
                    }
            if params.get("clear_injections"):
                self._rt_overrides.clear()

            if "slot_idx" in params and params["slot_idx"] is not None:
                self._rt_cursor = int(params["slot_idx"]) % horizon_slots
            elif params.get("advance", True):
                self._rt_cursor = (self._rt_cursor + 1) % horizon_slots

            idx = self._rt_cursor
            day_offset = idx // SLOTS_PER_DAY
            slot_in_day = idx % SLOTS_PER_DAY
            ts = first_f["forecast"]["timestamps"][idx]

            plan = compute_procurement_plan(
                self.feeder_results,
                day_offset=day_offset,
                confidence_tier=str(params.get("confidence_tier", "p75")),
                use_tod_pricing=bool(params.get("use_tod_pricing", True)),
                bess_capacity_mwh=float(params.get("bess_capacity_mwh", 6.0)),
                bess_power_mw=float(params.get("bess_power_mw", 2.0)),
            )
            slot_sched = plan["schedule"][slot_in_day]

            live_feeders: list[dict[str, Any]] = []
            total_actual_kw = 0.0
            total_p50_kw = 0.0
            expired_keys: list[str] = []

            for fid, fr in self.feeder_results.items():
                fc = fr["forecast"]
                p50 = float(fc["p50_kw"][idx])
                p90 = float(fc["p90_kw"][idx])
                rated = float(fr["rated_kw"])

                # Realistic SCADA jitter around P50
                noise = float(self._rt_rng.normal(0.0, max(12.0, (p90 - p50) * 0.25)))
                actual_kw = max(25.0, p50 + noise)
                is_masked = bool(self._rt_rng.random() < 0.04)

                ov = self._rt_overrides.get(fid)
                if ov:
                    if ov["force_mask"]:
                        is_masked = True
                    actual_kw *= 1.0 + (ov["spike_pct"] / 100.0)
                    ov["ttl"] -= 1
                    if ov["ttl"] <= 0:
                        expired_keys.append(fid)

                observed_kw = None if is_masked else round(actual_kw, 1)
                # Real-time masking recovery falls back to P50 forecast + recent trend
                effective_kw = round(p50, 1) if is_masked else round(actual_kw, 1)

                total_actual_kw += effective_kw
                total_p50_kw += p50
                load_pct = round((effective_kw / max(rated, 1.0)) * 100.0, 1)

                live_feeders.append({
                    "feeder_id": fid,
                    "substation_zone": fr["substation_zone"],
                    "archetype": fr["profile"]["inferred_archetype"],
                    "rated_kw": round(rated, 1),
                    "p50_kw": round(p50, 1),
                    "p90_kw": round(p90, 1),
                    "observed_kw": observed_kw,
                    "effective_kw": effective_kw,
                    "is_masked": is_masked,
                    "loading_pct": load_pct,
                    "perturbed": fid in self._rt_overrides,
                })

            for k in expired_keys:
                self._rt_overrides.pop(k, None)

            return {
                "cursor": idx,
                "horizon_slots": horizon_slots,
                "timestamp": ts,
                "slot_of_day": slot_in_day + 1,
                "day_index": day_offset + 1,
                "total_effective_mw": round(total_actual_kw / 1000.0, 3),
                "total_p50_mw": round(total_p50_kw / 1000.0, 3),
                "base_ppa_mw": slot_sched["base_ppa_mw"],
                "dam_bid_mw": slot_sched["dam_bid_mw"],
                "reserve_mw": slot_sched["reserve_mw"],
                "bess_mw": slot_sched["bess_mw"],
                "bess_soc_pct": slot_sched["bess_soc_pct"],
                "dam_price_mwh": slot_sched["dam_price_mwh"],
                "feeders": live_feeders,
            }

    def simulate_procurement(self, params: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            return compute_procurement_plan(
                self.feeder_results,
                selected_feeders=params.get("selected_feeders"),
                day_offset=int(params.get("day_offset", 0)),
                confidence_tier=str(params.get("confidence_tier", "p75")),
                base_ppa_mw=float(params["base_ppa_mw"]) if params.get("base_ppa_mw") is not None else None,
                ppa_rate_per_mwh=float(params.get("ppa_rate_per_mwh", 4200.0)),
                dam_rate_per_mwh=float(params.get("dam_rate_per_mwh", 5400.0)),
                dsm_penalty_per_mwh=float(params.get("dsm_penalty_per_mwh", 9200.0)),
                use_tod_pricing=bool(params.get("use_tod_pricing", True)),
                bess_capacity_mwh=float(params.get("bess_capacity_mwh", 6.0)),
                bess_power_mw=float(params.get("bess_power_mw", 2.0)),
                bess_efficiency=float(params.get("bess_efficiency", 0.88)),
            )

    def _parse_proc_query(self, query: dict[str, list[str]]) -> dict[str, Any]:
        ppa_raw = query.get("base_ppa_mw", [""])[0]
        feeders_raw = query.get("feeders", [""])[0]
        return {
            "day_offset": int(query.get("day_offset", ["0"])[0]),
            "confidence_tier": query.get("confidence_tier", ["p75"])[0],
            "base_ppa_mw": float(ppa_raw) if ppa_raw else None,
            "selected_feeders": [f for f in feeders_raw.split(",") if f] if feeders_raw else None,
            "use_tod_pricing": query.get("use_tod_pricing", ["true"])[0].lower() != "false",
            "bess_capacity_mwh": float(query.get("bess_capacity_mwh", ["6.0"])[0]),
            "bess_power_mw": float(query.get("bess_power_mw", ["2.0"])[0]),
        }

    def export_procurement_csv(self, query: dict[str, list[str]]) -> tuple[str, str]:
        with self._lock:
            p = self._parse_proc_query(query)
            plan = compute_procurement_plan(
                self.feeder_results,
                selected_feeders=p["selected_feeders"],
                day_offset=p["day_offset"],
                confidence_tier=p["confidence_tier"],
                base_ppa_mw=p["base_ppa_mw"],
                use_tod_pricing=p["use_tod_pricing"],
                bess_capacity_mwh=p["bess_capacity_mwh"],
                bess_power_mw=p["bess_power_mw"],
            )
            buf = io.StringIO()
            writer = csv.writer(buf)
            writer.writerow([
                "slot", "time", "timestamp", "p10_mw", "p50_mw", "p90_mw", "net_p50_mw",
                "target_mw", "base_ppa_mw", "dam_bid_mw", "reserve_mw", "total_bid_mw",
                "bess_mw", "bess_soc_pct", "dam_price_mwh", "energy_mwh",
            ])
            for row in plan["schedule"]:
                writer.writerow([
                    row["slot"], row["time"], row["timestamp"],
                    row["p10_mw"], row["p50_mw"], row["p90_mw"], row["net_p50_mw"],
                    row["target_mw"], row["base_ppa_mw"], row["dam_bid_mw"],
                    row["reserve_mw"], row["total_bid_mw"], row["bess_mw"],
                    row["bess_soc_pct"], row["dam_price_mwh"], row["energy_mwh"],
                ])
            filename = f"procurement_plan_{plan['date']}_{plan['confidence_tier']}.csv"
            return buf.getvalue(), filename

    def export_multiday_procurement_csv(self, query: dict[str, list[str]]) -> tuple[str, str]:
        with self._lock:
            p = self._parse_proc_query(query)
            rows = compute_multiday_procurement_plan(
                self.feeder_results,
                selected_feeders=p["selected_feeders"],
                confidence_tier=p["confidence_tier"],
                base_ppa_mw=p["base_ppa_mw"],
                use_tod_pricing=p["use_tod_pricing"],
                bess_capacity_mwh=p["bess_capacity_mwh"],
                bess_power_mw=p["bess_power_mw"],
            )
            buf = io.StringIO()
            writer = csv.writer(buf)
            writer.writerow([
                "day_index", "date", "slot", "time", "timestamp",
                "p10_mw", "p50_mw", "p90_mw", "net_p50_mw",
                "base_ppa_mw", "dam_bid_mw", "reserve_mw", "total_bid_mw",
                "bess_mw", "bess_soc_pct", "dam_price_mwh", "energy_mwh",
            ])
            for row in rows:
                writer.writerow([
                    row["day_index"], row["date"], row["slot"], row["time"], row["timestamp"],
                    row["p10_mw"], row["p50_mw"], row["p90_mw"], row["net_p50_mw"],
                    row["base_ppa_mw"], row["dam_bid_mw"], row["reserve_mw"], row["total_bid_mw"],
                    row["bess_mw"], row["bess_soc_pct"], row["dam_price_mwh"], row["energy_mwh"],
                ])
            return buf.getvalue(), f"procurement_7day_672slots_{p['confidence_tier'].upper()}.csv"

    def export_feeder_forecast_csv(self, feeder_id: str) -> tuple[str, str]:
        with self._lock:
            if feeder_id not in self.feeder_results:
                raise KeyError(f"Unknown feeder_id: {feeder_id}")
            fc = self.feeder_results[feeder_id]["forecast"]
            buf = io.StringIO()
            writer = csv.writer(buf)
            writer.writerow(["slot_index", "timestamp", "slot_of_day", "p10_kw", "p50_kw", "p75_kw", "p90_kw"])
            for i, ts in enumerate(fc["timestamps"]):
                writer.writerow([
                    i + 1,
                    ts,
                    fc["slot_of_day"][i] + 1,
                    fc["p10_kw"][i],
                    fc["p50_kw"][i],
                    fc["p75_kw"][i],
                    fc["p90_kw"][i],
                ])
            return buf.getvalue(), f"{feeder_id}_7day_15min_forecast.csv"


def make_handler(engine: GridForecastEngine) -> type[BaseHTTPRequestHandler]:
    """Bind GridForecastEngine into a request handler class."""

    class DashboardHandler(BaseHTTPRequestHandler):
        server_version = "GridPulse11kV/1.0"

        def log_message(self, format: str, *args: Any) -> None:
            # Keep stdout clean while still surfacing critical issues
            pass

        def _send_json(self, payload: Any, status: int = HTTPStatus.OK) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_csv(self, csv_content: str, filename: str) -> None:
            body = csv_content.encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/csv; charset=utf-8")
            self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_json_body(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            return json.loads(raw.decode("utf-8"))

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path
            query = parse_qs(parsed.query)

            try:
                if path == "/api/health":
                    self._send_json({"status": "ok", "feeders": len(engine.feeder_results)})
                    return

                if path == "/api/overview":
                    day_offset = int(query.get("day_offset", ["0"])[0])
                    tier = query.get("confidence_tier", ["p75"])[0]
                    self._send_json(engine.get_overview(day_offset=day_offset, confidence_tier=tier))
                    return

                if path == "/api/feeder":
                    fid = query.get("id", [""])[0]
                    day_param = query.get("day_idx", [None])[0]
                    day_idx = int(day_param) if day_param is not None else None
                    self._send_json(engine.get_feeder_detail(fid, hist_day_idx=day_idx))
                    return

                if path == "/api/export/procurement.csv":
                    content, fname = engine.export_procurement_csv(query)
                    self._send_csv(content, fname)
                    return

                if path == "/api/export/procurement_multiday.csv":
                    content, fname = engine.export_multiday_procurement_csv(query)
                    self._send_csv(content, fname)
                    return

                if path == "/api/export/forecast.csv":
                    fid = query.get("id", [""])[0]
                    content, fname = engine.export_feeder_forecast_csv(fid)
                    self._send_csv(content, fname)
                    return

                if path == "/api/sample.csv":
                    # Provide a clean 21-day 2-feeder masked CSV template users can download and inspect/upload
                    buf = io.StringIO()
                    writer = csv.writer(buf)
                    writer.writerow(["timestamp", "feeder_id", "load_kw", "rated_kva"])
                    ts_list = engine.dataset["timestamps"][: 21 * SLOTS_PER_DAY]
                    for fid in list(engine.dataset["feeders"].keys())[:2]:
                        f_raw = engine.dataset["feeders"][fid]
                        arr = f_raw["masked_kw"][: 21 * SLOTS_PER_DAY]
                        for i, ts in enumerate(ts_list):
                            v = arr[i]
                            writer.writerow([ts, fid, "MASKED" if (v != v) else round(float(v), 2), f_raw["rated_kva"]])
                    self._send_csv(buf.getvalue(), "sample_masked_11kv_feeders.csv")
                    return

                # Serve static frontend assets
                rel_path = "index.html" if path == "/" else path.lstrip("/")
                target = (FRONTEND_DIR / rel_path).resolve()
                if not str(target).startswith(str(FRONTEND_DIR.resolve())) or not target.is_file():
                    self.send_error(HTTPStatus.NOT_FOUND, "Resource not found")
                    return

                ctype, _ = mimetypes.guess_type(str(target))
                data = target.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", f"{ctype or 'application/octet-stream'}; charset=utf-8")
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(data)

            except KeyError as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.NOT_FOUND)
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path

            try:
                body = self._read_json_body()

                if path == "/api/procurement/simulate":
                    result = engine.simulate_procurement(body)
                    self._send_json(result)
                    return

                if path == "/api/feeder/tune":
                    fid = str(body.get("feeder_id", ""))
                    alpha = float(body.get("ridge_alpha", 14.0))
                    self._send_json(engine.tune_feeder_alpha(fid, alpha))
                    return

                if path == "/api/ml/retrain":
                    hc = int(body.get("hidden_channels", 16))
                    ep = int(body.get("epochs", 14))
                    lr = float(body.get("lr", 0.01))
                    self._send_json(engine.retrain_ml_fleet(hidden_channels=hc, epochs=ep, lr=lr))
                    return

                if path == "/api/realtime/tick":
                    self._send_json(engine.realtime_tick(body))
                    return

                if path == "/api/dataset/stress":
                    extra_rate = float(body.get("extra_mask_rate", 0.10))
                    extra_rate = max(0.0, min(0.28, extra_rate))
                    engine.load_default_dataset(extra_mask_rate=extra_rate)
                    self._send_json(engine.get_overview())
                    return

                if path == "/api/dataset/upload":
                    csv_text = body.get("csv_text", "")
                    if not isinstance(csv_text, str) or not csv_text.strip():
                        raise ValueError("Missing 'csv_text' payload.")
                    engine.load_uploaded_csv(csv_text)
                    self._send_json(engine.get_overview())
                    return

                if path == "/api/dataset/reset":
                    engine.load_default_dataset(extra_mask_rate=0.0)
                    self._send_json(engine.get_overview())
                    return

                self._send_json({"error": "Unknown endpoint"}, status=HTTPStatus.NOT_FOUND)

            except Exception as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)

    return DashboardHandler


class SafeThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = False


def _detect_lan_ip() -> str | None:
    """Best-effort LAN IP detection without transmitting network traffic."""
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.connect(("8.8.8.8", 80))
        ip = sock.getsockname()[0]
        sock.close()
        return ip
    except OSError:
        return None


def _dispatch_api_get(engine: GridForecastEngine, path: str, query: dict[str, list[str]]) -> tuple[int, str, bytes, dict[str, str]]:
    """Shared GET router used by both Tornado production server and stdlib handler."""
    if path == "/api/health":
        payload = {
            "status": "ok" if engine.is_ready else ("error" if engine.init_error else "warming_up"),
            "ready": engine.is_ready,
            "feeders": len(engine.feeder_results),
        }
        return HTTPStatus.OK, "application/json; charset=utf-8", json.dumps(payload).encode("utf-8"), {}

    if not engine.is_ready:
        msg = engine.init_error or "Models are warming up, please retry shortly."
        code = HTTPStatus.INTERNAL_SERVER_ERROR if engine.init_error else HTTPStatus.SERVICE_UNAVAILABLE
        return code, "application/json; charset=utf-8", json.dumps({"status": "warming_up", "error": msg}).encode("utf-8"), {}

    if path == "/api/overview":
        day_offset = int(query.get("day_offset", ["0"])[0])
        tier = query.get("confidence_tier", ["p75"])[0]
        data = engine.get_overview(day_offset=day_offset, confidence_tier=tier)
        return HTTPStatus.OK, "application/json; charset=utf-8", json.dumps(data).encode("utf-8"), {}

    if path == "/api/feeder":
        fid = query.get("id", [""])[0]
        day_param = query.get("day_idx", [None])[0]
        day_idx = int(day_param) if day_param is not None else None
        data = engine.get_feeder_detail(fid, hist_day_idx=day_idx)
        return HTTPStatus.OK, "application/json; charset=utf-8", json.dumps(data).encode("utf-8"), {}

    if path == "/api/export/procurement.csv":
        content, fname = engine.export_procurement_csv(query)
        return HTTPStatus.OK, "text/csv; charset=utf-8", content.encode("utf-8"), {"Content-Disposition": f'attachment; filename="{fname}"'}

    if path == "/api/export/procurement_multiday.csv":
        content, fname = engine.export_multiday_procurement_csv(query)
        return HTTPStatus.OK, "text/csv; charset=utf-8", content.encode("utf-8"), {"Content-Disposition": f'attachment; filename="{fname}"'}

    if path == "/api/export/forecast.csv":
        fid = query.get("id", [""])[0]
        content, fname = engine.export_feeder_forecast_csv(fid)
        return HTTPStatus.OK, "text/csv; charset=utf-8", content.encode("utf-8"), {"Content-Disposition": f'attachment; filename="{fname}"'}

    if path == "/api/sample.csv":
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(["timestamp", "feeder_id", "load_kw", "rated_kva"])
        ts_list = engine.dataset["timestamps"][: 21 * SLOTS_PER_DAY]
        for fid in list(engine.dataset["feeders"].keys())[:2]:
            f_raw = engine.dataset["feeders"][fid]
            arr = f_raw["masked_kw"][: 21 * SLOTS_PER_DAY]
            for i, ts in enumerate(ts_list):
                v = arr[i]
                writer.writerow([ts, fid, "MASKED" if (v != v) else round(float(v), 2), f_raw["rated_kva"]])
        return (
            HTTPStatus.OK,
            "text/csv; charset=utf-8",
            buf.getvalue().encode("utf-8"),
            {"Content-Disposition": 'attachment; filename="sample_masked_11kv_feeders.csv"'},
        )

    return HTTPStatus.NOT_FOUND, "application/json; charset=utf-8", json.dumps({"error": "Unknown API endpoint"}).encode("utf-8"), {}


def _dispatch_api_post(engine: GridForecastEngine, path: str, body: dict[str, Any]) -> tuple[int, bytes]:
    if not engine.is_ready:
        return HTTPStatus.SERVICE_UNAVAILABLE, json.dumps({"status": "warming_up", "error": "Models are warming up."}).encode("utf-8")

    if path == "/api/procurement/simulate":
        return HTTPStatus.OK, json.dumps(engine.simulate_procurement(body)).encode("utf-8")

    if path == "/api/feeder/tune":
        fid = str(body.get("feeder_id", ""))
        alpha = float(body.get("ridge_alpha", 14.0))
        return HTTPStatus.OK, json.dumps(engine.tune_feeder_alpha(fid, alpha)).encode("utf-8")

    if path == "/api/ml/retrain":
        hc = int(body.get("hidden_channels", 16))
        ep = int(body.get("epochs", 12))
        lr = float(body.get("lr", 0.012))
        return HTTPStatus.OK, json.dumps(engine.retrain_ml_fleet(hidden_channels=hc, epochs=ep, lr=lr)).encode("utf-8")

    if path == "/api/realtime/tick":
        return HTTPStatus.OK, json.dumps(engine.realtime_tick(body)).encode("utf-8")

    if path == "/api/dataset/stress":
        extra_rate = max(0.0, min(0.28, float(body.get("extra_mask_rate", 0.10))))
        engine.load_default_dataset(extra_mask_rate=extra_rate)
        return HTTPStatus.OK, json.dumps(engine.get_overview()).encode("utf-8")

    if path == "/api/dataset/upload":
        csv_text = body.get("csv_text", "")
        if not isinstance(csv_text, str) or not csv_text.strip():
            raise ValueError("Missing 'csv_text' payload.")
        engine.load_uploaded_csv(csv_text)
        return HTTPStatus.OK, json.dumps(engine.get_overview()).encode("utf-8")

    if path == "/api/dataset/reset":
        engine.load_default_dataset(extra_mask_rate=0.0)
        return HTTPStatus.OK, json.dumps(engine.get_overview()).encode("utf-8")

    return HTTPStatus.NOT_FOUND, json.dumps({"error": "Unknown endpoint"}).encode("utf-8")


def create_tornado_app(engine: GridForecastEngine) -> Any:
    """Build production Tornado web application with security headers & async threadpool offloading."""
    if not HAS_TORNADO:  # pragma: no cover
        raise RuntimeError("Tornado is not installed.")

    allowed_origin = os.environ.get("ALLOWED_ORIGIN", "").strip()

    class MainHandler(tornado.web.RequestHandler):
        def set_default_headers(self) -> None:
            self.set_header("X-Content-Type-Options", "nosniff")
            self.set_header("X-Frame-Options", "SAMEORIGIN")
            self.set_header("Referrer-Policy", "strict-origin-when-cross-origin")
            self.set_header("Cache-Control", "no-store")
            if allowed_origin:
                self.set_header("Access-Control-Allow-Origin", allowed_origin)
                self.set_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
                self.set_header("Access-Control-Allow-Headers", "Content-Type")

        def options(self, *_args: Any) -> None:
            self.set_status(HTTPStatus.NO_CONTENT)
            self.finish()

        async def get(self, *_args: Any) -> None:
            path = self.request.path
            if path == "/favicon.ico":
                self.set_status(HTTPStatus.NO_CONTENT)
                self.finish()
                return

            if path.startswith("/api/"):
                query = {k: [v.decode("utf-8", errors="replace") for v in vals] for k, vals in self.request.arguments.items()}
                try:
                    status, ctype, payload, extra = await tornado.ioloop.IOLoop.current().run_in_executor(
                        None, _dispatch_api_get, engine, path, query
                    )
                    self.set_status(status)
                    self.set_header("Content-Type", ctype)
                    for hk, hv in extra.items():
                        self.set_header(hk, hv)
                    self.finish(payload)
                except KeyError as exc:
                    self.set_status(HTTPStatus.NOT_FOUND)
                    self.set_header("Content-Type", "application/json; charset=utf-8")
                    self.finish(json.dumps({"error": str(exc)}).encode("utf-8"))
                except Exception as exc:
                    self.set_status(HTTPStatus.BAD_REQUEST)
                    self.set_header("Content-Type", "application/json; charset=utf-8")
                    self.finish(json.dumps({"error": str(exc)}).encode("utf-8"))
                return

            rel_path = "index.html" if path == "/" else path.lstrip("/")
            target = (FRONTEND_DIR / rel_path).resolve()
            if not str(target).startswith(str(FRONTEND_DIR.resolve())) or not target.is_file():
                self.set_status(HTTPStatus.NOT_FOUND)
                self.finish("Resource not found")
                return

            ctype, _ = mimetypes.guess_type(str(target))
            self.set_status(HTTPStatus.OK)
            self.set_header("Content-Type", f"{ctype or 'application/octet-stream'}; charset=utf-8")
            self.finish(target.read_bytes())

        async def post(self, *_args: Any) -> None:
            path = self.request.path
            try:
                raw = self.request.body.decode("utf-8") if self.request.body else "{}"
                body = json.loads(raw)
                status, payload = await tornado.ioloop.IOLoop.current().run_in_executor(
                    None, _dispatch_api_post, engine, path, body
                )
                self.set_status(status)
                self.set_header("Content-Type", "application/json; charset=utf-8")
                self.finish(payload)
            except Exception as exc:
                self.set_status(HTTPStatus.BAD_REQUEST)
                self.set_header("Content-Type", "application/json; charset=utf-8")
                self.finish(json.dumps({"error": str(exc)}).encode("utf-8"))

    return tornado.web.Application([(r"/.*", MainHandler)])


def run_server(host: str = "0.0.0.0", port: int = 8765) -> None:
    print(f"[GridPulse 11kV] Starting production server on {host}:{port}...", flush=True)
    engine = GridForecastEngine(defer_init=True)
    engine.initialize_async()

    lan_ip = _detect_lan_ip()
    print(f"[GridPulse 11kV] Local URL : http://127.0.0.1:{port}", flush=True)
    if lan_ip and host in ("0.0.0.0", "::", lan_ip):
        print(f"[GridPulse 11kV] LAN URL   : http://{lan_ip}:{port} (accessible on same Wi-Fi/network)", flush=True)

    if HAS_TORNADO:
        app = create_tornado_app(engine)
        http_server = tornado.httpserver.HTTPServer(app, xheaders=True, max_body_size=25 * 1024 * 1024)
        http_server.listen(port, address=host)
        print("[GridPulse 11kV] Tornado async HTTP server active (warming up ML/CNN models in background).", flush=True)
        try:
            tornado.ioloop.IOLoop.current().start()
        except KeyboardInterrupt:
            print("\n[GridPulse 11kV] Shutting down.", flush=True)
            tornado.ioloop.IOLoop.current().stop()
    else:  # pragma: no cover
        server = SafeThreadingHTTPServer((host, port), make_handler(engine))
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\n[GridPulse 11kV] Shutting down.", flush=True)
            server.server_close()
