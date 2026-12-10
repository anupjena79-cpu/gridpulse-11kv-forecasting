"""Automated tests for 11kV feeder imputation, diagnostics, alpha tuning, ToD+BESS procurement, and realtime API."""

from __future__ import annotations

import json
import threading
import unittest
from datetime import datetime, timedelta
from http.server import ThreadingHTTPServer
from urllib.request import Request, urlopen

import numpy as np

from backend.data_generator import TOTAL_SLOTS, generate_yearly_dataset, parse_uploaded_csv
from backend.forecaster import train_and_forecast_feeder
from backend.procurement import compute_multiday_procurement_plan, compute_procurement_plan
from backend.server import GridForecastEngine, create_tornado_app, make_handler


class TestGridPulsePipeline(unittest.TestCase):
    def test_yearly_dataset_diagnostics_and_forecast_accuracy(self) -> None:
        ds = generate_yearly_dataset(seed=7)
        self.assertEqual(len(ds["timestamps"]), TOTAL_SLOTS)
        self.assertEqual(len(ds["feeders"]), 8)

        for fid in ("FDR_11KV_01", "FDR_11KV_02"):
            res = train_and_forecast_feeder(ds["feeders"][fid], ds["timestamps"], ds["ambient_temp_c"], ridge_alpha=12.0)
            self.assertGreater(res["masking_stats"]["masked_slots"], 0)
            self.assertGreater(res["masking_stats"]["freeze_slots"], 0)
            self.assertIsNotNone(res["masking_stats"]["imputation_mape"])
            self.assertLess(res["masking_stats"]["imputation_mape"], 15.0)
            self.assertLess(res["metrics"]["ridge"]["wape_pct"], res["metrics"]["naive"]["wape_pct"])

            # Diagnostics checks
            diag = res["diagnostics"]
            self.assertEqual(len(diag["slot_mae_kw"]), 96)
            self.assertEqual(len(diag["slot_bias_kw"]), 96)
            self.assertEqual(len(diag["worst_slots"]), 5)
            self.assertGreaterEqual(len(diag["alpha_sweep"]), 5)

            # Non-crossing quantiles for 7 days (672 slots)
            fc = res["forecast"]
            self.assertEqual(len(fc["timestamps"]), 7 * 96)
            for i in range(len(fc["timestamps"])):
                self.assertLess(fc["p10_kw"][i], fc["p50_kw"][i])
                self.assertLess(fc["p50_kw"][i], fc["p75_kw"][i])
                self.assertLess(fc["p75_kw"][i], fc["p90_kw"][i])

    def test_csv_upload_with_omitted_rows_and_masked_tokens(self) -> None:
        start = datetime(2026, 1, 1, 0, 0)
        lines = ["timestamp,feeder_id,load_kw"]
        for i in range(16 * 96):
            if i in (200, 201, 202, 500, 501):
                continue
            ts = (start + timedelta(minutes=15 * i)).strftime("%Y-%m-%d %H:%M")
            val = "MASKED" if i in (100, 101, 102) else f"{1200 + 400 * np.sin(2 * np.pi * (i % 96) / 96):.2f}"
            lines.append(f"{ts},FDR_TEST_01,{val}")

        ds = parse_uploaded_csv("\n".join(lines))
        self.assertEqual(len(ds["timestamps"]), 16 * 96)
        res = train_and_forecast_feeder(ds["feeders"]["FDR_TEST_01"], ds["timestamps"], ds["ambient_temp_c"])
        self.assertGreaterEqual(res["masking_stats"]["masked_slots"], 8)
        self.assertEqual(len(res["forecast"]["p50_kw"]), 7 * 96)

    def test_tod_bess_procurement_and_realtime_http_endpoints(self) -> None:
        engine = GridForecastEngine()
        plan = compute_procurement_plan(
            engine.feeder_results,
            confidence_tier="p75",
            use_tod_pricing=True,
            bess_capacity_mwh=8.0,
            bess_power_mw=2.5,
        )
        self.assertEqual(len(plan["schedule"]), 96)
        self.assertGreater(plan["summary"]["bess_discharged_mwh"], 0.0)
        for row in plan["schedule"]:
            self.assertGreaterEqual(row["bess_soc_pct"], 10.0)
            self.assertLessEqual(row["bess_soc_pct"], 95.0)

        multiday = compute_multiday_procurement_plan(engine.feeder_results, bess_capacity_mwh=8.0, bess_power_mw=2.5)
        self.assertEqual(len(multiday), 7 * 96)

        server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(engine))
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urlopen(f"http://127.0.0.1:{port}/api/overview") as resp:
                self.assertEqual(resp.status, 200)
                ov = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(ov["fleet_kpis"]["feeder_count"], 8)
                self.assertIn("ml_summary", ov)
                self.assertEqual(len(ov["ml_summary"]["models"]), 5)
                self.assertGreater(len(ov["ml_summary"]["cnn"]["loss_history"]), 0)
                self.assertEqual(len(ov["ml_summary"]["cnn"]["embeddings"]), 8)

            with urlopen(f"http://127.0.0.1:{port}/api/feeder?id=FDR_11KV_01") as resp:
                self.assertEqual(resp.status, 200)
                fd = json.loads(resp.read().decode("utf-8"))
                self.assertIn("ml_artifacts", fd)
                self.assertGreater(len(fd["ml_artifacts"]["cnn_activations"]), 0)
                self.assertGreater(len(fd["ml_artifacts"]["gbrt_feature_importances"]), 0)
                self.assertLess(fd["metrics"]["ensemble"]["wape_pct"], fd["metrics"]["naive"]["wape_pct"])
                self.assertLess(fd["metrics"]["cnn"]["wape_pct"], fd["metrics"]["naive"]["wape_pct"])

            # Test live PyTorch 1D-CNN retraining endpoint
            req_ml = Request(
                f"http://127.0.0.1:{port}/api/ml/retrain",
                data=json.dumps({"hidden_channels": 12, "epochs": 6, "lr": 0.01}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urlopen(req_ml) as resp:
                self.assertEqual(resp.status, 200)
                ov2 = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(ov2["ml_summary"]["cnn"]["architecture"]["epochs"], 6)

            # Test live alpha tuning
            req_tune = Request(
                f"http://127.0.0.1:{port}/api/feeder/tune",
                data=json.dumps({"feeder_id": "FDR_11KV_01", "ridge_alpha": 25.0}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urlopen(req_tune) as resp:
                self.assertEqual(resp.status, 200)
                tuned = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(tuned["metrics"]["ridge_alpha"], 25.0)
                self.assertIn("diagnostics", tuned)

            # Test realtime SCADA tick + live masking injection
            req_rt = Request(
                f"http://127.0.0.1:{port}/api/realtime/tick",
                data=json.dumps({"advance": True, "inject_feeder": "FDR_11KV_01", "force_mask": True, "ttl": 2}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urlopen(req_rt) as resp:
                self.assertEqual(resp.status, 200)
                rt = json.loads(resp.read().decode("utf-8"))
                f1 = [f for f in rt["feeders"] if f["feeder_id"] == "FDR_11KV_01"][0]
                self.assertTrue(f1["is_masked"])

            # Test multi-day CSV export
            with urlopen(f"http://127.0.0.1:{port}/api/export/procurement_multiday.csv") as resp:
                self.assertEqual(resp.status, 200)
                lines = resp.read().decode("utf-8").strip().splitlines()
                self.assertEqual(len(lines), 1 + 7 * 96)
        finally:
            server.shutdown()
            server.server_close()

    def test_tornado_production_app_warmup_and_security_headers(self) -> None:
        import tornado.testing

        deferred_engine = GridForecastEngine(defer_init=True)
        app = create_tornado_app(deferred_engine)

        class _TornadoCheck(tornado.testing.AsyncHTTPTestCase):
            def get_app(self):
                return app

            def runTest(self) -> None:
                resp_health = self.fetch("/api/health")
                self.assertEqual(resp_health.code, 200)
                self.assertEqual(resp_health.headers.get("X-Content-Type-Options"), "nosniff")
                self.assertEqual(resp_health.headers.get("X-Frame-Options"), "SAMEORIGIN")
                h_json = json.loads(resp_health.body.decode("utf-8"))
                self.assertFalse(h_json["ready"])
                self.assertEqual(h_json["status"], "warming_up")

                resp_ov = self.fetch("/api/overview")
                self.assertEqual(resp_ov.code, 503)

                resp_html = self.fetch("/")
                self.assertEqual(resp_html.code, 200)
                self.assertIn(b"GridPulse", resp_html.body)

        suite = unittest.defaultTestLoader.loadTestsFromTestCase(_TornadoCheck)
        result = unittest.TextTestRunner(verbosity=0).run(suite)
        self.assertTrue(result.wasSuccessful())


if __name__ == "__main__":
    unittest.main()
