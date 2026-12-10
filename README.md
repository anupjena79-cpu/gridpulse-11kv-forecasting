# GridPulse 11kV — 15-Minute Feeder Demand Forecasting & Power Procurement

A hackathon web dashboard that ingests **1 year of masked 11kV feeder meter readings** (35,040 15-minute slots per feeder), reconstructs missing/frozen telemetry, forecasts **every 15-minute slot per 11kV feeder** with conformal uncertainty bounds (`P10 / P50 / P75 / P90`), and translates feeder forecasts into an actionable **96-block utility power procurement plan** (PPA + Day-Ahead Market + RTM Reserve).

## Project Structure

- `run_app.py` — CLI entry point launching the dashboard server.
- `backend/data_generator.py` — 1-year masked 11kV feeder dataset generator (8 anonymized feeders with dropouts, communication blackouts, and meter-freeze flatlines) + custom CSV parser with uniform 15-min grid alignment.
- `backend/forecaster.py` — Masked-slot & meter-freeze imputer, behavioral feeder profiler, Ridge-regularized seasonal + autoregressive 15-minute forecaster, and conformal prediction intervals.
- `backend/procurement.py` — 96-slot utility power procurement optimizer (Base PPA, DAM bids, RTM reserve buffer, thermal overload risk alerts, and DSM imbalance savings).
- `backend/server.py` — Threading HTTP server & JSON/CSV REST APIs.
- `frontend/` — Modern SCADA-inspired dark dashboard with custom interactive HiDPI Canvas charts (`index.html`, `styles.css`, `app.js`).
- `tests/test_pipeline.py` — Automated unit & integration tests.

## Running Locally & Deploying Externally

```powershell
pip install -r requirements.txt
python run_app.py --host 0.0.0.0 --port 8765
```

- Local browser: `http://127.0.0.1:8765`
- Same Wi-Fi / LAN devices: use the `LAN URL` printed on startup (`http://<your-lan-ip>:8765`)
- Public HTTPS deployment (Render / Docker / Cloudflare Tunnel): see [DEPLOYMENT.md](DEPLOYMENT.md)

## Running Tests

```powershell
python -m unittest discover -s tests -v
```
