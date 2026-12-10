# Deployment & External Access Guide — GridPulse 11kV

This application runs an async **Tornado** production server bound to `0.0.0.0` (honoring `HOST` and `PORT` environment variables) with background model warm-up so `/api/health` responds immediately on cloud health checks.

---

## Option 1: Free Permanent Public HTTPS URL (Render.com)

Included files: `render.yaml`, `Procfile`, and `requirements.txt` (configured with the slim CPU-only PyTorch wheel).

1. **Push this project to a GitHub repository** (after reviewing `.gitignore` so no private files are included):
   ```bash
   git init
   git add .
   git commit -m "Deploy GridPulse 11kV forecasting dashboard"
   git branch -M main
   git remote add origin https://github.com/<your-username>/<your-repo>.git
   git push -u origin main
   ```
2. **Create Web Service on Render**:
   - Sign in at [render.com](https://render.com) -> **New +** -> **Blueprint** (or **Web Service**).
   - Connect your GitHub repository. Render automatically detects `render.yaml` (`buildCommand: pip install --no-cache-dir -r requirements.txt`, `startCommand: python -u run_app.py --host 0.0.0.0 --port $PORT`, `healthCheckPath: /api/health`).
3. **Share the URL**:
   - Once deployed, Render gives you a public HTTPS link such as `https://gridpulse-11kv-forecasting.onrender.com`.
   - Note: On the free tier, cold starts warm up the 1D-CNN & Ridge models in the background (~30–60s); the browser automatically polls `/api/health` and loads the dashboard once ready.

### Redeploying Updates
Push any commit to `main` (`git push origin main`), and Render automatically rebuilds and redeploys.

---

## Option 2: Instant Public HTTPS URL from Your Laptop (Cloudflare Quick Tunnel)

If you want a temporary public HTTPS link straight from your Windows laptop without deploying to a cloud provider:

1. Start the server locally:
   ```powershell
   python -u run_app.py --host 0.0.0.0 --port 8765
   ```
2. Install [Cloudflare Tunnel (`cloudflared`)](https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/downloads/) and run:
   ```powershell
   cloudflared tunnel --url http://127.0.0.1:8765
   ```
3. Cloudflare prints an instant `https://<random-name>.trycloudflare.com` URL that anyone on any laptop or mobile browser can open while your laptop stays on.

---

## Option 3: Same Wi-Fi / Hotspot LAN Sharing (No Extra Tools)

When you run:
```powershell
python -u run_app.py --host 0.0.0.0 --port 8765
```
the startup banner prints your local network URL (`http://<your-lan-ip>:8765`). Any laptop or phone on the same Wi-Fi/hotspot can open that URL directly (if Windows Defender Firewall prompts, allow Python on Private networks).

---

## Environment Variables

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `HOST` | `0.0.0.0` | Network interface to bind (`0.0.0.0` accepts external connections) |
| `PORT` | `8765` | HTTP listening port (injected automatically by Render/Railway/Docker) |
| `PYTHONUNBUFFERED` | `1` | Flushes startup and model warm-up logs immediately |
| `ALLOWED_ORIGIN` | *(empty)* | Optional CORS `Access-Control-Allow-Origin` header if embedding an external frontend |

---

## Troubleshooting

- **Dashboard shows "Warming up 1D-CNN & Ridge models..." for 30–60s**: Normal on cold start; the page auto-polls `/api/health` and loads automatically when training finishes.
- **Port already in use (`WinError 10048`)**: Stop any older `run_app.py` process or run on another port (`python -u run_app.py --port 8770`).
- **Same-Wi-Fi devices cannot connect**: Ensure Windows Firewall allows inbound TCP on port `8765` for your active network profile.
- **Cloud build runs out of disk/RAM installing `torch`**: Verify `requirements.txt` retains `--extra-index-url https://download.pytorch.org/whl/cpu` on line 1 so the slim CPU wheel is used.
