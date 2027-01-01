# ApexWall Python Backend (FastAPI + V4 PINN ONNX)

Ultra-lightweight production inference API designed for low-RAM VPS hosting (**~110–140 MB RAM**, zero PyTorch/CUDA bloat in Docker).

## Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/api/health` | Health check, loaded V4 PINN ONNX models, vocab stats, Linux RSS memory |
| `GET` | `/api/races` | 6 Hero GP catalog (2026 Madring, 2026 Brazil Rain, 2026 Las Vegas, 2026 Monza, 2024 Silverstone Rain, 2024 Bahrain) |
| `GET` | `/api/races/{race_id}` | Full Hero race payload (320-pt GPS geometry, pit lane, DRS zones, local degradation curves, 20–22 drivers telemetry) |
| `GET` | `/api/validation` | Full 60-race 57,993-lap CV benchmarks, Stratified Audit, Cross-Era 2026, TreeSHAP & V3 vs V4 Blind Unseen Audit |
| `POST` | `/api/simulate` | Hybrid Circuit-Physics + V4 PINN ONNX counterfactual Ghost Car simulation + 500x Monte Carlo + Re-Entry Traffic Radar + Race Engineer Brief |
| `POST` | `/api/optimize` | 2D Strategy Heatmap (`Pit Lap × Compound`) + Smart Pit-Lap Slider window bands + Auto-Optimal strategy |
| `POST` | `/api/predict-custom` | 100% V4 PINN ONNX Zero-Shot lab for brand-new/fictional circuits (`<UNK>=0`), extreme altitude, rain mismatch & undercut odds |

## Run Locally (Windows / Linux)

```bash
cd backend
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
source .venv/bin/activate

pip install -r requirements.txt
uvicorn app.main:app --reload --host 127.0.0.1 --port 8090
```

Swagger UI: `http://127.0.0.1:8090/docs`

## Deploy on Ubuntu VPS (Self-Contained `backend/` Only: Docker + Caddy)

Folder `backend/` bersifat **100% mandiri** (sudah berisi `Dockerfile`, `docker-compose.yml`, `.dockerignore`, `app/`, dan `data/` V4 PINN ONNX). Frontend React di-deploy terpisah di **Vercel** (`VITE_API_BASE_URL=https://api-apexwall.domainkamu.com`), sedangkan VPS cukup menjalankan folder `backend/` (`~61 MiB` RAM):

```bash
cd backend
docker compose up -d --build
docker stats --no-stream apexwall-backend
```

Lalu tambahkan `deploy/Caddyfile.snippet` ke Caddyfile VPS dan reload Caddy (`docker exec <caddy_container> caddy reload --config /etc/caddy/Caddyfile`).
