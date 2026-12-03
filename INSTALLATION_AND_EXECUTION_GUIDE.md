# PhishGuard AI — Installation, Execution & Deployment Guide

## 1. Prerequisites
- **Python**: `3.10+` (verified on Python `3.13.0` with `.venv`)
- **Node.js & npm**: `18+` (verified on Node `v25.2.1` / `Vite v6.4.6`)
- **Saved Model Artifacts**: Must exist locally (excluded from Git via `.gitignore` due to size):
  - `ml_model/` (`best_model.pkl`, `all_results.pkl`, `best_stack.pkl`, `model_metadata.json`)
  - `combined_ml/models/phase3b/selected_phase3b_candidate.joblib`
  - `combined_ml/models/phase3d/selected_fallback_model.joblib`
  - Supporting feature/threshold JSONs in `combined_ml/results/phase3b/` and `phase3d/`

---

## 2. Quick Start (Windows Two-Terminal Launcher)
Double-click or run from PowerShell inside `phishing_detection/`:
```powershell
.\START_APP.bat
```
This opens two dedicated terminals (`START_BACKEND.bat` + `START_FRONTEND.bat`) and launches `http://localhost:5173`.

---

## 3. Manual Setup (Two-Terminal Workflow)

### Terminal 1 — Flask Inference Backend (`:5000`)
```powershell
cd phishing_detection
python -m venv .venv
.\.venv\Scripts\Activate.ps1        # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
copy .env.example .env              # macOS/Linux: cp .env.example .env
python backend/app.py
```
Expected startup logs confirm both models loaded (`PhishGuard Combined LightGBM, 55 features, threshold=0.50` and `PhishGuard URL-Only Fallback LightGBM, 23 features, threshold=0.65`) and server listening on `http://127.0.0.1:5000`.

### Terminal 2 — React + Vite Frontend (`:5173`)
```powershell
cd phishing_detection/frontend-react
copy .env.example .env              # macOS/Linux: cp .env.example .env
npm install
npm run dev
```
Frontend opens at `http://localhost:5173` (or `http://127.0.0.1:5173`).

---

## 4. Environment Variables

### Backend (`phishing_detection/.env`)
| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `PORT` | `5000` | Flask/Gunicorn listen port |
| `PHISHGUARD_PIPELINE_MODE` | `combined_router` | Set to `url11` to roll back instantly to legacy 11-feature UCI models |
| `CORS_ORIGINS` | Local dev ports (`5173,3000,5000`) | Optional comma-separated allowed browser origins for deployed environments |

### Frontend (`phishing_detection/frontend-react/.env`)
| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `VITE_API_BASE_URL` | `http://127.0.0.1:5000` | Target Flask backend base URL compiled into Axios client |

*(No external API keys or secrets are required or stored.)*

---

## 5. Git Hygiene & Large Artifacts
`.gitignore` intentionally excludes `.venv/`, `node_modules/`, `dist/`, `.env`, `combined_data/raw/`, `combined_data/manifests/`, `combined_data/processed/`, `combined_data/quarantine/`, and `combined_ml/models/**/*.joblib` so large datasets (`combined_features_v2.parquet`) and trained `.joblib` binaries are not committed unnecessarily to Git.

---

## 6. Automated Testing & Build Verification
```powershell
cd phishing_detection
.\.venv\Scripts\python.exe -m unittest tests.test_phase5_end_to_end tests.test_phase4_production_integration tests.test_website_inspection tests.test_phase3d_readiness tests.test_phase3c_explainability tests.test_phase3b_optimization tests.test_phase3a_baselines tests.test_phase2c_expansion tests.test_combined_dataset_pipeline -v

cd frontend-react
npm run build
```

---

## 7. Future Production Deployment Readiness Checklist
Do **not** run Flask's built-in Werkzeug dev server on the public internet:
1. Build frontend static bundle (`npm --prefix frontend-react run build`) and serve `frontend-react/dist/` via CDN/Nginx/Vercel.
2. Run Flask behind **Gunicorn** (defined in `Procfile`: `gunicorn --chdir backend app:app --bind 0.0.0.0:$PORT --workers 2 --timeout 30`).
3. Set `VITE_API_BASE_URL` to your HTTPS API URL and set `CORS_ORIGINS` to your exact frontend domain.
4. Place the backend in an isolated egress network/DMZ without access to internal cloud metadata/VPC endpoints and add rate limiting (`Flask-Limiter` or reverse-proxy throttling).
