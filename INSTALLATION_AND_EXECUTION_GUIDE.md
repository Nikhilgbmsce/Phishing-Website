# PhishGuard AI — Installation, Execution & Deployment Guide

## 1. Prerequisites
- **Python**: `3.10+` (verified on Python `3.13.0` with `.venv`) — ensure **"Add python.exe to PATH"** is checked during Windows installation.
- **Node.js & npm**: `18+` (verified on Node `v25.2.1` / `Vite v6.4.6`).
- **Trained Model Artifacts (Included on GitHub)**: Cloning `https://github.com/Nikhilgbmsce/Phishing-Website` automatically downloads all runtime inference artifacts:
  - `combined_ml/models/phase3b/selected_phase3b_candidate.joblib` (`3.55 MB`, 55-feature Combined LightGBM)
  - `combined_ml/models/phase3d/selected_fallback_model.joblib` (`1.89 MB`, 23-feature URL-Only Fallback LightGBM)
  - `combined_ml/results/phase3b/` & `phase3d/` feature/threshold JSON configs
  - `ml_model/` (`best_model.pkl`, `all_results.pkl`, `best_stack.pkl`, `model_metadata.json` for `url11` rollback & `/models`)

---

## 2. Quick Start (Windows Two-Terminal Launcher)
From a fresh clone directory (`Phishing-Website`):
```powershell
git clone https://github.com/Nikhilgbmsce/Phishing-Website.git
cd Phishing-Website
.\START_APP.bat
```
`START_APP.bat` launches `START_BACKEND.bat` and `START_FRONTEND.bat` in separate terminals, creates `.venv`, installs dependencies if missing, copies `.env.example` -> `.env`, and opens `http://localhost:5173`.

---

## 3. Manual Setup (Two-Terminal Workflow)

### Terminal 1 — Flask Inference Backend (`:5000`)
```powershell
cd Phishing-Website
python -m venv .venv
.\.venv\Scripts\Activate.ps1        # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
copy .env.example .env              # macOS/Linux: cp .env.example .env
python backend\app.py
```
Wait for startup logs confirming:
- `Loaded combined model (PhishGuard Combined LightGBM, 55 features, threshold=0.50)`
- `Loaded fallback model (PhishGuard URL-Only Fallback LightGBM, 23 features, threshold=0.65)`
- `* Running on http://127.0.0.1:5000`

### Terminal 2 — React + Vite Frontend (`:5173`)
```powershell
cd Phishing-Website\frontend-react
copy .env.example .env              # macOS/Linux: cp .env.example .env
npm install
npm run dev
```
Open **`http://localhost:5173`** (or **`http://127.0.0.1:5173`**) in your browser.

---

## 4. Environment Variables

### Backend (`.env`)
| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `PORT` | `5000` | Flask/Gunicorn listen port |
| `PHISHGUARD_PIPELINE_MODE` | `combined_router` | Set to `url11` to roll back instantly to legacy 11-feature UCI models |
| `CORS_ORIGINS` | Local dev ports (`5173,3000,5000`) | Optional comma-separated allowed browser origins |

### Frontend (`frontend-react/.env`)
| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `VITE_API_BASE_URL` | `http://127.0.0.1:5000` | Backend API base URL consumed by Axios |

*(No external API keys or secrets are required.)*

---

## 5. Git Hygiene & Re-Creating Offline Training Data (Optional)
- Runtime production LightGBM models (`5.44 MB` combined) and legacy UCI `dataset/phishing.csv` (`0.76 MB`) + `ml_model/*.pkl` are versioned cleanly in Git so inference works immediately out of the box.
- Large offline training datasets (`combined_data/raw/` `5.8 GB`, `combined_data/processed/` `245 MB`) and experimental non-production `.joblib` binaries (`baseline_rf`, `tuned_rf`, `fallback_rf`, `baseline_et`) remain excluded via `.gitignore`. Developers wishing to re-run offline Phase 2–3 training scripts (`combined_ml/scripts/`) can download CompPhish & Ariyadasa archives using `download_compphish.py` / `download_ariyadasa.py`.

---

## 6. Automated Testing & Build Verification
On any fresh clone after installing dependencies:
```powershell
.\.venv\Scripts\python.exe -m unittest tests.test_phase5_end_to_end tests.test_phase4_production_integration tests.test_website_inspection tests.test_phase3d_readiness tests.test_phase3c_explainability tests.test_phase3b_optimization tests.test_phase3a_baselines tests.test_phase2c_expansion tests.test_combined_dataset_pipeline -v

npm --prefix frontend-react run build
```

---

## 7. Future Cloud Deployment Checklist
Do **not** expose Flask's development server directly to public traffic:
1. Build frontend assets (`npm --prefix frontend-react run build`) and serve `frontend-react/dist/` via CDN/Nginx/Vercel.
2. Run Flask behind **Gunicorn** (`Procfile`: `gunicorn --chdir backend app:app --bind 0.0.0.0:$PORT`).
3. Set `VITE_API_BASE_URL` and `CORS_ORIGINS` to your production HTTPS domains.
4. Add reverse-proxy / `Flask-Limiter` rate limiting and egress isolation.
