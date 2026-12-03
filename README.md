# PhishGuard AI — Combined URL + HTML Explainable Phishing Detection

**GitHub Repository:** [https://github.com/Nikhilgbmsce/Phishing-Website](https://github.com/Nikhilgbmsce/Phishing-Website) (`Owner: Nikhilgbmsce`)

**PhishGuard AI** is a full-stack cybersecurity and **Explainable AI (XAI)** web application that detects phishing websites by analyzing **23 zero-network URL/domain features** paired with **32 static HTML & webpage content features**, backed by a **two-model LightGBM production inference router**, **SSRF defense-in-depth**, and **class-oriented SHAP explanations**.

> **Complete 20-Chapter Textbook Guide:** New developers, classmates, and faculty reviewers should start with **[PHISHGUARD_AI_COMPLETE_PROJECT_GUIDE.md](PHISHGUARD_AI_COMPLETE_PROJECT_GUIDE.md)**.

---

## Main Features
- **Two-Model Production Router (`backend/combined_router.py`)**:
  - **Case A (`combined_url_html`) — Primary `PhishGuard Combined LightGBM` (`55` features, threshold `0.50`)**: Used when live webpage HTML is safely retrieved (`HTTP < 400`) and passes DOM completeness checks.
  - **Case B (`url_only_fallback`) — `PhishGuard URL-Only Fallback LightGBM` (`23` features, threshold `0.65`)**: Used automatically when HTML fetching fails, returns `HTTP >= 400`, times out, sends non-HTML MIME, exceeds `2 MB`, or is blocked by SSRF rules.
  - **Case C (`incomplete_dom_fallback`)**: Detects near-empty static DOM shells (such as JS-only SPAs with `< 1` links/forms/scripts and `< 50` visible text chars), falls back cleanly to the `23`-feature URL model, and marks `uncertain_incomplete_dom: true` so blank pages are not falsely accused of phishing.
- **SSRF-Safe Static HTML Inspection**: Strict HTTP/HTTPS validation, internal/private/loopback/cloud-metadata/NAT64/obfuscated IP blocking, DNS lookup check, manual redirect validation (`<= 5` hops), connected-socket peer check, `5s/8s` timeouts, `2 MB` body cap, `1 MB` JSON limit, and **zero JavaScript execution**.
- **SHAP Explainable AI (`TreeExplainer`)**: Computes per-prediction additive contributions oriented strictly toward Class `0 = Phishing`, separated clearly from factual HTML inspection evidence.
- **Responsive 5-Route React SaaS Dashboard**: Home (`/`), URL Analyzer (`/analyzer`), Model Dashboard (`/dashboard`), Explainable AI (`/explainability`), and searchable 55f / 23f Feature Explorer (`/features`).
- **Legacy UCI Rollback Support**: Preserves the 11-feature UCI (`url11`) Random Forest & 7 benchmark models intact (`PHISHGUARD_PIPELINE_MODE=url11`).

---

## Technologies Used
- **Frontend (`frontend-react/`)**: React `18.3`, Vite `6`, React Router DOM `7`, Axios, Recharts, Lucide React, CSS3.
- **Backend (`backend/`)**: Python `3.10+`, Flask `3`, Flask-CORS, Requests, BeautifulSoup4, LightGBM, scikit-learn, SHAP, Pandas, NumPy, Joblib.
- **Offline Experimentation & Legacy**: XGBoost, ExtraTrees, HistGradientBoosting, Random Forest, Logistic Regression (`combined_ml/`, `ml_training/`), Gunicorn (`Procfile`).

---

## Architecture Overview
```text
Browser (React 18 @ :5173)
  └── POST /predict { "url": "https://...", "include_html": true }
        └── Flask REST API (backend/app.py @ :5000)
              ├── url_validator.py  (HTTP/HTTPS, DNS, Private/Metadata/Obfuscated IP SSRF Guard)
              ├── website_scanner.py + html_extractor.py (Safe fetch <= 2 MB + BeautifulSoup zero-JS parse)
              └── ProductionInferenceRouter (combined_router.py)
                    ├── Case A -> Combined LightGBM (55f, th=0.50) + SHAP55
                    ├── Case B -> Fallback LightGBM (23f, th=0.65) + SHAP23
                    └── Case C -> Fallback LightGBM (23f, th=0.65, uncertain_incomplete_dom=true) + SHAP23
```

---

## Production Models & Verified Evaluation Metrics (`test_split`, `n = 9,445` Domain-Disjoint)

| Model | Artifact (`combined_ml/models/`) | Features | Threshold | Test Acc | Precision (`0`) | Recall (`0`) | F1 (`0`) | ROC-AUC | PR-AUC (`0`) | FPR |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Combined `LightGBM`** *(Primary)* | `phase3b/selected_phase3b_candidate.joblib` (`3.55 MB`) | `55` | `0.50` | **95.46%** | **88.36%** | **92.46%** | **90.37%** | **0.9866** | **0.9656** | **3.65%** |
| **Fallback `LightGBM`** *(URL-Only)* | `phase3d/selected_fallback_model.joblib` (`1.89 MB`) | `23` | `0.65` | **88.31%** | **75.09%** | **73.71%** | **74.40%** | **0.9309** | **0.8341** | **7.32%** |

- Both frozen runtime LightGBM `.joblib` artifacts (`5.44 MB` total) **and** the legacy `ml_model/*.pkl` UCI benchmark files (`13.75 MB`) are included directly in this GitHub repository—cloning gives you the actual trained models immediately.
- *Dataset*: `62,976` clean paired URL+HTML samples across `40,641` unique domains (`44,076` train / `9,455` val / `9,445` domain-disjoint held-out test).
- *Legacy UCI Note*: The preserved 2015 UCI benchmark (`11,055` rows, random split, `Random Forest = 90.86%` test accuracy) is strictly non-comparable and displayed separately on `/dashboard`.

---

## Fresh-Computer Installation & Run Instructions

### Prerequisites
- **Python 3.10+** (on Windows, enable *"Add python.exe to PATH"*)
- **Node.js 18+ & npm**
- **Git**

### Option A — Quick Windows One-Click Launch
```powershell
git clone https://github.com/Nikhilgbmsce/Phishing-Website.git
cd Phishing-Website
.\START_APP.bat
```

### Option B — Manual Two-Terminal Workflow (Recommended)

**Terminal 1 — Start Flask ML Backend (`http://127.0.0.1:5000`):**
```powershell
git clone https://github.com/Nikhilgbmsce/Phishing-Website.git
cd Phishing-Website
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
python backend\app.py
```

**Terminal 2 — Start React Frontend (`http://localhost:5173`):**
```powershell
cd Phishing-Website\frontend-react
copy .env.example .env
npm install
npm run dev
```

Open **`http://localhost:5173`** in your browser and confirm the green **`API Online · PhishGuard Combined LightGBM`** badge in the navbar.

### Running Tests & Production Build
```powershell
.\.venv\Scripts\python.exe -m unittest tests.test_phase5_end_to_end tests.test_phase4_production_integration tests.test_website_inspection tests.test_phase3d_readiness tests.test_phase3c_explainability tests.test_phase3b_optimization tests.test_phase3a_baselines tests.test_phase2c_expansion tests.test_combined_dataset_pipeline -v
npm --prefix frontend-react run build
```

---

## Repository Structure
```text
Phishing-Website/
├── README.md                              # Project summary & setup guide
├── PHISHGUARD_AI_COMPLETE_PROJECT_GUIDE.md# Complete 20-chapter project reference
├── START_APP.bat / START_BACKEND.bat / START_FRONTEND.bat
├── requirements.txt / Procfile / .env.example / .gitignore
├── backend/                               # Flask API, Combined Router, SSRF Validator, HTML Scanner
├── frontend-react/                        # React 18 + Vite 5-route web UI
├── combined_ml/                           # Feature schema, offline training scripts, frozen 55f/23f LightGBM models & JSON results
├── ml_model/ & ml_training/               # Preserved legacy UCI url11 rollback model & feature extractor
├── dataset/phishing.csv                   # Preserved 2015 UCI dataset (11,055 rows)
├── tests/                                 # Automated Python unit, SSRF, routing & E2E suites (57 tests)
└── docs/                                  # Focused architecture, dataset, evaluation, security & API guides
```

---

## Documentation Links
- **Complete Guide (Chapters 1–20)**: [PHISHGUARD_AI_COMPLETE_PROJECT_GUIDE.md](PHISHGUARD_AI_COMPLETE_PROJECT_GUIDE.md)
- [docs/QUICK_START.md](docs/QUICK_START.md) · [docs/INSTALLATION_AND_EXECUTION_GUIDE.md](docs/INSTALLATION_AND_EXECUTION_GUIDE.md) · [docs/DEVELOPER_GUIDE.md](docs/DEVELOPER_GUIDE.md)
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) · [docs/TECHNOLOGY_STACK.md](docs/TECHNOLOGY_STACK.md) · [docs/DATASET_DOCUMENTATION.md](docs/DATASET_DOCUMENTATION.md)
- [docs/MODEL_EVALUATION_REPORT.md](docs/MODEL_EVALUATION_REPORT.md) · [docs/SECURITY_DOCUMENTATION.md](docs/SECURITY_DOCUMENTATION.md) · [docs/API_DOCUMENTATION.md](docs/API_DOCUMENTATION.md)

---

## Troubleshooting
- **Backend shows `API Offline`**: Check Terminal 1 finished loading LightGBM + SHAP and prints `* Running on http://127.0.0.1:5000`, and verify `frontend-react/.env` has `VITE_API_BASE_URL=http://127.0.0.1:5000`.
- **PowerShell script execution blocked (`Activate.ps1`)**: Run `.\.venv\Scripts\python.exe backend\app.py` directly or allow local scripts via `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.
- **Switch temporarily to legacy 11-feature mode**: Set `$env:PHISHGUARD_PIPELINE_MODE="url11"` before launching `python backend\app.py`.

---

## Known Limitations vs. Future Improvements
- **Implemented Today**: Two-model `55f`/`23f` routing, SSRF/DNS/redirect safety, static non-JS BeautifulSoup inspection, class-0 SHAP explanations, percentage outputs summing to `100%`, and legacy `url11` rollback.
- **Current Limitations**: No server-side JavaScript rendering (JS SPAs trigger Case C uncertainty warnings); aggressive site WAF/Cloudflare blocks fall back to 23-feature URL predictions (`73.71%` recall); cross-source URL-only shift remains (`55.79%` CompPhish -> Ariyadasa fallback); rate limiting and container-pinned DNS adapters are not yet bundled. *(Live multi-viewport interactive Chrome screenshots were not captured during Phase 5–6 because Chrome remote debugging was inactive on the host.)*
- **Future Improvements (Not Yet Implemented)**: Sandboxed optional headless rendering for Case C SPAs, `Flask-Limiter` + reverse-proxy auth, pre-SYN socket DNS pinning adapter, and scheduled retraining pipelines.
