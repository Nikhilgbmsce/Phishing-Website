# PhishGuard AI — Combined URL + HTML Explainable Phishing Detection

**GitHub Repository:** [https://github.com/Nikhilgbmsce/Phishing-Website](https://github.com/Nikhilgbmsce/Phishing-Website) (`Owner: Nikhilgbmsce`)

**PhishGuard AI** is a full-stack cybersecurity and Explainable AI (XAI) application that detects phishing websites by analyzing both **URL/domain lexical signals** and **SSRF-safe static webpage HTML content**, backed by a **two-model LightGBM inference router** and **SHAP (`TreeExplainer`) explanations**.

> **Start Here:** New readers, classmates, faculty, and contributors should read the comprehensive 20-chapter reference guide:  
> **[PHISHGUARD_AI_COMPLETE_PROJECT_GUIDE.md](PHISHGUARD_AI_COMPLETE_PROJECT_GUIDE.md)**

---

## Key Features
- **Combined URL + HTML Model (`55` features, threshold `0.50`)**: Achieves **`95.46%` held-out test accuracy**, **`92.46%` phishing recall**, **`88.36%` precision**, **`0.9866` ROC-AUC**, and **`0.9656` PR-AUC** across `9,445` domain-disjoint test sites (`62,976` clean combined samples).
- **Resilient Three-Case Routing (`ProductionInferenceRouter`)**:
  - **Case A (`combined_url_html`)**: Runs 55-feature Combined LightGBM on accessible pages with meaningful static DOM structure.
  - **Case B (`url_only_fallback`, `23f`, threshold `0.65`)**: Falls back to the dedicated 23-feature URL-Only LightGBM (`88.31%` held-out test accuracy, `0.8341` PR-AUC) when HTML fails, returns HTTP `>= 400`, times out, fails MIME checks, or is blocked by SSRF guards.
  - **Case C (`incomplete_dom_fallback`, `23f`, `uncertain_incomplete_dom: true`)**: Prevents blank JavaScript SPA shells from triggering false phishing flags by routing to the 23-feature fallback and surfacing explicit UI warnings.
- **SSRF-Protected Static HTML Inspection**: Strict HTTP/HTTPS validation, hostname/private-IP/metadata/NAT64/obfuscated-IP blocking, DNS checks, manual redirect validation (`<= 5` hops), socket peer verification, timeouts (`5s/8s`), `2 MB` body cap, `1 MB` JSON limit, and zero JavaScript execution.
- **SHAP Explainability & 5-Route React Dashboard**: Interactive URL Analyzer, separated Combined vs. Legacy Model Dashboard, SHAP Explainability Breakdown, and searchable 55f / 23f Feature Explorer.
- **Instant Legacy Rollback (`url11`)**: Preserves original `ml_model/`, `ml_training/`, and UCI `dataset/phishing.csv` (`11,055` rows) via `PHISHGUARD_PIPELINE_MODE=url11`.

---

## Technology Stack & Architecture Overview
- **Frontend (`frontend-react/`)**: React 18, Vite 6, React Router DOM 7, Axios, Recharts, Lucide React, CSS3.
- **Backend (`backend/`)**: Python 3.10+, Flask, Flask-CORS, Requests, BeautifulSoup4, LightGBM, scikit-learn, SHAP, Pandas, NumPy, Joblib.
- **Experimentation (`combined_ml/`, `ml_training/`)**: XGBoost, ExtraTrees, HistGradientBoosting, Random Forest, Logistic Regression, Matplotlib, Seaborn.

```text
Browser (:5173 React) -> POST /predict {url, include_html:true}
  -> Flask API (:5000) -> SSRF/DNS Guard -> Safe HTTP Scanner -> BeautifulSoup + URL/Domain Extractors
  -> ProductionInferenceRouter -> Combined LightGBM (55f, th=0.50) OR Fallback LightGBM (23f, th=0.65)
  -> Calibrated % Prediction (sum = 100%) + Class-0 SHAP Explanations + Separated HTML Evidence
```

---

## Quick Installation & Execution (Windows Two-Terminal Flow)
```powershell
git clone https://github.com/Nikhilgbmsce/Phishing-Website.git
cd Phishing-Website\phishing_detection
.\START_APP.bat
```
Manual setup (Terminal 1 = Backend, Terminal 2 = Frontend):
```powershell
# Terminal 1
cd phishing_detection
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
python backend\app.py

# Terminal 2
cd phishing_detection\frontend-react
copy .env.example .env
npm install
npm run dev
```

---

## Documentation Index
- **Complete 20-Chapter Guide**: [PHISHGUARD_AI_COMPLETE_PROJECT_GUIDE.md](PHISHGUARD_AI_COMPLETE_PROJECT_GUIDE.md)
- **Focused Guides**: [docs/QUICK_START.md](docs/QUICK_START.md) · [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) · [docs/TECHNOLOGY_STACK.md](docs/TECHNOLOGY_STACK.md) · [docs/DEVELOPER_GUIDE.md](docs/DEVELOPER_GUIDE.md)
- **Specialized Phase 6 Reports**: [PROJECT_OVERVIEW.md](PROJECT_OVERVIEW.md) · [SYSTEM_ARCHITECTURE.md](SYSTEM_ARCHITECTURE.md) · [DATASET_DOCUMENTATION.md](DATASET_DOCUMENTATION.md) · [MODEL_EVALUATION_REPORT.md](MODEL_EVALUATION_REPORT.md) · [HTML_INSPECTION_DOCUMENTATION.md](HTML_INSPECTION_DOCUMENTATION.md) · [SECURITY_DOCUMENTATION.md](SECURITY_DOCUMENTATION.md) · [INSTALLATION_AND_EXECUTION_GUIDE.md](INSTALLATION_AND_EXECUTION_GUIDE.md) · [API_DOCUMENTATION.md](API_DOCUMENTATION.md) · [PHASE6_FINAL_REPORT.md](PHASE6_FINAL_REPORT.md)
