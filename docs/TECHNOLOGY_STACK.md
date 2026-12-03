# PhishGuard AI — Technology Stack

Verified directly against `requirements.txt`, `frontend-react/package.json`, `backend/`, and `combined_ml/`. See Chapter 3 of [../PHISHGUARD_AI_COMPLETE_PROJECT_GUIDE.md](../PHISHGUARD_AI_COMPLETE_PROJECT_GUIDE.md) for detailed explanations.

## Production Stack
| Layer | Technology | Version / Spec | Purpose |
| :--- | :--- | :--- | :--- |
| **Frontend UI** | React, React DOM | `^18.3.1` | 5-route interactive SaaS UI & Context state |
| **Routing & Bundling** | React Router DOM, Vite | `^7.1.1` / `^6.0.5` | Lazy-loaded routes, dev HMR, production chunk bundling |
| **HTTP Client & Charts** | Axios, Recharts, Lucide React | `^1.7.9` / `^2.15.0` / `^0.468.0` | API communication, SVG benchmark/SHAP plots, icons |
| **Backend API** | Python, Flask, Flask-CORS | `3.10+` / `>=3.0.0` / `>=5.0.0` | REST endpoints (`/health`, `/models`, `/predict`, `/analyze-website`) |
| **Safe Web Inspection** | Requests, BeautifulSoup4 | `>=2.31.0` / `>=4.12.0` | SSRF-guarded HTTP streaming & zero-JS HTML parsing |
| **ML Inference & XAI** | LightGBM, scikit-learn, SHAP, Pandas, NumPy, Joblib | `>=4.3` / `>=1.5` / `>=0.46` | Frozen `all_55` & `url_domain_23` pipelines + median imputation + `TreeExplainer` |
| **WSGI Readiness** | Gunicorn (`Procfile`) | `>=21.2.0` | Production WSGI definition for future Linux/cloud hosting |

## Experimentation & Legacy Rollback Tools
- **XGBoost, ExtraTrees, HistGradientBoosting, Logistic Regression, Random Forest, MLP, Decision Tree, Naive Bayes**: Evaluated offline during Phases 3A–3D; UCI `Random Forest` & 7 peer classifiers remain preserved inside `ml_model/*.pkl` exclusively for `url11` rollback and legacy dashboard benchmarks.
- **Matplotlib / Seaborn**: Offline evaluation visualization scripts only (`ml_training/evaluate.py`, `combined_ml/`).
- **Testing**: Python `unittest` (`57` tests across Phases 1–6), Vite build checks, and Node + `react-dom/server` SSR checks.
