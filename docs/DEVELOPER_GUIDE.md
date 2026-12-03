# PhishGuard AI — Developer Guide

For contributors, classmates, and faculty reviewing code layout, routing contracts, testing, and Git hygiene. See [../PHISHGUARD_AI_COMPLETE_PROJECT_GUIDE.md](../PHISHGUARD_AI_COMPLETE_PROJECT_GUIDE.md) Chapters 6, 8, 16, and 17 for complete reference.

## 1. Repository Layout
- `backend/`: Flask REST API (`app.py`), two-model router (`combined_router.py`, `router_config.json`), SSRF/DNS guard (`url_validator.py`), HTTP scanner (`website_scanner.py`), BeautifulSoup HTML parser (`html_extractor.py`).
- `frontend-react/src/`: 5-route SPA (`HomePage`, `AnalyzerPage`, `DashboardPage`, `ExplainabilityPage`, `FeaturesPage`), Context (`PredictionContext.jsx`), Axios client (`services/api.js`), schemas (`data/combinedFeatures.js`, `data/uciFeatures.js`).
- `combined_ml/`: Offline Phase 2B–3D ingestion, feature extraction (`extraction/offline_extractor.py`, `preprocessing/url_utils.py`), domain splitting, tuning, SHAP, frozen runtime LightGBM pipelines (`models/phase3b/selected_phase3b_candidate.joblib`, `models/phase3d/selected_fallback_model.joblib`), and evaluation JSONs (`results/`).
- `ml_model/` & `ml_training/`: Preserved legacy `url11` UCI pipeline.
- `tests/`: Automated `unittest` suites covering SSRF, HTML extraction, offline pipeline invariants, Phase 4 routing, and Phase 5/6 E2E checks.

## 2. Schema & Routing Invariants
- **Exact Feature Order**: `COMBINED_CORE_FEATURES` (`55`) and `URL_DOMAIN_FEATURE_NAMES` (`23`) must never be reordered; LightGBM pipelines rely on strict index order.
- **Class Mapping**: Class `0 = Phishing`, Class `1 = Legitimate`. API `/predict` probabilities are percentages (`0..100`) summing to `100%`.
- **DOM Completeness Config**: Tuned via `backend/router_config.json` (`min_links=1`, `min_forms=1`, `min_scripts=1`, `min_visible_text_chars=50`).

## 3. Running Tests & Builds
```powershell
.\.venv\Scripts\python.exe -m unittest tests.test_phase5_end_to_end tests.test_phase4_production_integration tests.test_website_inspection tests.test_phase3d_readiness tests.test_phase3c_explainability tests.test_phase3b_optimization tests.test_phase3a_baselines tests.test_phase2c_expansion tests.test_combined_dataset_pipeline -v

npm --prefix frontend-react run build
```

## 4. Artifact & Git Hygiene
- Tracked in Git so fresh clones work immediately: `ml_model/*`, `dataset/phishing.csv`, `combined_ml/models/phase3b/selected_phase3b_candidate.joblib` (`3.55 MB`), `combined_ml/models/phase3d/selected_fallback_model.joblib` (`1.89 MB`), and `combined_ml/results/**/*.json`.
- Excluded via `.gitignore`: `.venv/`, `node_modules/`, `dist/`, `.env`, `combined_data/` (`5.8 GB` raw HTML + `245 MB` processed parquets), and large experimental Random Forest / ExtraTrees `.joblib` files (`47–78 MB` each).
