# PhishGuard AI — Developer Guide

For contributors, classmates, and faculty reviewing code layout, routing contracts, testing, and Git hygiene. See [../PHISHGUARD_AI_COMPLETE_PROJECT_GUIDE.md](../PHISHGUARD_AI_COMPLETE_PROJECT_GUIDE.md) Chapters 6, 8, 16, and 17 for full reference.

## 1. Where Code Lives
- `backend/`: Production API (`app.py`), inference router (`combined_router.py`, `router_config.json`), and SSRF-safe scanner (`url_validator.py`, `website_scanner.py`, `html_extractor.py`).
- `frontend-react/src/`: Pages (`HomePage`, `AnalyzerPage`, `DashboardPage`, `ExplainabilityPage`, `FeaturesPage`), Context (`PredictionContext.jsx`), Axios client (`services/api.js`), schemas (`data/combinedFeatures.js`, `data/uciFeatures.js`).
- `combined_ml/`: Offline Phase 2B–3D ingestion, feature extraction (`extraction/offline_extractor.py`, `preprocessing/url_utils.py`), domain splitting, tuning, SHAP, and fallback pipelines.
- `ml_model/` & `ml_training/`: Frozen legacy `url11` UCI pipeline (strictly preserved).
- `tests/`: Automated `unittest` suites covering SSRF, HTML extraction, offline pipeline invariants, Phase 4 routing, and Phase 5/6 E2E checks.

## 2. Preserved Artifacts & Schema Constraints
- **Never reorder** `COMBINED_CORE_FEATURES` (`55`) or `URL_DOMAIN_FEATURE_NAMES` (`23`) — LightGBM pipelines depend on exact index alignment.
- **Class Convention**: Class `0 = Phishing`, Class `1 = Legitimate`. API `/predict` probabilities are percentages summing cleanly to `100%`.
- **DOM Completeness**: Configured externally in `backend/router_config.json` (`min_links=1`, `min_forms=1`, `min_scripts=1`, `min_visible_text_chars=50`).

## 3. Running Tests & Builds
```powershell
# Backend & Integration Suite (57 tests)
cd phishing_detection
.\.venv\Scripts\python.exe -m unittest tests.test_phase5_end_to_end tests.test_phase4_production_integration tests.test_website_inspection tests.test_phase3d_readiness tests.test_phase3c_explainability tests.test_phase3b_optimization tests.test_phase3a_baselines tests.test_phase2c_expansion tests.test_combined_dataset_pipeline -v

# Frontend Production Bundle
npm --prefix frontend-react run build
```

## 4. Git Hygiene Rules
`.gitignore` excludes `.venv/`, `node_modules/`, `dist/`, `.env`, large `.parquet`/`.zip` datasets under `combined_data/`, and `.joblib` artifacts under `combined_ml/models/`. Keep secrets out of commits and keep `ml_model/`, `ml_training/`, and `dataset/phishing.csv` unaltered.
