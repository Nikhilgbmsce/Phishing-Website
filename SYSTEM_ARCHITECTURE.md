# PhishGuard AI — System Architecture

## 1. High-Level Architecture

PhishGuard AI uses a decoupled client-server architecture linking a **React 18 + Vite** SPA frontend (`frontend-react/`) to a **Python Flask** ML inference and security scanning backend (`backend/`).

```mermaid
flowchart TD
    Browser["User Browser (React 18 + Vite @ :5173)"] -->|"POST /predict {url, include_html: true}"| Flask["Flask REST API (backend/app.py @ :5000)"]
    Flask -->|"PHISHGUARD_PIPELINE_MODE=combined_router"| Val["URL & SSRF Validator (backend/url_validator.py)"]
    Flask -.->|"Rollback: PHISHGUARD_PIPELINE_MODE=url11 or 11f JSON"| Legacy["Preserved UCI url11 Pipeline (ml_model/*.pkl)"]

    Val -->|"DNS + IP + Scheme OK"| Scanner["Streaming HTTP Scanner (backend/website_scanner.py)"]
    Val -->|"SSRF Blocked / DNS Fail"| ReportFail["Scan Report: html_extracted=False"]
    Scanner -->|"HTTP < 400 & text/html <= 2MB"| Extractor["Static HTML & Content Extractors (html_extractor.py + offline_extractor.py)"]
    Scanner -->|"Timeout / HTTP >= 400 / Bad MIME / Empty"| ReportFail
    Extractor --> ReportOK["Scan Report: html_features + content_features"]

    ReportOK --> Router["ProductionInferenceRouter (backend/combined_router.py)"]
    ReportFail --> Router

    Router -->|"Case A: Meaningful DOM (links/forms/scripts >= 1 or text >= 50)"| Model55["Tuned LightGBM (all_55, th=0.50) + SHAP55"]
    Router -->|"Case B: HTML Unavailable / Blocked / Failed"| Model23["URL-Only Fallback LightGBM (url_domain_23, th=0.65) + SHAP23"]
    Router -->|"Case C: Empty/Minimal Static DOM Shell"| Model23U["Fallback LightGBM (23f, th=0.65, uncertain_incomplete_dom=true) + SHAP23"]

    Model55 --> JSON["Unified JSON Response (% Probs summing to 100%, Mode, SHAP, HTML Evidence)"]
    Model23 --> JSON
    Model23U --> JSON
    JSON --> Browser
```

## 2. Backend Components (`backend/`)

### 2.1 `backend/app.py` (REST API & Lifecycle Manager)
- Enforces `MAX_CONTENT_LENGTH = 1 MB` JSON body ceiling and configurable `CORS_ORIGINS` (defaulting to local dev/preview origins).
- Loads `ProductionInferenceRouter` **once** at startup alongside preserved `ml_model/*.pkl` metadata.
- Uses lazy initialization (`_ensure_legacy_shap_loaded()`) for the legacy `url11` 100-tree Random Forest `TreeExplainer` unless `PHISHGUARD_PIPELINE_MODE=url11`, keeping startup lightweight.
- Never exposes internal filesystem paths (`root_dir`, `.joblib`/`.pkl` paths, `router_config.json` path) in JSON responses.

### 2.2 `backend/router_config.json` & `backend/combined_router.py` (`ProductionInferenceRouter`)
Loads externalized settings, frozen pipelines (`selected_phase3b_candidate.joblib` and `selected_fallback_model.joblib`), and `shap.TreeExplainer` instances at startup:
- **Deterministic URL+Domain Extraction**: Uses `combined_ml/preprocessing/url_utils.py::extract_url_and_domain_features()` to extract the 23 zero-network URL and hostname features.
- **HTTP Error Guard**: Rejects `html_ok` whenever `website_report["http_status"] >= 400`, preventing WAF/Cloudflare error pages from entering the 55-feature classifier.
- **DOM Completeness Check (`is_meaningful_dom`)**: Evaluates `total_links >= 1 OR total_forms >= 1 OR total_scripts >= 1 OR visible_text_length >= 50`.
- **Two-Model Inference Routing**:
  - **Case A (`combined_url_html`)**: `55` features (`all_55`), threshold `0.50`.
  - **Case B (`url_only_fallback`)**: `23` features (`url_domain_23`), threshold `0.65` (missing/blocked/failed/error HTML or `include_html: false`).
  - **Case C (`incomplete_dom_fallback`)**: `23` features (`url_domain_23`), threshold `0.65`, `uncertain_incomplete_dom = true`, `uncertainty_status = "uncertain_incomplete_dom"`.
- **Probability Normalization**: Computes `phishing_probability = P(class == 0) * 100` rounded to 2 decimals, and `legitimate_probability = round(100.0 - phishing_probability, 2)` so class probabilities always sum to `100%`.
- **Class-0 Oriented SHAP (`_compute_single_shap`)**: Verifies margin sign against `p_phish` so positive SHAP always increases phishing probability, returning top-10 sorted contributors with nonfatal fallback (`shap_explanation_status = "success" | "unavailable" | "failed"`).

### 2.3 Safe Fetch & HTML Extraction (`url_validator.py`, `website_scanner.py`, `html_extractor.py`)
- Executes zero server-side JavaScript.
- Parses DOM counts (`forms`, `iframes`, `hyperlinks`, `scripts`, `page_info`, `security_flags`) and static page content features (`title`, `meta_description`, `visible_text_length`, `suspicious_keywords_*`, `button_count`, `image_count`) once per request.

## 3. Frontend Architecture (`frontend-react/src/`)
- **Routing (`App.jsx`)**: 5 lazy-loaded routes wrapped in `PredictionProvider` and `RouteErrorBoundary` (`Home /`, `URL Analyzer /analyzer`, `Model Dashboard /dashboard`, `Explainable AI /explainability`, `Feature Explorer /features`).
- **Single-Request Analysis (`PredictionContext.jsx`)**: Calls `POST /predict` with `include_html: true` once per submission (clearing prior results immediately upon starting a new scan), preventing duplicate scraping and guaranteeing UI consistency between ML prediction, SHAP, and HTML evidence.
- **UI Separation of Concerns**:
  - Prediction summary + Percentage gauge (`ProbabilityGauge.jsx`)
  - Routed model & threshold metadata + Uncertainty banners (`AnalyzerPage.jsx`, `ModelVotesList.jsx`)
  - Filterable extracted model features (`FeatureSignalsGrid.jsx`)
  - SHAP attribution chart & directional contributors (`ShapChart.jsx`, `ExplainabilityPage.jsx`)
  - Raw HTML structural evidence (`WebsiteHtmlAnalysis.jsx`)
