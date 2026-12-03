# PhishGuard AI — Phase 5 End-to-End Testing and Frontend Refinement Report

## 1. Executive Summary

Phase 5 validated the integrated PhishGuard AI application end-to-end across all three routing regimes (**Case A: 55-feature Combined LightGBM**, **Case B: 23-feature URL-Only Fallback LightGBM**, and **Case C: Incomplete DOM Uncertainty Fallback**), audited every React route and responsive layout, fixed metrics mixing on `/dashboard` and schema mismatches on `/features`, closed an HTTP `>= 400` WAF/error-page routing edge case in the backend router, and measured per-stage inference latency.

| Verification Check | Scope | Result | Notes |
| :--- | :--- | :---: | :--- |
| **Python Phase 1–5 Test Suite** | `tests.test_phase5_end_to_end` + Phase 1–4 suites | **56 / 56 Passed** | Ran in `30.153s` (`OK`) with zero failures or skipped assertions |
| **React Production Build** | `frontend-react` (`vite build`) | **Passed (`exit 0`)** | Built all 5 lazy-loaded routes & chunks in `43.13s` after final UI edit |
| **Live Flask HTTP Server Check** | `backend/app.py` (`/health`, `/models`, `/predict`) | **Passed (`exit 0`)** | Verified `combined_router` (`55f`/`23f`), `2` prod + `8` legacy models, SSRF Case B (`url_only_fallback`) |
| **Interactive Chrome DevTools E2E** | Live Chromium via `chrome_devtools` MCP | **Not Connected** | Host Chrome remote debugging (`DevToolsActivePort`) was inactive; UI/CSS/contracts verified statically & via `vite build` + tests |
| **Preserved Artifact Integrity** | `ml_model/`, `ml_training/`, `dataset/`, `combined_ml/models/` | **Unchanged** | Verified via `git status`; zero training data or model weights modified |

---

## 2. End-to-End Inference Scenarios Verified (A–H)

All 8 required scenarios were exercised against Flask `/predict`, `website_scanner.py`, `html_extractor.py`, `combined_ml` content extractors, and `ProductionInferenceRouter` in `tests/test_phase5_end_to_end.py` using a controlled local HTTP server and mocked DNS/SSRF hooks (zero calls to external suspicious websites, zero weakening of SSRF protections):

| Scenario | Input / Condition | Selected `analysis_mode` | Features | Threshold | Uncertainty Flag | Verified Outcome |
| :---: | :--- | :--- | :---: | :---: | :---: | :--- |
| **A** | Valid URL returning rich HTML (`200 OK`, links/headings/text/script) | `combined_url_html` | `55` | `0.50` | `false` (`confident`) | Correctly classified Legitimate (`6.92%` phish + `93.08%` legit = `100%`), `content_features` populated, SHAP `success` |
| **B** | HTTP `403` / inaccessible webpage response | `url_only_fallback` | `23` | `0.65` | `false` (`url_fallback_only`) | Rejects HTTP `>= 400` WAF/error HTML for Case A; cleanly routes to 23-feature fallback (`html_available=false`) |
| **C** | Empty HTTP body (`0` bytes, `200 OK`) | `url_only_fallback` | `23` | `0.65` | `false` (`url_fallback_only`) | `website_scanner` flags `extraction_failed`; router falls back cleanly to 23-feature URL model |
| **D** | Incomplete SPA shell (`<div id="root"></div>`, `< 50` text chars) | `incomplete_dom_fallback` | `23` | `0.65` | `true` (`uncertain_incomplete_dom`) | Marks DOM incomplete and routes to URL fallback; avoids phishing false positives on blank shells |
| **E** | Invalid URL syntax (`""`, `"not-a-url"`, `"ftp://..."`, space in host) | Rejected early | `—` | `—` | `—` | Returns HTTP `400 {"error": ...}` cleanly prior to fetch/inference |
| **F** | Unsupported MIME (`application/pdf`) | `url_only_fallback` | `23` | `0.65` | `false` | `website_scanner` sets `unsupported_content`; router falls back cleanly to 23-feature URL model |
| **G** | HTTP timeout (`requests.exceptions.Timeout`) | `url_only_fallback` | `23` | `0.65` | `false` | Sets `inspection_status="inaccessible"` (`timed out`), routes to 23-feature fallback |
| **H** | Blocked SSRF (`127.0.0.1`, `localhost`, `192.168.0.10`, `169.254.169.254`) | `url_only_fallback` | `23` | `0.65` | `false` | Genuine `url_validator` blocks socket connections (`inspection_status="blocked"`), runs 23-feature fallback |

---

## 3. Bugs & UX Issues Discovered and Fixed in Phase 5

1. **HTTP `>= 400` Error / WAF Body Pollution (`backend/combined_router.py`)**:
   - *Issue Found*: During Scenario B (`HTTP 403 Forbidden`), `website_scanner` decoded the `403` error body, allowing non-trivial HTTP error pages (e.g., WAF blocks with text/links) to look like valid page HTML (`html_extracted=True`).
   - *Fix*: Updated `ProductionInferenceRouter.build_features_from_scan()` to check `http_status < 400` before activating `html_ok`, guaranteeing `4xx`/`5xx` server responses always route safely to `url_only_fallback` while preserving `html_inspection_evidence` for the analyst.
2. **Eager Legacy `url11` `TreeExplainer` Construction on Startup (`backend/app.py`)**:
   - *Issue Found*: Profiling revealed `app.py` built a `shap.TreeExplainer` on the legacy 100-tree UCI Random Forest eagerly at startup even in `combined_router` mode where it is unused.
   - *Fix*: Converted the legacy `url11` explainer into `_ensure_legacy_shap_loaded()` (lazy-loaded once on first `url11` or manual 11-feature vector call, or eager only when `PHISHGUARD_PIPELINE_MODE=url11`).
3. **Mixed Metrics on `/dashboard` (`frontend-react/src/pages/DashboardPage.jsx` + `backend/app.py`)**:
   - *Issue Found*: `/models` mixed top-level `62,976` sample counts with legacy `8,844 / 2,211` UCI split numbers, paired `PhishGuard Combined LightGBM` with legacy `90.86%` UCI Random Forest accuracy, and displayed `"UCI Phishing Websites Dataset"` alongside `"55 active features"`.
   - *Fix*: `/models` now separates `combined_dataset` (`62,976` total: `44,076` train / `9,455` val / `9,445` test, `14,517` phishing / `48,459` legit) and `production_models` (**Phase 3B Combined `55f`**: `95.46%` Acc, `0.9656` PR-AUC, `0.9866` ROC-AUC, `92.46%` Recall, `3.65%` FPR vs. **Phase 3D Fallback `23f`**: `88.31%` Acc, `0.8341` PR-AUC, `0.9309` ROC-AUC, `73.71%` Recall, `7.32%` FPR) from a clearly delimited **Preserved Legacy UCI `url11` Benchmark (`11,055` samples)** section. Zero metrics fabricated.
4. **Broken Schema Matching on `/features` (`frontend-react/src/pages/FeaturesPage.jsx` + `src/data/combinedFeatures.js`)**:
   - *Issue Found*: `FeaturesPage` only cataloged the 30 legacy UCI names and checked them against Phase 4 `health.feature_names`, resulting in `0 URL-Extractable` matches when connected to `combined_router`.
   - *Fix*: Added `combinedFeatures.js` (verified 1:1 against Python's `55` `COMBINED_CORE_FEATURES` and `23` `URL_DOMAIN_FEATURE_NAMES`), and updated `FeaturesPage.jsx` with a schema switcher (**Production `55f` / `23f`** vs **Legacy UCI `30f` / `11f` Rollback**), category filters, and scope filters.
5. **Category Attribution & Separation of Evidence vs. SHAP (`frontend-react/src/pages/ExplainabilityPage.jsx`, `HomePage.jsx`, `styles/phase2.css`)**:
   - *Fixes*: Added per-feature category badges (`URL & Domain`, `HTML Structure`, `Page Content`) and per-feature SHAP explanations on `/explainability`; updated footer guidance from 11-feature Random Forest probability space to routed LightGBM explanations vs. raw HTML evidence; updated `.signal-name` CSS from clipping (`overflow: hidden; text-overflow: ellipsis`) to `overflow-wrap: anywhere` so long 55-feature names never truncate on narrow screens (`768x1024`, `390x844`).

---

## 4. Performance Measurements

Measured in an uncontended local run (`profile_phase5.py`) on `combined_router` mode using a representative webpage (`example.org/workspace/docs`, excluding external network RTT):

| Measurement Stage | Uncontended Timing | Notes |
| :--- | :---: | :--- |
| **Production Router Load (`55f` + `23f` + both `TreeExplainer`s)** | **3.75 s** | Loaded once at startup (`ProductionInferenceRouter`) |
| **Full Flask App Cold Import (including 8 legacy `.pkl` files)** | **32.10 s** | Dominated by unpickling preserved `ml_model/*.pkl` archives |
| **URL + Domain Lexical Extraction (`23f`)** | **1.40 ms** | Pure Python (`url_utils.py`, zero network calls) |
| **Static HTML + Content Extraction (`32f`)** | **4.89 ms** | BeautifulSoup static DOM parse + content signals |
| **First-Call `55f` LightGBM + Imputer Warmup** | **484.78 ms** | One-time cold prediction warmup |
| **SHAP `TreeExplainer` Attribution (`55f`)** | **63.20 ms** | Class `0 = Phishing` top-10 sorted attribution |
| **Warm Router `predict()` — Case A (`55f` + SHAP)** | **92.72 ms** | Steady-state internal inference time |
| **Warm Router `predict()` — Case B (`23f` + SHAP)** | **55.93 ms** | Steady-state fallback inference time |
| **Total Flask `/predict` Endpoint — Case A (excl. HTTP I/O)** | **84.34 ms** | Full JSON serialization + evidence packaging |
| **Total Flask `/predict` Endpoint — Case B (`include_html=false`)** | **38.65 ms** | Fast zero-scrape URL-only path |

*(Note: Frontend `PredictionContext.jsx` also avoids duplicate HTTP scraping by requesting `POST /predict` with `include_html: true` once instead of calling `/predict` and `/analyze-website` separately in parallel.)*

---

## 5. Responsive & Remaining Limitations

- **Verified Responsive Guards**: CSS grid breakpoints in `global.css`, `phase2.css`, and `phase3.css` adapt 4-column (`grid-4`) and 2-column (`grid-2`, `.analyzer-grid`, `.signals-grid`) layouts across `1920×1080`, `1366×768`, `1024×768` (`max-width: 1040px` / `980px`), `768×1024` (`max-width: 900px`), and `390×844` (`max-width: 680px` / `640px`), with `overflow-x: hidden`, `overflow-wrap: anywhere` on long feature names, and horizontally scrollable `.data-table-wrap` wrappers.
- **Remaining Limitations**:
  1. Live interactive browser screenshots and DOM bounding-box measurements across the 5 viewports via `chrome_devtools` could not run because Google Chrome remote debugging (`chrome://inspect/#remote-debugging`) was not enabled on the host during this session. Previously captured Phase 1.5 UI screenshots remain in the artifact directory (`phase15_*.png`); interactive Phase 5 browser verification can be run immediately once Chrome remote debugging is toggled on.
  2. By security design, static HTML extraction does not execute client-side JavaScript; SPA sites returning empty static shells route to Case C (`incomplete_dom_fallback`) with `uncertain_incomplete_dom=true`.
  3. Preserved legacy `ml_model/*.pkl` files are still loaded at Flask startup to support instant `PHISHGUARD_PIPELINE_MODE=url11` rollback and `/models` legacy tables, accounting for most of the ~32s cold Python import time vs ~3.75s for the Phase 4 router itself.
