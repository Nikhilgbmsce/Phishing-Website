# PhishGuard AI — Complete Project Guide

**GitHub Repository:** [https://github.com/Nikhilgbmsce/Phishing-Website](https://github.com/Nikhilgbmsce/Phishing-Website)  
**Target Audience:** Students, classmates, faculty evaluators, reviewers, and developers encountering **PhishGuard AI** for the first time.  
**Authoritative Basis:** Verified directly against the project source code (`backend/`, `frontend-react/`, `combined_ml/`, `ml_training/`, `ml_model/`, `tests/`), frozen model configs, and saved evaluation JSON artifacts through **Phase 6**.

---

## Table of Contents

1. [Chapter 1: Project Introduction](#chapter-1-project-introduction)
2. [Chapter 2: Existing System and Proposed System](#chapter-2-existing-system-and-proposed-system)
3. [Chapter 3: Technologies Used](#chapter-3-technologies-used)
4. [Chapter 4: Complete System Architecture](#chapter-4-complete-system-architecture)
5. [Chapter 5: Frontend Explanation](#chapter-5-frontend-explanation)
6. [Chapter 6: Backend Explanation](#chapter-6-backend-explanation)
7. [Chapter 7: Dataset Collection and Preparation](#chapter-7-dataset-collection-and-preparation)
8. [Chapter 8: Feature Extraction](#chapter-8-feature-extraction)
9. [Chapter 9: HTML-Based Website Inspection](#chapter-9-html-based-website-inspection)
10. [Chapter 10: Machine Learning Algorithms](#chapter-10-machine-learning-algorithms)
11. [Chapter 11: Two-Model Production Inference Architecture](#chapter-11-two-model-production-inference-architecture)
12. [Chapter 12: Explainable AI Using SHAP](#chapter-12-explainable-ai-using-shap)
13. [Chapter 13: Security Implementation](#chapter-13-security-implementation)
14. [Chapter 14: API Documentation](#chapter-14-api-documentation)
15. [Chapter 15: Model Evaluation and Results](#chapter-15-model-evaluation-and-results)
16. [Chapter 16: Testing and Verification](#chapter-16-testing-and-verification)
17. [Chapter 17: Project Folder Structure](#chapter-17-project-folder-structure)
18. [Chapter 18: Installation and Execution Guide](#chapter-18-installation-and-execution-guide)
19. [Chapter 19: Limitations and Future Enhancements](#chapter-19-limitations-and-future-enhancements)
20. [Chapter 20: Conclusion and Glossary](#chapter-20-conclusion-and-glossary)

---

## Chapter 1: Project Introduction

### What Is PhishGuard AI?
**PhishGuard AI** is a full-stack cybersecurity and **Explainable AI (XAI)** web application that inspects suspicious website links (`http://` or `https://`), evaluates both the **web address (URL)** and the **webpage structure (HTML)**, predicts whether the site is **Phishing** or **Legitimate**, and explains *why* the model reached its decision using **SHAP (SHapley Additive exPlanations)**.

### What Is Phishing and Why Does Detection Matter?
**Phishing** is a cyberattack where attackers build fake websites that imitate trusted banks, shopping portals, university logins, or cloud providers to trick users into typing passwords, OTPs, credit cards, or personal details. Because attackers create thousands of disposable phishing domains every day, manual review and static blocklists cannot keep up—making fast, automated detection essential.

### What Problem Does PhishGuard AI Solve?
Many student or academic phishing projects suffer from three practical weaknesses:
1. **URL-only blindness**: Inspecting just the URL text misses malicious content hidden inside the page (e.g., a clean-looking short domain hosting a password-harvesting form that posts credentials to an unrelated domain).
2. **Black-box predictions**: Saying *"87% Phishing"* without explaining which clues caused the score leaves users guessing.
3. **Training-to-production mismatch**: Classical UCI dataset pipelines (`30` columns) expect WHOIS/DNS/Alexa traffic numbers that cannot be fetched reliably live, forcing dummy zero-filling, or crash when a webpage times out.

### Motivation & Main Objectives
1. **Combine URL + Webpage HTML Signals**: Extract **55 verifiable features** combining URL patterns, domain structure, HTML forms/scripts/links/iframes, and visible page text/content.
2. **Stay Reliable When HTML Fails**: Route automatically to a dedicated **23-feature URL-Only Fallback model** when a target page blocks scanners, times out, fails MIME checks, or returns an empty static DOM.
3. **Protect the Server Safely**: Scan target websites strictly without executing JavaScript and with strict **SSRF (Server-Side Request Forgery)** blocking so internal/localhost servers cannot be probed.
4. **Explain Every Decision Clearly**: Provide per-prediction SHAP feature contributions cleanly separated from raw HTML inspection evidence.
5. **Preserve Backward Compatibility**: Retain the original 11-feature UCI (`url11`) model weights untouched as an instant environment-variable rollback option (`PHISHGUARD_PIPELINE_MODE=url11`).

### Who Can Use PhishGuard AI?
- Everyday internet users checking suspicious links before clicking or entering passwords.
- Cybersecurity students, researchers, and faculty studying explainable ML pipelines, domain-grouped evaluation, and dataset shift.
- Junior security analysts needing quick static HTML triage paired with model interpretability.

### How It Differs from Basic URL-Only Detection
Basic URL-only detectors examine only characters in the link string. PhishGuard AI inspects **both the link and the live static webpage DOM** whenever reachable (`95.46%` held-out test accuracy on `all_55`), drops gracefully to a purpose-trained **URL-only fallback (`23` features)** when live HTML is unavailable (`88.31%` held-out test accuracy), flags **uncertain/incomplete DOM shells** rather than falsely accusing blank JavaScript pages, and backs every prediction with additive **SHAP attributions**.

---

## Chapter 2: Existing System and Proposed System

### How Traditional URL-Based Detection Works
Traditional systems either match domains against blocklists (like PhishTank/OpenPhish) or run classifiers on simple URL character statistics (e.g., URL length, `@` symbols, HTTPS presence, and sub-domain counts) or legacy 2015 UCI phishing flags (`11` URL flags).

### Limitations of URL-Only Detection & Legacy Pipelines
- **Zero-hour evasion**: Fresh domains are absent from blocklists.
- **Compromised legitimate hosts**: Attackers often host phishing forms on compromised clean domains or free hosting platforms where the URL text itself looks harmless.
- **Static placeholder distortion**: Training on 30 legacy UCI features that include retired Alexa `web_traffic` or discontinued `Page_Rank` forces fake defaults during live analysis.

### Why HTML Inspection Was Introduced—and Why Naive Combined Models Still Fail
Extracting real HTML elements (`<form>`, `<input type="password">`, `<iframe>`, external `<script>`, links, title brand matching, visible text length) raised held-out PR-AUC dramatically from **`0.8341`** (URL-only fallback) to **`0.9656`** (combined).  
However, Phase 3C robustness testing proved two dangerous pitfalls if a single 55-feature model is used blindly:
1. When HTML fetching fails (`100%` missing HTML), median-imputing HTML columns caused `LightGBM` phishing recall to collapse from **`90.51%`** down to **`16.59%`**.
2. When a legitimate SPA site returns an empty HTML shell (`0` links, `0` scripts, `< 50` visible text chars), false positives spiked from **`3.05%`** to **`78.17%`**.

### Proposed Hybrid Architecture Comparison

| Aspect | Traditional / Legacy `url11` System | Proposed PhishGuard AI (`combined_router`) |
| :--- | :--- | :--- |
| **Signal Coverage** | 11 discrete UCI URL flags (`-1, 0, 1`) | **55 features** (20 URL + 3 domain + 23 HTML + 9 content) when HTML intact; **23 features** on fallback |
| **Dataset Quality** | 2015 UCI (`11,055` rows, random split) | Combined CompPhish v4 + Ariyadasa (`62,976` clean rows across `40,641` unique domains, strict domain-disjoint split) |
| **Model Strategy** | Single static model (`Random Forest` primary on UCI) | **Two frozen `LightGBM` models** orchestrated by `ProductionInferenceRouter` |
| **Outage / SPA Behavior** | Ignores HTML; cannot detect DOM clues | Dedicated **Case B** (unavailable HTML) & **Case C** (incomplete DOM uncertain flag) |
| **Explainability** | Legacy UCI SHAP | Model-specific class-0 SHAP for both `55f` and `23f` + separated HTML inspection panel |
| **Advantages** | Fast, zero webpage fetching needed | Higher accuracy (`95.46%`) & precision-recall (`0.9656`), safe HTML inspection, resilient fallbacks, zero training-serving skew |
| **Remaining Limitations** | Blind to webpage phishing forms | Cannot evaluate JavaScript-only SPAs statically; subject to cross-source dataset shift & strict site bot blocks |

---

## Chapter 3: Technologies Used

Every library below was verified directly from `requirements.txt`, `frontend-react/package.json`, `backend/`, `combined_ml/`, and `ml_training/`.

### 3.1 Frontend (`frontend-react/`)
| Technology | Version (`package.json`) | Role in PhishGuard AI | Used In Production? |
| :--- | :---: | :--- | :---: |
| **React (`react`, `react-dom`)** | `^18.3.1` | Component UI library, Hooks, Context (`PredictionContext`), ErrorBoundary, lazy rendering | **Yes** |
| **Vite (`@vitejs/plugin-react`)** | `^6.0.5` / `^4.3.4` | Fast local dev server (`:5173`) and chunked production bundler (`dist/`) | **Build/Dev** |
| **JavaScript (ES Modules)** | ES2022+ | Application logic, state validation, schema catalogs (`combinedFeatures.js`, `uciFeatures.js`) | **Yes** |
| **HTML5 & CSS3** | Standard | Dark cybersecurity design tokens, responsive grids (`global.css`, `phase2.css`, `phase3.css`) | **Yes** |
| **React Router (`react-router-dom`)** | `^7.1.1` | Client-side navigation across 5 routes (`/`, `/analyzer`, `/dashboard`, `/explainability`, `/features`) | **Yes** |
| **Axios** | `^1.7.9` | HTTP client calling Flask `/health`, `/models`, `/predict`, `/analyze-website` (`services/api.js`) | **Yes** |
| **Recharts** | `^2.15.0` | Interactive SVG charts for SHAP contributions and Dashboard model benchmarks | **Yes** |
| **Lucide React** | `^0.468.0` | Crisp cybersecurity, warning, chart, and navigation icons | **Yes** |

### 3.2 Backend (`backend/`, `requirements.txt`)
| Technology | Requirement / Role | Exact Responsibility | Used In Production? |
| :--- | :--- | :--- | :---: |
| **Python** | `3.10+` (dev on `3.13.0`) | Runtime language for Flask API, URL/HTML extraction, ML inference, and tests | **Yes** |
| **Flask** (`>=3.0.0`) | HTTP API Framework | Serves `/`, `/health`, `/models`, `/predict`, `/analyze-website` (`backend/app.py`) | **Yes** |
| **Flask-CORS** (`>=5.0.0`) | Cross-Origin Resource Sharing | Authorizes React frontend origins (`localhost:5173` / configurable `CORS_ORIGINS`) | **Yes** |
| **Requests** (`>=2.31.0`) | Safe HTTP Client | Streaming webpage fetch with timeouts, disabled auto-redirects, socket inspection | **Yes** |
| **BeautifulSoup4** (`>=4.12.0`) | Static HTML DOM Parser | Parses `html.parser` safely (zero JavaScript execution) into structured counts & page text | **Yes** |
| **NumPy & Pandas** (`>=1.26`, `>=2.1`) | Numerical & Frame Structures | Builds `pd.DataFrame` inputs and validates numeric types/NaNs cleanly for pipelines | **Yes** |
| **Joblib** (`>=1.4.0`) | Artifact Deserialization | Loads frozen `.joblib` (`all_55`, `url_domain_23`) and legacy `.pkl` models once at startup | **Yes** |
| **Gunicorn** (`>=21.2.0`) | Production WSGI Server | Referenced in `Procfile` for future Linux/cloud WSGI deployment (not needed locally on Windows) | **Deployment Ready** |

### 3.3 Machine Learning & Explainability (`combined_ml/`, `ml_training/`)
| Technology | Experimentation Role | Active Production Role |
| :--- | :--- | :--- |
| **LightGBM** (`>=4.3.0`) | Benchmarked & hyperparameter-tuned in Phases 3A–3D | **Active Primary (`55f`) & Fallback (`23f`) production classifiers** |
| **Scikit-learn** (`>=1.5.0`) | Preprocessing (`SimpleImputer`), `ParameterSampler`, metrics, RF, ExtraTrees, HistGradientBoosting, LogisticRegression, MLP, DecisionTree, Naive Bayes | Runs frozen `SimpleImputer(strategy="median")` inside both active `Pipeline`s + legacy `url11` fallback models |
| **XGBoost** (`>=2.1.0`) | Strong Phase 3A baseline & Phase 3B tuned contender | Preserved in legacy `url11` `.pkl` benchmark archive (`ml_model/`) only — **not** active `combined_router` predictor |
| **Random Forest** (`sklearn`) | Active `Best CV` model in legacy `url11` pipeline; benchmarked in Phase 3B/3D | Preserved only for `PHISHGUARD_PIPELINE_MODE=url11` rollback and `/models` legacy table |
| **SHAP** (`>=0.46.0`) | Global Beeswarm, local audits, and cross-source attribution stability analysis (Phase 3C) | **Active runtime `shap.TreeExplainer` for both `55f` & `23f` models** |
| **Matplotlib / Seaborn** | Offline Phase 2/3 evaluation plot generation (`combined_ml/reports/`, `ml_training/plots/`) | Experimentation / offline plotting only |

### 3.4 Development & Testing Tools
- **Git & GitHub**: Version control and synchronization with `Nikhilgbmsce/Phishing-Website`.
- **VS Code / Python `unittest`**: Automated backend, security, schema, and E2E integration suites (`tests/`).
- **Vite Production Build & Node SSR Verification (`verify_react_ssr.mjs`)**: Verified bundle compilation and React 18 component rendering cleanly. *(Note: Interactive Chrome DevTools viewport captures could not run in Phases 5–6 because Chrome remote debugging was disabled on the host.)*

---

## Chapter 4: Complete System Architecture

PhishGuard AI separates user interaction (**React SPA**), API orchestration (**Flask**), SSRF-safe webpage inspection (**Validator + Scanner + Extractor**), intelligent model selection (**ProductionInferenceRouter**), and **SHAP attribution**:

```mermaid
flowchart TD
    A["User (Browser @ http://localhost:5173)"] --> B["React 18 Frontend (5 Routes + PredictionContext)"]
    B -->|"Axios POST /predict {url, include_html: true}"| C["Flask Backend (backend/app.py @ :5000)"]
    C -->|"Validate HTTP/HTTPS, DNS & SSRF"| D["URL Validation (url_validator.py + url_utils.py)"]
    D -->|"Public & Safe Host"| E["Website Scanner (website_scanner.py)"]
    D -->|"SSRF Blocked / DNS Fail"| FAIL["HTML Unavailable Report"]
    E -->|"HTTP < 400, HTML MIME, <= 2 MB"| F["HTML & Content Extraction (html_extractor.py + offline_extractor.py)"]
    E -->|"Timeout / HTTP >= 400 / PDF / Empty"| FAIL
    F --> G["Feature Extraction (23 URL/Domain + 23 HTML + 9 Content)"]
    FAIL --> G
    G --> H["Production Inference Router (backend/combined_router.py)"]
    H -->|"Case A: Meaningful DOM"| M1["Combined LightGBM (all_55, th=0.50)"]
    H -->|"Case B: HTML Unavailable"| M2["Fallback LightGBM (url_domain_23, th=0.65)"]
    H -->|"Case C: Incomplete Static DOM"| M3["Fallback LightGBM (23f, th=0.65, Uncertain Flag)"]
    M1 --> P["Calibrated % Prediction (Phish + Legit = 100%)"]
    M2 --> P
    M3 --> P
    P --> S["SHAP Explanation (shap.TreeExplainer for Selected Model)"]
    S -->|"Unified JSON Response"| R["React Results Interface (Gauge, Mode, SHAP, HTML Evidence)"]
```

### Component Breakdown & Communication
1. **Frontend -> Backend Communication**: When a user enters a URL on `/analyzer`, `PredictionContext.jsx` clears stale results immediately, validates basic client syntax, and sends **one** `POST /predict` request (`{"url": "...", "include_html": true}`). Sending one unified request prevents scraping the target URL twice and guarantees the ML prediction, SHAP values, and HTML evidence correspond to the exact same fetch.
2. **Backend Validation & Safe Fetch**: `app.py` normalizes the URL (`normalize_canonical_url`), invokes `scan_and_extract_website(...)` (unless `include_html: false`), and passes the scan report to `inference_router.predict(...)`.
3. **Three Routing Cases**:
   - **Case A (`combined_url_html`)**: Meaningful DOM found (`links >= 1` OR `forms >= 1` OR `scripts >= 1` OR `visible_text_length >= 50`, plus `http_status < 400`). Runs **55-feature Combined LightGBM** (`th = 0.50`).
   - **Case B (`url_only_fallback`)**: HTML unavailable (network failure, timeout, SSRF block, `HTTP >= 400`, non-HTML MIME, empty/oversized payload, or `include_html: false`). Runs **23-feature URL-Only Fallback LightGBM** (`th = 0.65`).
   - **Case C (`incomplete_dom_fallback`)**: HTTP `200` parsed HTML, yet all DOM completeness counts fall below minimums (e.g., blank React/Vue SPA container `<div id="root"></div>`). Runs **23-feature Fallback LightGBM** (`th = 0.65`) AND sets `uncertain_incomplete_dom = true`.

---

## Chapter 5: Frontend Explanation

The React application (`frontend-react/src/`) uses lazy-loaded routes inside `Layout.jsx` (`Navbar` + `main` + `Footer`), protected by `RouteErrorBoundary` (`App.jsx`) and shared state via `PredictionContext.jsx`.

### Page 1: Home (`/`, `HomePage.jsx`)
- **Purpose**: Introduce PhishGuard AI and surface live backend health/dataset statistics.
- **What the User Sees**: Hero section (`Stay One Step Ahead of Phishing Attacks`) with `CyberThreatRadar` animation, **Project Statistics** grid (`62,976` clean combined samples / `44,076` train / `9,445` test; Active Production Router `2 LightGBM`; Routed Features `55 / 23`; SHAP status), **How It Works** (3 steps), **Key Platform Features** (6 cards), SHAP showcase, and CTA buttons.
- **APIs Used**: Consumes live `GET /health` and `GET /models` telemetry passed down from `App.jsx`.

### Page 2: URL Analyzer (`/analyzer`, `AnalyzerPage.jsx`)
- **Purpose**: Run real-time phishing checks on any submitted URL.
- **What the User Sees & Interactive Flow**:
  1. URL input bar + **Analyze URL** button + **Clear** button + 6 safe/suspicious sample chips (`google.com`, `github.com`, `example.com`, typosquat, IP-based, shortened).
  2. Clicking Analyze triggers a **6-step progress tracker** (`Validating URL` -> `Connecting` -> `Retrieving HTML` -> `Extracting HTML` -> `Performing phishing analysis` -> `Displaying results`), while clearing previous results so stale scans never remain visible during loading.
  3. **Analyzed Target Summary**: Shows active `analysis_mode` pill (`Combined URL + HTML`, `URL-Only Fallback`, or `Incomplete DOM Fallback`), HTML inspection status, `model_version`, active model name, and decision threshold (`50%` or `65%`).
  4. **Uncertainty / Fallback Warning Banner**: Appears automatically whenever `uncertain_incomplete_dom` is true or fallback mode ran.
  5. **Prediction Results**: Semicircular `ProbabilityGauge` (`phishing_probability%` + `legitimate_probability%` = `100%`) and `ModelVotesList`.
  6. **Model Explanations & Feature Signals**: `FeatureSignalsGrid` (filterable by `All`, `URL & Domain`, `HTML Structure`, `Page Content`) alongside `ShapChart` (`shap_explanation_status` safe fallback if SHAP unavailable).
  7. **Website HTML Analysis (`WebsiteHtmlAnalysis.jsx`)**: Factual evidence panel showing `page_title`, `http_status`, redirect chain, forms/iframes/links/scripts, and security indicators cleanly separated from ML SHAP.
- **APIs Used**: Single unified `POST /predict` call with `{ url, include_html: true }`.

### Page 3: Model Dashboard (`/dashboard`, `DashboardPage.jsx`)
- **Purpose**: Display honest evaluation benchmarks without mixing datasets.
- **What the User Sees**:
  - **Top Production KPI Row & Banner**: `62,976` Combined Clean Samples (`44,076` train / `9,455` val / `9,445` held-out domain-disjoint test across `40,641` unique domains), **Combined LightGBM (`55f`)** (`95.46%` Test Acc, `0.9656` PR-AUC, `0.9866` ROC-AUC), side-by-side Recharts bar chart and comparison table contrasting **55f Combined (`th=0.50`)** vs. **23f Fallback (`th=0.65`)**.
  - **Strictly Separated Legacy UCI Section**: `Preserved Legacy UCI Benchmark (url11, n = 11,055)` with CV vs. Test Accuracy, ROC-AUC, Training Time Recharts plots, and 8-model comparison table.
- **APIs Used**: `GET /models`.

### Page 4: Explainable AI (`/explainability`, `ExplainabilityPage.jsx`)
- **Purpose**: Deep-dive view of the latest analyzed URL's SHAP breakdown (persisted across navigation via `PredictionContext`).
- **What the User Sees**: Latest verdict, percentage phishing probability, SHAP base rate (`base_value%`), **Top 3 Contributors** with category tags (`URL & Domain`, `HTML Structure`, `Page Content`) + human-readable explanation sentences, full Recharts horizontal diverging SHAP chart, separated **Pushing Toward Phishing (`+`)** vs **Pushing Toward Legitimate (`−`)** cards, and explicit guidance explaining how SHAP differs from raw HTML evidence. (Shows an empty-state CTA before any URL is scanned.)

### Page 5: Feature Explorer (`/features`, `FeaturesPage.jsx`)
- **Purpose**: Interactive searchable catalog of model inputs.
- **What the User Sees**: Schema toggle between **Production Schema (`55f` Combined / `23f` Fallback)** (from `src/data/combinedFeatures.js`) and **Legacy UCI Rollback Schema (`30f` Catalog / `11f` url11)** (from `src/data/uciFeatures.js`), live search box, Category pills (`URL & Domain`, `HTML Structure`, `Page Content`), Scope pills (`23f Fallback + 55f Combined` vs `55f HTML/Content Only`), and Reset button.

*Screenshot Note*: Earlier Phase 1.5 exploratory browser screenshots (`phase15_*.png`) remain archived from pre-Phase 4 work; because they reflect the outdated 11-feature UI prior to Phase 4–6 refinements and no Phase 6 live Chromium captures were taken, they are intentionally omitted rather than presenting mismatched screenshots.

---

## Chapter 6: Backend Explanation

### Core Backend Modules (`backend/`)

1. **`backend/app.py` (Flask API Entry Point)**
   - Initializes `ProductionInferenceRouter` **once** at startup and loads legacy `ml_model/*.pkl` benchmark metadata (`8` UCI models). Uses `_ensure_legacy_shap_loaded()` to lazily initialize the legacy 100-tree RF SHAP explainer only when `PHISHGUARD_PIPELINE_MODE=url11` or a manual 11-feature JSON vector is posted.
   - Exposes `GET /`, `GET /health`, `GET /models`, `POST /predict`, and `POST /analyze-website`, enforces `1 MB` `MAX_CONTENT_LENGTH`, configurable `CORS_ORIGINS`, and sanitized error payloads.
2. **`backend/combined_router.py` (`ProductionInferenceRouter`)**
   - Reads externalized settings from `backend/router_config.json`.
   - Implements `build_features_from_scan(raw_url, website_report)`, `is_meaningful_dom(feats)` (Case A/C boundary), `predict(raw_url, website_report)`, and `_compute_single_shap(...)` (verifying `sigmoid(-margin)` sign parity so positive SHAP strictly pushes toward Class `0 = Phishing`).
3. **`backend/url_validator.py`**
   - Pre-network URL syntax & security validator enforcing HTTP/HTTPS scheme, port bounds, IDNA Punycode normalization, internal hostname blocklist, obfuscated IP detection, IPv4/IPv6/NAT64 blocking, and DNS resolution verification via `socket.getaddrinfo`.
4. **`backend/website_scanner.py`**
   - Safe streaming HTTP fetcher implementing `CONNECT_TIMEOUT=5.0s`, `READ_TIMEOUT=8.0s`, `MAX_RESPONSE_BYTES=2 MB`, `MAX_REDIRECTS=5` (manual redirect destination re-validation), connected-socket peer IP check (`_verify_socket_peer_ip`), MIME/extension allowlisting, and content feature extraction (`extract_content_features_from_html`) inside `scan_and_extract_website()`.
5. **`backend/html_extractor.py`**
   - Parses static HTML cleanly using BeautifulSoup (`html.parser`) to compute structural metrics (`forms`, `iframes`, `hyperlinks`, `scripts`, `page_info`, `security_flags`), plain-English feature explanations, and non-binding security indicators.
6. **`ml_training/feature_extractor.py`**
   - Legacy deterministic parser mapping URLs into `11` UCI ternary integers (`-1, 0, 1`) used strictly for `url11` rollback and direct 11-feature JSON vectors.

### Request Lifecycle (`POST /predict` in Default `combined_router` Mode)
```text
Client submits {"url": "https://example.org/login"}
  1. app.py -> normalize_canonical_url() validates syntax & scheme (HTTP 400 on invalid syntax).
  2. app.py -> scan_and_extract_website() validates DNS/SSRF -> fetches HTML safely -> parses DOM + content features.
  3. combined_router.py -> build_features_from_scan() assembles 23 URL/Domain features + (if HTTP < 400 & HTML ok) 32 HTML/Content features.
  4. combined_router.py -> Routes Case A (55f, th=0.50), Case B (23f, th=0.65), or Case C (23f, th=0.65, uncertain=True).
  5. combined_router.py -> Runs clf.predict_proba(), scales probabilities to 100%, computes top-10 SHAP contributors.
  6. app.py -> Returns unified JSON with prediction, SHAP explanations, active feature details, and html_inspection_evidence.
```

---

## Chapter 7: Dataset Collection and Preparation

All statistics below were verified from `combined_data/reports/combined_quality_report.json` and `ml_model/model_metadata.json`.

### 7.1 Combined Multi-Source Corpus (`combined_features_v2`)
1. **CompPhish v4**: Discovered `15,358` paired URL+HTML records (`7,204` phishing / `8,154` legitimate).
2. **Ariyadasa 2021**: Discovered `80,000` paired URL+HTML records (`30,000` phishing / `50,000` legitimate) with valid timestamps.
3. **Raw Combined Total**: `95,358` records.

### 7.2 Cleaning, Conflict Resolution & Deduplication
To guarantee integrity and eliminate trivial duplicates, **`32,382` records were quarantined** into `combined_data/quarantine/`:
- Exact HTML SHA-256 duplicates (`duplicate_html_sha256`): `19,451`
- Per-domain sample cap exceeded (`domain_cap_exceeded_max_25`): `11,509` (capped at `<= 25` samples per registrable domain so high-volume domains cannot dominate)
- Canonical URL duplicates (`duplicate_canonical_url`): `880`
- Conflicting labels on identical HTML or URL (`492` + `4`): `496`
- Invalid/malformed URLs: `46`

### 7.3 Final Clean Dataset & Domain-Grouped Splitting (Leakage Prevention)
- **Total Clean Retained Rows**: **`62,976`** across **`40,641`** unique registrable domains (`0` HTML/URL parse failures).
  - **Phishing (`label = 0`)**: **`14,517`** (`23.05%`)
  - **Legitimate (`label = 1`)**: **`48,459`** (`76.95%`; imbalance `3.34 : 1`, handled via `class_weight="balanced"` during LightGBM training)
  - **HTML Available (`html_available = 1`)**: `62,951` (`99.96%`); missing (`25` rows) preserved as `NaN` for training-only `SimpleImputer(strategy="median")`—**never zero-filled**.
- **Domain-Disjoint Split Strategy (`domain_splitter.py`, `0` domain overlap across splits)**:
  - **Training (`train_split.parquet`)**: **`44,076`** rows (`10,159` phishing / `33,917` legitimate)
  - **Validation (`val_split.parquet`)**: **`9,455`** rows (`2,182` phishing / `7,273` legitimate)
  - **Held-Out Test (`test_split.parquet`)**: **`9,445`** rows (`2,176` phishing / `7,269` legitimate)
- **Why Domain Grouping Matters**: If two URLs from `evil-bank.example` appear in both training and test sets, a model memorizes domain strings and inflates accuracy artificially. Domain-grouped splitting guarantees evaluation tests genuine unseen-domain generalization.

### 7.4 Preserved Legacy UCI Dataset (`dataset/phishing.csv`)
Retained strictly untouched (`11,055` rows: `8,844` train / `2,211` random 80/20 test, `11` ternary integer features) solely for historical benchmarking and `url11` rollback.

---

## Chapter 8: Feature Extraction

PhishGuard AI uses **55 canonical features** (`COMBINED_CORE_FEATURES` in `combined_ml/extraction/offline_extractor.py` and `selected_features.json`) across 4 conceptual groups (`20` URL + `3` Domain + `23` HTML Structure + `9` Website Content).  
*Important Note on Canonical Array Ordering*: While the **`23`-feature Fallback (`URL_DOMAIN_FEATURE_NAMES`)** places the 3 lexical domain features (`#21–#23`) immediately after the 20 URL features, the frozen **55-feature Combined (`selected_features.json`)** expects the 3 domain features at indices **`44–46`** right after the 23 HTML structure features (`#21–#43`) and before the 9 content features (`#47–#55`). Both `ProductionInferenceRouter` and offline extractors preserve exact array alignment automatically.

### Complete 55-Feature Schema Table

| Combined Idx | Feature Name | Group | In `23f` Fallback? | Meaning (Beginner-Friendly) |
| :-: | :--- | :--- | :---: | :--- |
| 1 | `url_length` | URL (20) | **Yes (#1)** | Total characters in normalized URL |
| 2 | `hostname_length` | URL | **Yes (#2)** | Character length of domain/hostname |
| 3 | `path_length` | URL | **Yes (#3)** | Character length of path after hostname |
| 4 | `query_length` | URL | **Yes (#4)** | Character length of `?key=val` query |
| 5 | `is_https` | URL | **Yes (#5)** | `1` if `https://`, `0` if plain `http://` |
| 6 | `has_ip_address` | URL | **Yes (#6)** | `1` if raw IP address used instead of domain |
| 7 | `is_shortener` | URL | **Yes (#7)** | `1` if domain matches known URL shortener (`bit.ly`, etc.) |
| 8 | `has_at_symbol` | URL | **Yes (#8)** | `1` if raw URL contains `@` credential trick |
| 9 | `double_slash_redirect` | URL | **Yes (#9)** | `1` if `//` appears inside the URL path |
| 10 | `hyphen_count_host` | URL | **Yes (#10)** | Count of `-` hyphens in hostname (common in brand spoofing) |
| 11 | `subdomain_count` | URL | **Yes (#11)** | Extra subdomain labels beyond domain + TLD |
| 12 | `non_standard_port` | URL | **Yes (#12)** | `1` if non-standard port (not 80/443) specified |
| 13 | `https_token_in_host` | URL | **Yes (#13)** | `1` if misleading `"https"` appears inside domain name |
| 14 | `has_userinfo_anomaly` | URL | **Yes (#14)** | `1` if username/password userinfo prefix appears in URL |
| 15 | `dot_count_url` | URL | **Yes (#15)** | Total `.` dots across normalized URL |
| 16 | `slash_count_path` | URL | **Yes (#16)** | Count of `/` path segments |
| 17 | `query_param_count` | URL | **Yes (#17)** | Number of query key parameters |
| 18 | `digit_ratio_url` | URL | **Yes (#18)** | Fraction of numeric digits `0–9` in URL |
| 19 | `special_char_count_url` | URL | **Yes (#19)** | Count of `? = & % _ - ~` characters in URL |
| 20 | `url_shannon_entropy` | URL | **Yes (#20)** | Randomness/complexity (Shannon entropy) of full URL |
| 21 | `html_available` | HTML (23) | No | `1` if webpage HTML extracted cleanly, else `0` |
| 22 | `total_forms` | HTML | No | Total `<form>` elements parsed |
| 23 | `password_fields` | HTML | No | Count of `<input type="password">` credential fields |
| 24 | `email_fields` | HTML | No | Count of `<input type="email">` or email fields |
| 25 | `hidden_fields` | HTML | No | Count of `<input type="hidden">` form fields |
| 26 | `external_form_actions` | HTML | No | Forms submitting credentials to a different domain |
| 27 | `empty_form_actions` | HTML | No | Forms with empty, `#`, or `javascript:` action targets |
| 28 | `suspicious_form_actions` | HTML | No | Forms using `mailto:` or suspicious action URI |
| 29 | `total_iframes` | HTML | No | Total `<iframe>` elements |
| 30 | `external_iframes` | HTML | No | Iframes loading third-party URLs |
| 31 | `suspicious_iframes` | HTML | No | Hidden or zero-pixel (`0x0` / `1x1`) iframes |
| 32 | `total_links` | HTML | No | Total `<a href>` links parsed from DOM |
| 33 | `external_links` | HTML | No | Links pointing outside page domain |
| 34 | `empty_links` | HTML | No | Placeholder `#` or `javascript:void(0)` links |
| 35 | `external_link_ratio` | HTML | No | `external_links / total_links` (`0.0` if 0 links) |
| 36 | `empty_link_ratio` | HTML | No | `empty_links / total_links` (`0.0` if 0 links) |
| 37 | `total_scripts` | HTML | No | Total `<script>` tags |
| 38 | `external_scripts` | HTML | No | `<script src="...">` hosted externally |
| 39 | `inline_scripts` | HTML | No | Inline `<script>...</script>` blocks |
| 40 | `unrelated_domain_scripts` | HTML | No | External scripts on unrelated registrable domains |
| 41 | `hidden_elements` | HTML | No | Elements styled `display:none` / `visibility:hidden` / `hidden` |
| 42 | `external_resources` | HTML | No | External stylesheets/media loaded off-domain |
| 43 | `meta_refresh_redirect` | HTML | No | `1` if `<meta http-equiv="refresh">` auto-redirects |
| 44 | `tld_length` | Domain (3) | **Yes (#21)** | Character length of suffix/TLD (no WHOIS/network needed) |
| 45 | `domain_digit_ratio` | Domain | **Yes (#22)** | Fraction of digits in hostname |
| 46 | `domain_shannon_entropy` | Domain | **Yes (#23)** | Shannon character entropy of hostname |
| 47 | `has_page_title` | Content (9) | No | `1` if page `<title>` is non-empty |
| 48 | `title_length` | Content | No | Character count of `<title>` |
| 49 | `domain_token_in_title` | Content | No | `1` if site domain label appears inside `<title>` |
| 50 | `suspicious_keywords_title` | Content | No | Credential/urgency keywords (e.g., `login`, `verify`, `urgent`) in `<title>` |
| 51 | `suspicious_keywords_body` | Content | No | Credential/urgency keywords found in visible body text |
| 52 | `has_meta_description` | Content | No | `1` if `<meta name="description">` is populated |
| 53 | `visible_text_length` | Content | No | Character length of cleaned visible text (excluding scripts/styles) |
| 54 | `button_count` | Content | No | Count of `<button>` / submit controls |
| 55 | `image_count` | Content | No | Count of `<img>` tags |

---

## Chapter 9: HTML-Based Website Inspection

### Step-by-Step Pipeline
1. **User submits URL** (e.g. `https://example.com/login`) to `POST /predict`.
2. **URL & SSRF Validation (`url_validator.py`)**: Confirms `http`/`https`, rejects malformed hosts, and resolves DNS to prove no A/AAAA record points to private/loopback/metadata IPs.
3. **Safe HTTP Request (`website_scanner.py`)**: Streams the response using `5s` connect / `8s` read timeouts, validates every `3xx` redirect destination manually (`<= 5` hops), verifies socket peer IP (`getpeername()`), enforces `2 MB` body cap, and requires MIME `text/html` or `application/xhtml+xml`.
4. **Static HTML Parsing (`html_extractor.py`)**: Parses bytes with `BeautifulSoup(html_text, "html.parser")` **without executing JavaScript**.
5. **HTML Structure Analysis**: Counts forms, password/email/hidden fields, external form targets, iframes, links, scripts, hidden CSS elements, and meta refreshes.
6. **Content Feature Extraction (`offline_extractor.py`)**: Extracts title length, `domain_token_in_title`, suspicious keyword counts, visible text length, buttons, and images.
7. **Routing (`combined_router.py`)**: Verifies `http_status < 400` and checks `is_meaningful_dom()`, then executes Case A (`55f`), Case B (`23f`), or Case C (`23f` uncertain).

### Simple Beginner Example
Suppose PhishGuard fetches this static phishing snippet from `http://verify-login.example/`:
```html
<html>
  <head><title>Verify Banking Password Now</title></head>
  <body>
    <form action="http://steal-creds.tk/collect.php">
      <input type="password" name="pw" />
    </form>
    <a href="#">Help</a>
  </body>
</html>
```
BeautifulSoup extracts **without running any code**: `password_fields = 1`, `external_form_actions = 1`, `empty_links = 1`, `empty_link_ratio = 1.0`, `domain_token_in_title = 0`, `suspicious_keywords_title = 3` (`verify`, `banking`, `password`).

### Why Static HTML Inspection Does Not Execute JavaScript
Executing arbitrary untrusted `<script>` inside headless Chrome/Puppeteer on a security scanner exposes the server to sandbox escapes, crypto-miners, infinite event loops, and 5–15x latency. Static BeautifulSoup parsing inspects DOM structure in **`~5 ms`** safely—though by design it cannot see DOM forms injected *after* page load by client-side JavaScript (handled safely via Case C incomplete-DOM uncertainty).

---

## Chapter 10: Machine Learning Algorithms

### Foundations Explained Simply
- **Decision Tree**: A flowchart of yes/no splits on feature values (e.g., `external_link_ratio > 0.6?`) leading to Phishing (`0`) or Legitimate (`1`).
- **Ensemble Learning**: Combining many trees so individual errors cancel out.
- **Random Forest vs. Gradient Boosting**:
  - **Random Forest** builds hundreds of independent deep trees in parallel on random subsets and averages their votes (**bagging**).
  - **Gradient Boosting** (**XGBoost**, **LightGBM**, **HistGradientBoosting**) builds trees *sequentially*—each new tree learns specifically to correct residual mistakes made by the previous trees.
- **Why LightGBM Is Fast and Accurate**: Uses **histogram-based binning** (bucketing continuous values cleanly instead of sorting every threshold) and **leaf-wise tree growth** (splitting whichever single leaf reduces loss most, bounded by `num_leaves` and `max_depth`). Key tuned knobs include `learning_rate` (step size per tree), `n_estimators` (number of trees), `num_leaves` (`63` for 55f / `45` for 23f), and L1/L2 regularization (`reg_alpha`, `reg_lambda`).

### Experimental Benchmark vs. Selected Production Models
In Phase 3A (`phase3a_baseline_results.json`), **6 algorithms** were evaluated on `val_split` (`n = 9,455`, all `55` features, threshold `0.50`):

| Algorithm | Category | Val Acc | Val Prec (`0`) | Val Recall (`0`) | Val F1 (`0`) | Val ROC-AUC | Val PR-AUC (`0`) | Val FPR | Production Status |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **XGBoost (`XGB`)** | Gradient Boosting | `95.12%` | `88.19%` | `91.06%` | `89.61%` | `0.9822` | `0.9588` | `3.66%` | Experimental / legacy `.pkl` only |
| **LightGBM (`LGB`)** | Gradient Boosting | `94.44%` | `85.48%` | `91.43%` | `88.35%` | `0.9814` | `0.9545` | `4.66%` | **Selected after Phase 3B tuning** |
| **HistGradientBoosting** | Histogram Boosting | `94.39%` | `85.51%` | `91.15%` | `88.24%` | `0.9813` | `0.9544` | `4.63%` | Experimental benchmark only |
| **Random Forest (`RF`)** | Bagged Trees | `94.12%` | `86.01%` | `89.00%` | `87.48%` | `0.9784` | `0.9461` | `4.34%` | Legacy `url11` primary only |
| **Extra Trees (`ET`)** | Randomized Trees | `90.93%` | `76.15%` | `88.36%` | `81.80%` | `0.9649` | `0.9159` | `8.30%` | Experimental benchmark only |
| **Logistic Regression** | Linear Baseline | `87.49%` | `67.34%` | `88.91%` | `76.63%` | `0.9447` | `0.8372` | `12.94%` | Experimental / legacy `.pkl` only |

### Why Tuned `LightGBM` Overtook Random Forest & XGBoost
After Phase 3B hyperparameter tuning (`n_estimators=600`, `num_leaves=63`, `max_depth=10`, `learning_rate=0.1`, `colsample_bytree=0.6`, `reg_alpha=3.0`, `reg_lambda=10.0`), Tuned **LightGBM** achieved the highest Validation **PR-AUC (`0.9647`)**, highest **ROC-AUC (`0.9841`)**, highest **F1 (`0.9020`)**, and **lowest False Positive Rate (`3.05%` vs `3.38%` XGBoost and `4.69%` Tuned Random Forest)**, cutting validation false alarms by ~35% relative to Tuned Random Forest while running native `TreeExplainer` in ~63 ms.

---

## Chapter 11: Two-Model Production Inference Architecture

`ProductionInferenceRouter` (`backend/combined_router.py` + `backend/router_config.json`) manages two frozen pipelines loaded once at startup:

| Role | Artifact | Schema | Decision Threshold | Role in Production |
| :--- | :--- | :---: | :---: | :--- |
| **Combined Model** | `selected_phase3b_candidate.joblib` | `all_55` (`55`) | **`0.50`** | Primary predictor when HTML is intact & meaningful |
| **Fallback Model** | `selected_fallback_model.joblib` | `url_domain_23` (`23`) | **`0.65`** | Dedicated predictor when HTML is missing, error/WAF blocked, or incomplete DOM |

### Routing Decisions Explained
- **Case A (`combined_url_html`)**: Website returned `HTTP < 400`, parsed clean HTML, and passed `is_meaningful_dom()` (`links >= 1` or `forms >= 1` or `scripts >= 1` or `visible_text_length >= 50`). Uses **55f Combined LightGBM** (`th = 0.50`).
- **Case B (`url_only_fallback`)**: HTML failed (unreachable host, timeout, SSRF blocked, `HTTP 403/500`, non-HTML MIME, empty/oversized payload, or `include_html: false`). Uses **23f Fallback LightGBM** (`th = 0.65`) — completely avoiding the `16.59%` recall collapse seen when running `55f` imputation on missing HTML.
- **Case C (`incomplete_dom_fallback`)**: HTML `HTTP 200` succeeded, but static DOM is nearly empty (all `dom_completeness` checks fail). Routes cleanly to **23f Fallback LightGBM** (`th = 0.65`), sets `uncertain_incomplete_dom = true`, and displays a prominent UI warning rather than falsely flagging blank SPAs as phishing.

---

## Chapter 12: Explainable AI Using SHAP

**Explainable AI (XAI)** answers *how much each feature pushed a prediction up or down*. PhishGuard AI uses **`shap.TreeExplainer`**, which computes mathematically grounded **Shapley additive attributions** across decision-tree splits:
- **Positive SHAP (`+`, Red)**: Pushes predicted phishing risk **up** (`0 = Phishing`).
- **Negative SHAP (`−`, Teal)**: Pushes predicted risk **toward Legitimate**.
- **Global Drivers**: Across `9,455` validation sites (`global_shap_summary.json`), top overall contributors by `mean(|SHAP|)` were `total_links` (`0.7979`), `visible_text_length` (`0.7174`), `special_char_count_url` (`0.6081`), `domain_token_in_title` (`0.5525`), and `external_link_ratio` (`0.5299`).
- **Practical Single-Scan Example**: For `http://secure-verify-paypal-login-alert.tk/...` paired with suspicious HTML, positive SHAP weights (`+`) highlight high suspicious keyword counts, external form actions, and URL special characters pushing probability to `96.54%`; for `https://example.org/workspace/docs`, clean `total_links`, `visible_text_length`, and `is_https = 1` push probability safely down to `6.92%`.
- **Important Interpretation Guard**: SHAP explains *why the ML model assigned its probability score*; an individual high SHAP feature (such as `total_links` or `is_https = 0`) never independently proves malicious intent—analysts should weigh probabilities alongside HTML evidence.

---

## Chapter 13: Security Implementation

### What Is SSRF?
**Server-Side Request Forgery (SSRF)** happens when an attacker submits an internal address like `http://127.0.0.1:5000/health`, `http://192.168.1.1/admin`, or cloud metadata `http://169.254.169.254/latest/meta-data/` hoping the backend server will fetch private internal resources on their behalf.

### Implemented Protections (`url_validator.py`, `website_scanner.py`, `app.py`)
1. **HTTP/HTTPS Only**: Blocks `file://`, `ftp://`, `javascript:`, `gopher://`, spaces, embedded `@` userinfo.
2. **Hostname & Suffix Blocklist**: Blocks `localhost`, `.local`, `.internal`, `.intranet`, `.corp`, `.lan`, `.arpa`, and cloud metadata hosts.
3. **Private/Reserved & Obfuscated IP Blocking**: Detects decimal (`2130706433`), hex (`0x7f000001`), octal (`0177.0.0.1`), IPv4-mapped IPv6, NAT64 (`64:ff9b::/96`), loopback (`127/8`, `::1`), RFC 1918 (`10/8`, `172.16/12`, `192.168/16`), link-local/metadata (`169.254/16`), CGNAT (`100.64/10`), and non-global IPs.
4. **DNS Resolution & Redirect Validation**: Resolves A/AAAA records via `socket.getaddrinfo` before fetching, disables automatic redirects (`allow_redirects=False`), validates every `3xx` hop (`MAX_REDIRECTS = 5`), and verifies connected `getpeername()` IPs (`_verify_socket_peer_ip`).
5. **Resource Ceilings & Filtering**: Enforces `5s` connect timeout, `8s` read timeout, `2 MB` streaming HTML cap (`MAX_RESPONSE_BYTES`), `text/html` / `application/xhtml+xml` MIME allowlist, executable file extension blocks, `1 MB` Flask JSON request cap (`MAX_CONTENT_LENGTH`), and configurable `CORS_ORIGINS`.
6. **Zero JS Execution & Zero Path Leakage**: Never executes JavaScript and never leaks local file paths or raw stack traces in API responses.

### Remaining Security Limitations (Honest Scope)
- No per-IP rate limiting or API authentication is bundled into this local development build.
- `_verify_socket_peer_ip` verifies the connected peer IP right after socket connect rather than pinning DNS inside a custom `urllib3` transport pre-SYN.

---

## Chapter 14: API Documentation

Verified directly from `backend/app.py` (all probabilities are percentages `0.00` to `100.00` summing to `100%`; internal paths never exposed):

| Method | Path | Purpose | Inputs | Possible Errors |
| :--- | :--- | :--- | :--- | :--- |
| `GET` | `/` | Legacy HTML prototype | None | `404` if missing |
| `GET` | `/health` | Router, schema & SHAP status | None | `200 OK` |
| `GET` | `/models` | Separated `production_models[]` (`62,976`) + `legacy_uci` `models[]` (`11,055`) | None | `200 OK` |
| `POST` | `/predict` | Case A/B/C ML prediction + SHAP + HTML evidence (or 11f JSON vector) | `{"url": "https://...", "include_html": true}` | `400 {"error": ...}` on empty body / bad URL syntax; `413` if `> 1 MB` |
| `POST` | `/analyze-website` | Standalone static HTML + SSRF scan | `{"url": "https://..."}` | `400` if `url` missing; `200` with `inspection_status: "blocked"`/`"invalid_url"` |

See [API_DOCUMENTATION.md](API_DOCUMENTATION.md) for complete JSON request/response examples.

---

## Chapter 15: Model Evaluation and Results

Verified directly against frozen `combined_ml/results/phase3b/final_test_results.json`, `phase3d/final_test_results.json`, and `ml_model/model_metadata.json` (`0 = Phishing` positive class):

| Model & Dataset Split | Features | Threshold | Accuracy | Precision (`0`) | Recall (`0`) | F1 (`0`) | ROC-AUC | PR-AUC (`0`) | FPR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Combined `LightGBM`** (`test_split`, `n=9,445` domain-disjoint) | **`55`** | **`0.50`** | **`95.46%`** | **`88.36%`** | **`92.46%`** | **`90.37%`** | **`0.9866`** | **`0.9656`** | **`3.65%`** |
| **Fallback `LightGBM`** (`test_split`, `n=9,445` domain-disjoint) | **`23`** | **`0.65`** | **`88.31%`** | **`75.09%`** | **`73.71%`** | **`74.40%`** | **`0.9309`** | **`0.8341`** | **`7.32%`** |
| *Legacy UCI `Random Forest` (`url11`, `n=2,211` random split)* *(Non-comparable)* | *11* | *0.50* | *90.86%* | *92.19%* | *86.73%* | *89.38%* | *0.9624* | *—* | *—* |

### What Each Metric Means (In Plain English)
- **Accuracy**: Overall percentage of URLs predicted correctly (out of `9,445` unseen-domain test sites, `55f` gets `9,016` right).
- **Precision (`0`)**: When PhishGuard says *"Phishing"*, how often it is truly phishing (`88.36%`). High precision minimizes false alarms (`FPR = 3.65%`).
- **Recall (`0`)**: Out of all genuine phishing sites in the test set, how many PhishGuard caught (`92.46%` on `55f` = `2,012 / 2,176` caught).
- **F1-Score**: Harmonic mean balancing Precision and Recall (`90.37%`).
- **ROC-AUC & PR-AUC**: Threshold-independent ranking quality across all cutoffs (`PR-AUC = 0.9656` highlights strong performance on the minority phishing class).
- **Real-World Caveat**: Held-out benchmarks measure generalization across `9,445` unseen domains within CompPhish + Ariyadasa; they do not guarantee identical accuracy on arbitrary live internet traffic due to evolving phishing kits, WAF blocking, and JS-heavy SPAs.

---

## Chapter 16: Testing and Verification

Verified across Phases 1–6:
- **57 Automated Python Tests (`unittest`) — `57 / 57 Passed` (`32.463s`, OK)**: Covers Scenarios **A–H** (meaningful HTML, `403`/fetch fail, empty body, incomplete SPA DOM uncertainty, invalid URL `400`, unsupported MIME `application/pdf`, timeouts, localhost/private/metadata/redirect SSRF blocking), exact `55f`/`23f` ordering, `100%` probability sum, class-0 SHAP sign & nonfatal failure fallback, `url11` rollback, `1 MB` payload guard, schema parity with `combinedFeatures.js`, and warm latency (`< 100 ms` per inference).
- **React 18 SSR Verification (`verify_react_ssr.mjs`) — `13 / 13 Passed`**: Verified zero uncaught runtime errors across all 5 routes (`/`, `/analyzer`, `/dashboard`, `/explainability`, `/features`) and UI components.
- **React Production Build (`vite build`) — Exit `0`**: Cleanly built chunked production bundle (`dist/`).
- **Measured Performance (Idle `combined_router`)**: Router cold load `3.75s` (full app cold import incl. legacy `.pkl` files `32.10s`), URL extraction `1.40 ms`, HTML parse `4.89 ms`, SHAP `63.20 ms`, warm Flask `/predict` `84.34 ms` (Case A) / `38.65 ms` (Case B excl. external network RTT).
- **Uncompleted Browser Check Note**: Multi-viewport live interactive Chromium captures (`1920×1080`, `1366×768`, `1024×768`, `768×1024`, `390×844`) did not run via Chrome DevTools MCP because Chrome remote debugging was disabled on the host machine; responsive behavior was validated via CSS breakpoints (`global.css`, `phase2.css`, `phase3.css`) and SSR/Vite builds.

---

## Chapter 17: Project Folder Structure

```text
phishing_detection/
├── README.md                              # Project summary & documentation index
├── PHISHGUARD_AI_COMPLETE_PROJECT_GUIDE.md# This comprehensive 20-chapter guide
├── START_APP.bat / START_BACKEND.bat / START_FRONTEND.bat  # Windows two-terminal launchers
├── requirements.txt / Procfile / .env.example / .gitignore
├── docs/                                  # Focused companion docs (Quick Start, Architecture, Tech, Dev)
├── backend/
│   ├── app.py                             # Flask REST API, router integration, rollback & security limits
│   ├── combined_router.py                 # ProductionInferenceRouter (Case A/B/C & class-0 SHAP)
│   ├── router_config.json                 # Model paths, thresholds (0.50 / 0.65) & DOM completeness config
│   ├── url_validator.py                   # Strict scheme, obfuscated IP, NAT64 & DNS SSRF protection
│   ├── website_scanner.py                 # Safe streaming fetcher, manual redirects & content extraction
│   └── html_extractor.py                  # BeautifulSoup static HTML indicator & explanation parser
├── frontend-react/
│   ├── index.html / package.json / vite.config.js / .env.example
│   └── src/
│       ├── App.jsx                        # 5-route router + RouteErrorBoundary + PredictionProvider
│       ├── context/PredictionContext.jsx  # Unified single-call /predict state & stale-result clearing
│       ├── services/api.js                # Axios REST client targeting VITE_API_BASE_URL
│       ├── data/ (combinedFeatures.js, uciFeatures.js)
│       ├── pages/ (HomePage, AnalyzerPage, DashboardPage, ExplainabilityPage, FeaturesPage)
│       ├── components/ (Navbar, Footer, Layout, ProbabilityGauge, ShapChart, FeatureSignalsGrid, WebsiteHtmlAnalysis, ...)
│       └── styles/ (global.css, phase2.css, phase3.css)
├── combined_ml/
│   ├── adapters/ preprocessing/ extraction/ validation/ splitting/ training/ explainability/ inference/ scripts/
│   ├── models/ (phase3b/selected_phase3b_candidate.joblib, phase3d/selected_fallback_model.joblib)
│   └── results/ (phase3a..phase3d JSON evaluation metrics, SHAP summaries, threshold configs)
├── dataset/phishing.csv                   # Original preserved 2015 UCI dataset (11,055 rows)
├── ml_model/                              # Frozen legacy url11 .pkl models & model_metadata.json
├── ml_training/                           # Original UCI url11 feature_extractor.py & training scripts
└── tests/                                 # 57 automated Phase 1–6 tests
```

---

## Chapter 18: Installation and Execution Guide

### Prerequisites
- **Python 3.10+** and **Node.js 18+ (`npm`)**.
- **Trained Models Included Automatically**: Cloning the repository downloads both required runtime LightGBM models (`combined_ml/models/phase3b/selected_phase3b_candidate.joblib` [`3.55 MB`] and `combined_ml/models/phase3d/selected_fallback_model.joblib` [`1.89 MB`]) plus the preserved legacy `ml_model/*.pkl` rollback files—no manual model download is required. *(Large offline `5.8 GB` raw HTML archives and experimental Random Forest `.joblib` binaries remain excluded in `.gitignore`.)*

### Step-by-Step Setup (Windows PowerShell Two-Terminal Workflow)

1. **Clone the repository**:
   ```powershell
   git clone https://github.com/Nikhilgbmsce/Phishing-Website.git
   cd Phishing-Website
   ```
2. **Terminal 1 — Backend Setup & Start (`:5000`)**:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   copy .env.example .env
   python backend\app.py
   ```
3. **Terminal 2 — Frontend Setup & Start (`:5173`)**:
   ```powershell
   cd frontend-react
   copy .env.example .env
   npm install
   npm run dev
   ```
4. **Open in Browser**: Navigate to `http://localhost:5173` (or `http://127.0.0.1:5173`). Confirm green `API Online · PhishGuard Combined LightGBM` pill in the top navigation bar. *(Or use `.\START_APP.bat` on Windows to automate Steps 2–4.)*

### Quick Troubleshooting
- **"API Offline"**: Verify Terminal 1 finished loading both LightGBM models and shows `* Running on http://127.0.0.1:5000`, and `frontend-react/.env` sets `VITE_API_BASE_URL=http://127.0.0.1:5000`.
- **Legacy Rollback**: Set `$env:PHISHGUARD_PIPELINE_MODE="url11"` before `python backend\app.py`.

---

## Chapter 19: Limitations and Future Enhancements

### Current Limitations (Honest Scope)
- **No JS Execution**: Dynamically injected JavaScript login forms trigger Case C (`incomplete_dom_fallback`) rather than full SPA DOM rendering.
- **Automated Bot / WAF Blocks**: Cloudflare or firewall challenges (`HTTP 403/503`) safely divert analysis to the lower-recall 23-feature URL fallback (`73.71%` recall vs. `92.46%` combined).
- **Cross-Source Distribution Shift**: Fallback models degrade when tested strictly across dissimilar historical collections (`55.79%` accuracy CompPhish -> Ariyadasa).
- **False Positives & False Negatives Still Occur**: Held-out error rates (`3.65%` FPR / `7.54%` FNR on `55f`) mean outputs should support analyst judgment, not blind auto-blocking without review.
- **Hardening Needed Before Public Cloud Hosting**: Currently lacks API rate limiting (`Flask-Limiter`), user authentication, and strict pre-SYN custom `urllib3` DNS pinning.

### Future Enhancements *(Not Yet Implemented)*
- Container-isolated optional headless rendering for Case C JavaScript SPAs.
- Pre-SYN socket IP pinning adapter + API rate limiting and analyst auth.
- Periodic active-learning retraining pipeline using newly labeled telemetry + live threat feeds.

---

## Chapter 20: Conclusion and Glossary

### Conclusion
PhishGuard AI delivers an end-to-end, research-grounded phishing detection platform combining **62,976 domain-grouped URL+HTML samples**, tuned **55-feature & 23-feature LightGBM classifiers**, resilient **three-regime inference routing**, defense-in-depth **SSRF security**, additive **SHAP explainability**, and an accessible **React 18 SaaS dashboard**, verified by **57 automated tests** and clean React builds.

### Beginner Glossary
- **Phishing**: Deceptive fake websites imitating trusted brands to steal passwords or financial data.
- **HTML & DOM**: The webpage markup language (`HTML`) and its tree of structured elements like forms, links, and scripts (`DOM`) parsed by BeautifulSoup.
- **API, Flask & React**: An `API` is the HTTP JSON contract connecting the `Flask` Python backend (`:5000`) to the `React` interactive frontend (`:5173`).
- **Random Forest vs. Gradient Boosting vs. LightGBM**: `Random Forest` averages independent decision trees; `Gradient Boosting` trains sequential error-correcting trees; `LightGBM` accelerates boosting via histogram binning and leaf-wise growth.
- **Fallback Model**: Our secondary `23`-feature URL-only LightGBM classifier invoked automatically whenever live webpage HTML is missing, blocked, or incomplete.
- **SHAP (`TreeExplainer`)**: Game-theoretic attribution explaining how each extracted feature shifted a prediction toward Phishing (`+`) or Legitimate (`−`).
- **SSRF**: Server-Side Request Forgery—attack tricking a server into fetching private internal/localhost addresses (`127.0.0.1`, `169.254.169.254`).
- **Precision & Recall**: `Precision` = accuracy of Phishing alerts (`TP / (TP + FP)`); `Recall` = fraction of all real phishing sites caught (`TP / (TP + FN)`).
- **F1-Score, ROC-AUC & PR-AUC**: `F1` balances precision and recall; `ROC-AUC` measures overall ranking across cutoffs; `PR-AUC` evaluates ranking precision-recall trade-off on the minority phishing class.
