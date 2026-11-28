# PhishGuard AI — Explainable & Lightweight Machine Learning-Based Phishing Website Detection

**PhishGuard AI** is a full-stack cybersecurity and Explainable AI (XAI) web application that detects phishing websites directly from URL characteristics and explains every prediction using **SHAP (SHapley Additive exPlanations)**.

It pairs a **Python Flask** ML inference backend (serving **8 trained classifiers** and `shap.TreeExplainer`) with a responsive **React 18 + Vite** cybersecurity SaaS dashboard.

---

## 1. Project Overview

PhishGuard AI analyzes any submitted HTTP/HTTPS URL, deterministically extracts **11 URL-based features** matching the UCI Phishing Websites schema, executes `predict_proba()` across **8 genuinely trained machine learning models**, and computes live per-feature **SHAP** attributions so users can see *why* a website is classified as **Legitimate** or **Phishing**.

## 2. Problem Statement

- Traditional URL blocklists are reactive and fail to stop newly registered phishing domains during the critical first hours of an attack.
- Standard machine learning classifiers act as opaque black boxes, giving a prediction score without explaining which URL signals contributed to the risk.
- Many UCI Phishing Websites implementations train models on all **30** dataset features (including live webpage DOM, WHOIS age, DNS, and discontinued PageRank/Alexa traffic features) but silently fill unavailable features with `0` (`Suspicious`) or `1` (`Legitimate`) during URL-only inference—causing severe **training/inference distribution mismatch**.

## 3. Project Objectives

1. Eliminate training/inference feature mismatch by training and serving a dedicated **11-feature URL-only pipeline (`url11`)**.
2. Prevent test-set leakage by executing an 80/20 stratified split before preprocessing and selecting the primary model strictly via **5-fold Stratified Cross-Validation** on training data.
3. Compare **8 lightweight-to-ensemble ML algorithms** on the authentic **11,055-sample UCI Phishing Websites dataset**.
4. Provide mathematically additive **SHAP TreeExplainer** attributions for every live prediction.
5. Deliver a responsive 5-page **React + Vite** dashboard backed by a CORS-enabled **Flask REST API**.

---

## 4. Technologies Used

### Frontend (`frontend-react/`)
| Technology | Version | Purpose |
| :--- | :--- | :--- |
| **React.js** (`react`, `react-dom`) | `18.3.1` | Modular component UI, hooks, Context state, and `React.lazy` route splitting |
| **Vite** (`@vitejs/plugin-react`) | `6.4.6` / `4.7.0` | Fast HMR development server (`:5173`) and chunk-optimized production bundling |
| **React Router DOM** | `7.18.7` | Client-side navigation across all 5 routes |
| **Axios** | `1.21.1` | HTTP client consuming Flask endpoints (`GET /health`, `GET /models`, `POST /predict`) |
| **Recharts** | `2.15.4` | Responsive SVG charts (Model Accuracy, ROC-AUC, Training Time, SHAP Bar Chart) |
| **Lucide React** | `0.468.0` | Consistent cybersecurity and UI icons |
| **HTML5 & CSS3** | Standard | Dark navy + cyan/teal theme, Flexbox/Grid responsive layouts, SVG/CSS animations |

### Backend (`backend/`)
| Technology | Version | Purpose |
| :--- | :--- | :--- |
| **Python** | `3.13.0` | Runtime for ML pipeline, URL feature extraction, and API server |
| **Flask** | `3.1.3` | REST API server exposing `/health`, `/models`, `/predict`, and legacy `/` |
| **Flask-CORS** | `6.0.5` | Cross-Origin Resource Sharing for React (`localhost:5173` / `localhost:3000`) |
| **joblib** | `1.6.0` | Loads serialized `.pkl` models (`best_model.pkl`, `all_results.pkl`, `best_stack.pkl`) |
| **Gunicorn** | `>=21.2.0` | Production WSGI server referenced in `Procfile` |

### Machine Learning, Data & XAI (`ml_training/`, `ml_model/`)
| Technology | Version | Purpose |
| :--- | :--- | :--- |
| **scikit-learn** | `1.9.1` | Stratified split, 5-fold CV, metrics, `RandomForest`, `DecisionTree`, `LogisticRegression`, `GaussianNB`, `MLPClassifier`, `StackingClassifier` |
| **XGBoost** | `3.4.1` | Gradient boosted trees (`XGBClassifier`) |
| **LightGBM** | `4.7.0` | Histogram gradient boosted trees (`LGBMClassifier`) |
| **SHAP** | `0.54.1` | `shap.TreeExplainer` for per-prediction feature attributions |
| **NumPy & Pandas** | `2.5.4` / `3.1.1` | Dataset loading, label remapping, and `(1, 11)` `float64` inference vectors |
| **Matplotlib & Seaborn** | `3.11.2` / `0.13.2` | Offline evaluation plots saved in `ml_training/plots/` |

---

## 5. System Architecture

```mermaid
flowchart TD
    U["User Browser (http://localhost:5173)"] --> R["React 18 + Vite Frontend (5 Routes + PredictionContext)"]
    R --> A["Axios REST Client (src/services/api.js)"]
    A -->|"GET /health, GET /models, POST /predict"| F["Flask REST API + CORS (backend/app.py @ :5000)"]
    F --> FE["URL Validation & Feature Extraction (ml_training/feature_extractor.py)"]
    FE -->|"(1, 11) float64 vector"| M["8 Trained ML Models (ml_model/*.pkl)"]
    M -->|"Primary Model: Random Forest"| P["Phishing & Legitimate Probabilities + 8 Votes"]
    M -->|"TreeExplainer(best_model.pkl)"| S["SHAP Feature Attributions & Base Value"]
    P --> J["JSON Response"]
    S --> J
    J --> R
```

1. **User** submits a URL in the React frontend (`/analyzer`).
2. **Axios** sends `POST /predict` (`{"url": "..."}`) to Flask.
3. **Feature Extractor** validates scheme/hostname and extracts the **11** ordered UCI URL features.
4. **Trained ML Models** run `predict_proba(X)` across all **8** models (`Random Forest` as primary CV-selected model).
5. **SHAP TreeExplainer** computes additive feature contributions around `base_value = 0.4434`.
6. **React** displays the probability gauge, classification verdict, 8 model votes, 11 feature signals, and Recharts SHAP bar chart.

---

## 6. Project Folder Structure

```text
phishing_detection/
├── START_APP.bat                      # One-click Windows launcher (starts Backend + Frontend)
├── START_BACKEND.bat                  # Windows script to set up .venv & start Flask API
├── START_FRONTEND.bat                 # Windows script to install npm packages & start Vite
├── requirements.txt                   # Python dependencies for backend & ML pipeline
├── Procfile                           # Gunicorn WSGI process definition
├── .env.example                       # Backend environment template (PORT=5000)
├── .gitignore                         # Excludes .venv, node_modules, dist, __pycache__, .env
├── README.md                          # Complete project documentation
├── backend/
│   └── app.py                         # Flask REST API + CORS + SHAP service
├── dataset/
│   └── phishing.csv                   # Authentic UCI Phishing Websites dataset (11,055 x 31)
├── frontend/
│   └── prototype.html                 # Legacy single-file HTML prototype (retained for reference)
├── frontend-react/
│   ├── .env.example                   # Frontend environment template (VITE_API_BASE_URL)
│   ├── index.html                     # Root HTML entry
│   ├── package.json                   # Frontend dependencies & scripts
│   ├── package-lock.json              # Locked npm dependency tree
│   ├── vite.config.js                 # Vite + Rollup manualChunks config
│   └── src/
│       ├── App.jsx                    # Lazy-loaded 5-route router + PredictionProvider
│       ├── main.jsx                   # React 18 root mount
│       ├── components/
│       │   ├── ApiStatusBanner.jsx    # Shared LoadingCard & ErrorCard states
│       │   ├── CyberThreatRadar.css   # Radar/shield CSS animations + reduced-motion
│       │   ├── CyberThreatRadar.jsx   # Animated Hero cybersecurity SVG illustration
│       │   ├── FeatureSignalsGrid.jsx # 11 extracted feature cards + 19-feature notice
│       │   ├── Footer.css / Footer.jsx
│       │   ├── Layout.jsx
│       │   ├── ModelVotesList.jsx     # Live 8-model voting breakdown
│       │   ├── Navbar.css / Navbar.jsx # Responsive 5-link navbar + mobile drawer + API pill
│       │   ├── ProbabilityGauge.jsx   # Animated semicircular SVG risk gauge
│       │   └── ShapChart.jsx          # Recharts horizontal diverging SHAP bar chart
│       ├── context/
│       │   └── PredictionContext.jsx  # Shared prediction state across /analyzer & /explainability
│       ├── data/
│       │   └── uciFeatures.js         # Complete 30-feature UCI metadata catalog
│       ├── pages/
│       │   ├── HomePage.jsx           # /
│       │   ├── AnalyzerPage.jsx       # /analyzer
│       │   ├── DashboardPage.jsx      # /dashboard
│       │   ├── ExplainabilityPage.jsx # /explainability
│       │   └── FeaturesPage.jsx       # /features
│       ├── services/
│       │   └── api.js                 # Axios client (/health, /models, /predict)
│       └── styles/
│           ├── global.css             # Base dark navy/cyan/teal theme & utilities
│           ├── phase2.css             # Home & Analyzer responsive styles
│           └── phase3.css             # Dashboard, Explainability & Features styles
├── ml_model/
│   ├── best_model.pkl                 # CV-selected RandomForestClassifier (2.94 MB)
│   ├── all_results.pkl                # All 8 fitted models + evaluation results (7.79 MB)
│   ├── best_stack.pkl                 # Fitted 7-model StackingClassifier (3.70 MB)
│   └── model_metadata.json            # Stored CV/test metrics, calibration bins & schema
└── ml_training/
    ├── data_loader.py                 # Strict real UCI CSV loader & schema validator
    ├── preprocess.py                  # Leak-free stratified 80/20 split & preprocessing
    ├── feature_extractor.py           # Shared 11-feature URL parser & validator
    ├── train.py                       # 5-fold CV training, CV selection, Stacking & calibration
    ├── evaluate.py                    # Matplotlib/Seaborn plot generator
    ├── main.py                        # Training orchestrator (--mode url11 | full30)
    └── plots/                         # 5 evaluation charts (.png)
```

---

## 7. Backend & Frontend Architecture Explained

### Flask Backend (`backend/app.py`)
- Loads `best_model.pkl`, `all_results.pkl`, `best_stack.pkl`, and `model_metadata.json` once at startup.
- Initializes `shap.TreeExplainer(primary_model)` once for fast per-request explanations.
- Configures `flask_cors.CORS` for local React development origins (`:5173`, `:3000`, `:5000`).
- Shares `ml_training/feature_extractor.py` directly so training and inference use identical column order and UCI integer encoding.

### React Frontend (`frontend-react/`)
- Uses `React.lazy()` and `<Suspense>` with `manualChunks` (`react-vendor`, `charts-vendor`, `icons-vendor`) for fast page loads.
- Uses `PredictionContext` so analyzing a URL on `/analyzer` preserves results when navigating to `/explainability`.
- Enforces responsive design across Desktop (`1440×900`), Laptop (`1366×768`), Tablet (`768×1024`), Mobile (`390×844`), and Small Mobile (`360×800`) with zero horizontal overflow, `:focus-visible` outlines, and `prefers-reduced-motion` support.

---

## 8. Machine Learning Models & Primary Model Selection

All **8 models** are trained on the `8,844`-sample training split (`11` URL features), evaluated via **5-fold Stratified CV** on `X_train` (3-fold CV estimation for Stacking), and tested on the `2,211`-sample held-out test set:

| Model | Weight | CV Acc | CV AUC | Test Acc | Test AUC | Brier | Precision | Recall | F1 | Train Time |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest (`Best CV`)** | Moderate | 90.56% | 0.9565 | 90.86% | 0.9624 | 0.0709 | 0.9219 | 0.8673 | 0.8938 | 4.22s |
| **XGBoost** | Heavy | 90.56% | 0.9578 | 90.91% | 0.9615 | 0.0703 | 0.9220 | 0.8684 | 0.8944 | 8.42s |
| **LightGBM** | Heavy | 90.39% | 0.9571 | 90.91% | 0.9615 | 0.0705 | 0.9248 | 0.8653 | 0.8940 | 2.21s |
| **Decision Tree** | Light | 90.35% | 0.9527 | 90.73% | 0.9541 | 0.0734 | 0.9217 | 0.8643 | 0.8920 | 15.53s |
| **Neural Net (MLP)** | Heavy | 90.06% | 0.9457 | 89.69% | 0.9450 | 0.0824 | 0.9105 | 0.8510 | 0.8797 | 4.74s |
| **Logistic Regression** | Light | 89.16% | 0.9287 | 89.42% | 0.9318 | 0.0976 | 0.9126 | 0.8418 | 0.8758 | 12.50s |
| **Naive Bayes** | Very Light | 57.55% | 0.9174 | 57.58% | 0.9196 | 0.4225 | 0.5109 | 1.0000 | 0.6763 | 11.98s |
| **Stacking Ensemble** | Heavy | 90.31% | 0.9563 | 90.95% | 0.9627 | 0.0710 | 0.9230 | 0.8684 | 0.8948 | 38.42s |

### Why Random Forest Is the Selected Primary Model
- `train.py` selects the primary model strictly on training cross-validation accuracy (`cv_acc`, never `test_acc`) to prevent test-set leakage.
- **Random Forest** (`n_estimators=100, max_depth=10`) achieved the highest training CV accuracy (`90.56%`, `0.905585`), delivers `90.86%` test accuracy with `0.9624` ROC-AUC and a low `0.0709` Brier score, runs in milliseconds during inference, and supports exact probability-space `shap.TreeExplainer` explanations.

---

## 9. Dataset & Feature Extraction Methodology

- **Dataset**: UCI Phishing Websites Dataset (`dataset/phishing.csv`, UCI ID 327) — **11,055** rows × **31** columns (`6,157` Legitimate `1` [55.7%], `4,898` Phishing `-1` [44.3%]).
- **Label Mapping**: `-1 -> 0` (Phishing), `1 -> 1` (Legitimate).
- **Why 11 Features Instead of 30 During Live Scans**:
  - Out of the 30 UCI features, **11** are deterministically extractable from an HTTP/HTTPS URL string (`url11`).
  - The remaining **19** require live webpage HTML/DOM scraping, WHOIS queries, DNS lookups, or external/discontinued APIs (such as Google PageRank and Alexa traffic rank).
  - Auditing `phishing.csv` showed **14 of those 19 features contain zero `0` values (`0.0%`)** in training; filling unavailable features with `0` during live scans would create a training/inference mismatch. Training a dedicated `url11` model eliminates this mismatch.

### All 30 UCI Features (`-1` = Phishing, `0` = Suspicious, `1` = Legitimate)

#### A. Address Bar-Based Features (9 — All URL-Extractable)
| # | Feature | Measures | Live URL? |
| :-: | :--- | :--- | :---: |
| 1 | `having_IP_Address` | IPv4/IPv6/hex IP used in hostname (`-1`) vs domain (`1`) | Yes |
| 2 | `URL_Length` | `<54` (`1`), `54–75` (`0`), `>75` (`-1`) characters | Yes |
| 3 | `Shortining_Service` | Known URL shortener host (`bit.ly`, `tinyurl.com`, etc.) | Yes |
| 4 | `having_At_Symbol` | Presence of `@` character (`-1`) | Yes |
| 5 | `double_slash_redirecting` | Extra `//` redirect in path after scheme (`-1`) | Yes |
| 6 | `Prefix_Suffix` | Hyphen `-` inside hostname (`-1`) | Yes |
| 7 | `having_Sub_Domain` | Domain dot count excluding `www.` (`<=1 -> 1`, `2 -> 0`, `>=3 -> -1`) | Yes |
| 8 | `port` | Explicit non-standard port outside 80/443 (`-1`) | Yes |
| 9 | `HTTPS_token` | Deceptive `http`/`https` token embedded inside hostname (`-1`) | Yes |

#### B. Domain-Based Features (5 — 2 URL-Extractable, 3 External)
| # | Feature | Measures | Live URL? |
| :-: | :--- | :--- | :---: |
| 10 | `SSLfinal_State` | `http` (`-1`) vs `https` (`1`) scheme (live cert age external) | Yes (scheme) |
| 11 | `Abnormal_URL` | Structural IP/userinfo anomaly (`-1`) vs normal (`1`) | Yes (structural) |
| 12 | `Domain_registeration_length` | Remaining domain registration `<= 1` year | No (WHOIS) |
| 13 | `age_of_domain` | Domain age `< 6` months | No (WHOIS) |
| 14 | `DNSRecord` | Active DNS A/MX/NS record presence | No (DNS) |

#### C. HTML and JavaScript-Based Features (11 — All External)
| # | Feature | Measures | Live URL? |
| :-: | :--- | :--- | :---: |
| 15 | `Favicon` | Favicon loaded from external origin | No (DOM) |
| 16 | `Request_URL` | % of external images/videos/scripts (`>=61% -> -1`) | No (DOM) |
| 17 | `URL_of_Anchor` | % of unsafe/external `<a>` links (`>67% -> -1`) | No (DOM) |
| 18 | `Links_in_tags` | % of external `<meta>/<script>/<link>` URLs | No (DOM) |
| 19 | `SFH` | Form action empty/`about:blank` (`-1`) or external (`0`) | No (DOM) |
| 20 | `Submitting_to_email` | Form submits via `mailto:` (`-1`) | No (DOM) |
| 21 | `Redirect` | HTTP redirect chain count (`>=4 -> -1`, `2–3 -> 0`, `<=1 -> 1`) | No (HTTP) |
| 22 | `on_mouseover` | JS `onMouseOver` status bar spoofing | No (JS) |
| 23 | `RightClick` | Right-click context menu disabled by JS | No (JS) |
| 24 | `popUpWidnow` | Credential-prompting popup windows | No (JS) |
| 25 | `Iframe` | Hidden/external `<iframe>` overlays | No (DOM) |

#### D. Additional Website & Reputation-Based Features (5 — All External)
| # | Feature | Measures | Live URL? |
| :-: | :--- | :--- | :---: |
| 26 | `web_traffic` | Traffic rank (`>100k -> 0`, unranked `-> -1`) | No (Alexa retired) |
| 27 | `Page_Rank` | Google PageRank `< 0.2` (`-1`) | No (Discontinued) |
| 28 | `Google_Index` | Indexed in Google Search (`1`) vs unindexed (`-1`) | No (Search) |
| 29 | `Links_pointing_to_page` | Inbound backlinks count (`0 -> -1`, `1–2 -> 0`, `>2 -> 1`) | No (Crawler) |
| 30 | `Statistical_report` | Listed on PhishTank / StopBadware blocklists (`-1`) | No (Blocklists) |

---

## 10. Probabilities, Classification & SHAP Explainability

- **Probability & Classification**:
  - Trained models use `classes_ = [0, 1]` where `0 = Phishing` and `1 = Legitimate`.
  - `_predict_class_probs()` reads `phishing_probability = P(y = 0 | X)` using `classes_.index(0)`, sets `legitimate_probability = 1.0 - phishing_probability`, and assigns `label = 0` (`"phishing"`) if `phishing_probability >= 0.5`, else `1` (`"legitimate"`).
  - Risk levels shown in the UI: `HIGH` (`>= 70%`), `MEDIUM` (`30%–69.99%` or `label === 0`), `LOW` (`< 30%` and `label === 1`).
- **SHAP Implementation**:
  - `shap.TreeExplainer(primary_model)` runs on `Random Forest` in probability space (`base_value = 0.4434`).
  - **Positive SHAP (`+`)** increases phishing probability; **Negative SHAP (`-`)** decreases phishing probability toward Legitimate.
  - Contributions satisfy exact additivity: `base_value + sum(shap_values) == phishing_probability`.

---

## 11. API Endpoints (`http://127.0.0.1:5000`)

| Method | Endpoint | Purpose | Request | Key Response Fields |
| :--- | :--- | :--- | :--- | :--- |
| `GET` | `/health` | Service status, active schema, SHAP readiness | None | `status`, `pipeline_mode`, `feature_count`, `feature_names`, `best_model`, `shap_ready`, `shap_model`, `models_loaded` |
| `GET` | `/models` | Dataset counts & genuine CV/held-out metrics | None | `pipeline_mode`, `best_model`, `selection_criterion`, `dataset_samples`, `train_samples`, `test_samples`, `models[]` |
| `POST` | `/predict` | Extract features & run 8 models + SHAP | `{"url": "https://..."}` or 11-feature JSON | `phishing_probability`, `legitimate_probability`, `label`, `prediction`, `model_votes[]`, `feature_details[]`, `shap_values[]`, `base_value` |

Errors return HTTP `400` with `{"error": "<message>"}`.

---

## 12. Five Frontend Pages

1. **Home (`/`)**: Hero section with `"Stay One Step Ahead of Phishing Attacks"` and the decorative `CyberThreatRadar` SVG/CSS visualization, live Project Statistics (`/health`, `/models`), How It Works, 6 Key Platform Features, Explainable AI overview, and CTA banner.
2. **URL Analyzer (`/analyzer`)**: URL input with validation, 6 preset test URLs, semicircular probability gauge (`xx.xx%`), 8 live model votes with consensus summary, 11 URL feature signal cards (+ 19-feature exclusion notice), and Recharts SHAP bar chart.
3. **Model Dashboard (`/dashboard`)**: Live KPI cards, Best CV Model banner, 3 Recharts bar charts (Accuracy, ROC-AUC, Training Time), dataset metadata, and full 8-model comparison table.
4. **Explainable AI (`/explainability`)**: Preserves the latest analyzed URL from `/analyzer` via `PredictionContext`, displaying `base_value`, Top 3 contributing features, full Recharts SHAP chart, and separated Phishing (`+`) vs. Legitimate (`−`) contribution lists (or an informative empty state before any scan).
5. **Feature Explorer (`/features`)**: Searchable, category-filterable, and extraction-filterable catalog of all 30 UCI features with `-1 / 0 / 1` encoding meanings.

---

## 13. Installation & Running the Project

### Prerequisites
- **Python 3.10+** (verified on Python `3.13.0`)
- **Node.js 18+ & npm** (verified on Node `v25.2.1` / npm `11.6.2`)

### Quick Launch (Windows — Recommended)
1. Clone or download the repository:
   ```powershell
   git clone https://github.com/Nikhilgbmsce/Phishing-Website.git
   cd Phishing-Website
   ```
2. Double-click **`START_APP.bat`** (or run `.\START_APP.bat` in PowerShell). It automatically creates `.venv`, installs Python & npm dependencies if missing, starts both servers in separate terminals, and opens **http://localhost:5173**.

### Manual Setup (Windows PowerShell)

**1) Start the Flask ML Backend (`START_BACKEND.bat` or manual):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
python backend\app.py
```
Backend runs at `http://127.0.0.1:5000`.

**2) Start the React + Vite Frontend (`START_FRONTEND.bat` or manual, in a second terminal):**
```powershell
cd frontend-react
copy .env.example .env
npm install
npm run dev
```
Frontend runs at `http://localhost:5173`.

### Testing the Application
1. Open `http://localhost:5173` and verify the green `API Online · Random Forest` indicator in the top navigation bar.
2. Go to **URL Analyzer** (`/analyzer`) and test:
   - Legitimate: `https://www.google.com` (`0.08%` phishing risk)
   - Suspicious: `http://secure-paypa1.tk/verify` (`37.50%` under Random Forest; MLP/LR/NB flag Phishing)
   - Invalid URL: `not-a-url` (verifies validation alert and clearing of stale results)
3. Visit **Explainable AI** (`/explainability`) to confirm your latest scan persists and inspect positive vs. negative SHAP contributors.
4. Visit **Model Dashboard** (`/dashboard`) and **Feature Explorer** (`/features`) to verify live `/models` charts and 30-feature filters.

---

## 14. Known Limitations

- **URL-Only Feature Scope (`11` of `30` features)**: Live scans do not fetch target webpages, WHOIS, DNS, or external rankings, trading ~6.5% UCI benchmark accuracy (`90.86%` vs `97.38%`) for fast, deterministic, scrape-free predictions.
- **Lexical Equivalence**: Distinct domains with identical URL structure (e.g., `https://www.google.com` and `https://example.com`) produce identical 11-feature vectors.
- **UCI `Prefix_Suffix` Skew**: In the published UCI dataset, `Prefix_Suffix = 1` (no hyphen in hostname) occurs exclusively on legitimate samples (`1,465 / 1,465`), which lowers risk scores on hyphenless suspicious URLs like `http://192.168.1.1/paypal-login`.

## 15. Future Enhancements

- Asynchronous, timeout-guarded **HTML/DOM, TLS certificate, WHOIS, and DNS** extraction.
- Retraining on a modern **raw-URL phishing dataset** (character n-grams, Shannon entropy, brand typosquatting similarity).
- Live threat-intelligence blocklist integration (PhishTank / OpenPhish / Tranco).
- Persistent scan history database and analyst authentication.
