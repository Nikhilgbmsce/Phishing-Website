# Phase 2A — Combined Dataset Research & Existing ML Pipeline Audit

This document records the **Task 1 audit** of the existing PhishGuard AI ML architecture and the **Task 2 research** into verified, publicly available datasets containing phishing/legitimate URLs, archived HTML source code, DOM content, and provenance metadata.

> [!IMPORTANT]
> No existing model weights, UCI CSV data, API endpoints, or React components were modified during Phase 2A. All dataset numbers below reflect verified published metadata and local codebase inspection—no sample counts or labels were fabricated.

---

## 1. Task 1: Audit of Existing PhishGuard AI ML Architecture

Inspection of `ml_training/`, `dataset/`, `ml_model/`, and `backend/` confirms the current production system operates strictly as follows:

| Component | File | Current State & Key Findings |
| :--- | :--- | :--- |
| **Dataset** | `dataset/phishing.csv` | Authentic **UCI Phishing Websites Dataset (ID 327)** — `11,055` rows × `31` columns (`30` pre-encoded ternary features in `{-1, 0, 1}` + `Result` in `{-1, 1}`). Contains **zero raw URLs, zero raw HTML, zero domain names, and zero timestamps**. |
| **Data Loader** | `ml_training/data_loader.py` | Enforces exact `30` UCI column names (`FEATURE_NAMES`). Note: includes `generate_sample_data()` fallback only when `--synthetic` is passed; production training uses authentic CSV. |
| **Feature Extractor** | `ml_training/feature_extractor.py` | Extracts `URL_FEATURE_NAMES` (`11` URL-only UCI features: `having_IP_Address`, `URL_Length`, `Shortining_Service`, `having_At_Symbol`, `double_slash_redirecting`, `Prefix_Suffix`, `having_Sub_Domain`, `SSLfinal_State`, `port`, `HTTPS_token`, `Abnormal_URL`). Excludes the other `19` UCI features to avoid missing-value `0` mismatch. |
| **Preprocessing** | `ml_training/preprocess.py` | Remaps UCI `Result`: `-1 → 0 (Phishing)`, `1 → 1 (Legitimate)`. Performs `80/20` stratified split (`train=8,844`, `test=2,211`, `random_state=42`) **before** computing training-only medians. Cannot perform domain-grouped splitting because `phishing.csv` lacks domain identifiers. |
| **Training & Selection** | `ml_training/train.py` | Trains 7 base classifiers (`Naive Bayes`, `Logistic Regression`, `Decision Tree`, `Random Forest`, `XGBoost`, `LightGBM`, `Neural Net (MLP)`) via **5-fold Stratified CV on `X_train`** + `StackingClassifier` (`3`-fold CV estimation). Selects best model strictly by `cv_acc` (`Random Forest`: `90.56%` CV Acc, `90.86%` Test Acc, `0.9624` Test AUC). |
| **Model Artifacts** | `ml_model/` | `best_model.pkl` (`RandomForestClassifier`), `all_results.pkl` (8 models), `best_stack.pkl`, `model_metadata.json` (`pipeline_mode: "url11"`, `label_mapping: {"0": "Phishing", "1": "Legitimate"}`). |
| **Inference & SHAP** | `backend/app.py` | `/predict` builds `(1, 11)` `float64` matrix, selects `classes_.index(0)` for `phishing_probability`, returns 8 model votes, and runs `shap.TreeExplainer(primary_model)` (`base_value = 0.4434`). |
| **HTML Inspection** | `backend/url_validator.py`, `backend/website_scanner.py`, `backend/html_extractor.py` | Phase 1–1.5 evidence layer (`POST /analyze-website`). Uses `BeautifulSoup(..., "html.parser")` safely with SSRF checks, redirect validation, `2 MB` size cap, and zero JS execution. Currently independent of ML probabilities and SHAP. |

### Key Gap Identified by Audit
1. **UCI Dataset (`dataset/phishing.csv`) Cannot Support Combined URL + HTML Training:** It stores pre-discretized `-1/0/1` features from 2012–2015, includes retired signals (`Page_Rank`, Alexa `web_traffic`), omits raw URLs and archived HTML, and lacks domain grouping keys.
2. **Existing `html_extractor.py` is Already Reusable Offline:** Its BeautifulSoup parsing and extraction logic accepts `(html_text, final_url, redirect_chain)` cleanly without network access—making it directly reusable inside an offline feature pipeline once real archived HTML datasets are acquired.

---

## 2. Task 2: Publicly Available Dataset Evaluation

### 2.1 Candidate Datasets Comparison Matrix

| Dataset Name | Primary Source | Verified Samples | Available Features | Label Convention / Provenance | Actual Raw HTML Included? | License & Usage Restrictions | Collection Date / Timestamps |
| :--- | :--- | :---: | :--- | :--- | :---: | :--- | :--- |
| **CompPhish** *(Goenka et al.)* | Mendeley Data (`DOI: 10.17632/fmbs4kp9wz`) | **15,358** (`7,204` phishing, `8,154` legitimate) | Raw URLs, archived HTML files (`.txt`), `70` processed features, Data Dictionary | Binary Phishing vs. Legitimate (`phishing` / `legitimate` labeled) | **Yes** (archived `.txt` HTML source files) | Open access **CC BY** (cite *Data in Brief*, 2026) | **Yes** — collected **Sep 2024 – Aug 2025** |
| **Phishing Websites Dataset** *(Ariyadasa et al.)* | Mendeley Data (`DOI: 10.17632/n96ncsr5g4.1`) | **~80,000–83,275** (`30,000` phishing, `50,000` legitimate documented) | `index.sql` mapping (`rec_id`, `url`, `website` filename, `result`, `created_date`) + `.html` files | Binary (`1` = Phishing via PhishTank/OpenPhish/PhishRepo; `0` = Legit via Google Search/benchmarks) | **Yes** (individual `.html` webpage files) | **CC BY 4.0** (academic & commercial with attribution) | **Yes** — **Dec 2020 – Oct 2021** (`created_date` column) |
| **Phishpedia / PhishIntention Benchmarks** *(Lin et al., NUS)* | GitHub (`lindsey98/Phishpedia`, `lindsey98/PhishIntention`) | **~30,000** phishing benchmark samples (Phishpedia) | URLs, target brand labels, screenshots, **raw HTML contents** | Brand-targeted phishing + benign reference sets (OpenPhish-sourced) | **Yes** (raw HTML + screenshots) | Code is **CC0-1.0**; raw HTML/OpenPhish data is **academic / non-commercial research only** | Archive dates documented per release split |
| **Zenodo Phishing Website Dataset** | Zenodo (`zenodo.org`) | Multi-GB batch archives (`phishing_*.zip`, `not-phishing_*.zip`) | Raw HTML, page text, CSS, screenshots, WHOIS/SSL metadata | Binary (`phishing` vs. `not-phishing`) | **Yes** (archived `.html` in zip batches) | **CC BY 4.0** | Metadata varies by batch record |
| **HTMLPhish Corpus** *(Opara et al.)* | IEEE / IJCNN (`arXiv` reference) | **>50,000** webpages reported in paper | Deep-learning HTML tag/text token corpus | PhishTank + Tranco/benign crawls | Paper-compiled corpus (not centrally packaged raw archive) | Academic publication reference | Paper window (~2019–2020) |
| **PhiUSIIL Phishing URL Dataset** *(Prasad & Chandra)* | UCI ML Repo (`ID: 967`) & Mendeley Data | **235,795** (`100,945` phishing, `134,850` legitimate) | `54` tabular URL + HTML-source-derived features + `URL`/`FILENAME` (`0` missing values) | Binary (`0` = Phishing, `1` = Legitimate) | **No** (tabular pre-extracted HTML metrics only, no raw HTML files) | **CC BY 4.0** | Donated **Mar 3, 2024** (no per-row crawl timestamp) |
| **Web Page Phishing Detection** *(Hannousse & Yahiouche)* | Mendeley Data (`DOI: 10.17632/c2gw7fy2j4.3`) | **11,430** (`5,715` phishing, `5,715` legitimate) | `87` extracted features (`56` URL, `24` DOM/content, `7` external) | Binary (`phishing` / `legitimate`, perfectly balanced) | **No** (`dataset_B` tabular features; raw DOM trees only partial/extracted) | **CC BY 4.0** | Constructed **May 2020** (v3 published Jun 25, 2021) |
| **UCI Phishing Websites (Legacy)** *(Mohammad et al.)* | UCI ML Repo (`ID: 327`) — currently in `dataset/phishing.csv` | **11,055** (`4,898` phishing, `6,157` legitimate) | `30` discretized ternary features (`-1/0/1`) | Binary (`-1` = Phishing, `1` = Legitimate) | **No** (no HTML, no raw URLs, no timestamps) | **CC BY 4.0** | Donated **Mar 25, 2015** |
| **PhishTank** | `phishtank.net` | Dynamic live/verified feed (CSV/JSON) | URL, `phish_id`, `submission_time`, `verified`, `target` | Verified phishing URLs (`online`/`verified` flags) | **No** (URL feed only) | Free research/community use under PhishTank ToS | **Yes** (`submission_time`, `verification_time`) |
| **OpenPhish** | `openphish.com` | Dynamic active feed (15m–12h updates) | Active phishing URLs (metadata in commercial tier) | Active phishing feed | **No** (URL feed only) | Community feed: **non-commercial / academic / internal security only** | **Yes** (feed observation window) |
| **Tranco** | `tranco-list.eu` | Configurable Top-1M domains (CSV `rank,domain`) | Reproducible ranked root domains (Alexa replacement) | Presumed high-popularity benign domains (needs verification) | **No** (domain strings only; **no inner paths or HTML**) | Open-access research list | **Yes** (daily/ID-versioned snapshots) |

---

## 3. Suitability Assessment & Selection Strategy

### Primary Recommended Sources (Actual Archived HTML + URLs)
1. **CompPhish (`DOI: 10.17632/fmbs4kp9wz`, `15,358` samples, 2024–2025):**
   - **Why Primary:** Most recent open-access dataset pairing modern phishing and legitimate URLs directly with **archived raw HTML files** under a permissive CC BY license. Captures current web frameworks and modern phishing kits without requiring live visits to dangerous domains.
2. **Ariyadasa et al. Phishing Websites Dataset (`DOI: 10.17632/n96ncsr5g4.1`, `~80,000+` indexed samples, 2020–2021):**
   - **Why Primary:** Large-scale collection with explicit `created_date` timestamps, `url` strings, provenance (PhishTank/OpenPhish vs. Google Search), and individual `.html` source files—enabling **domain-grouped** AND **temporal** evaluation (`2020–2021` vs. `2024–2025 CompPhish` generalization tests!).

### Secondary / Supplementary Sources
- **PhiUSIIL (`UCI ID 967`, `235,795` samples):** Lacks raw `.html` files, so it cannot run through our offline BeautifulSoup extractor (`html_extractor.py`), but serves as an invaluable large-scale **external tabular benchmark** or URL-only stress set.
- **Phishpedia (`~30K`):** Suitable strictly for non-commercial academic evaluation of brand-impersonation HTML pages.
- **PhishTank + OpenPhish + Tranco:** **Do NOT pair raw Tranco root domains (`https://example.com`) naively against live PhishTank deep URLs (`http://evil.tk/wp/login.php`).** Doing so creates severe **length/path shortcut bias** and forces unsafe live fetching of malicious endpoints. Live threat feeds should only supplement static archives inside an isolated sandbox VM crawler collecting realistic internal benign pages alongside crawled phishing HTML.

---

## 4. Safety & Ethics Verification

- During Phase 2A and Phase 2B, **raw archived HTML files must NEVER be opened in a desktop browser or executed with JavaScript/Flash/plugins**.
- All extraction runs statically via `BeautifulSoup(..., "html.parser")` reading UTF-8/latin-1 byte streams off disk with strict per-file size caps (`<= 5 MB`) and zero network calls.
- Live URLs from PhishTank/OpenPhish must never be fetched from development laptops during dataset assembly.
