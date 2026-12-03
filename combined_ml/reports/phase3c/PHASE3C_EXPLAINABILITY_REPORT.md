# PhishGuard AI — Phase 3C Model Explainability and Robustness Report

## 1. Frozen Model & SHAP Sign Verification

- **Evaluated Candidate**: Phase 3B Frozen **Tuned LightGBM** (`combined_ml/models/phase3b/selected_phase3b_candidate.joblib`)
- **Feature Ordering**: Exact `55` core features from `combined_ml/results/phase3b/selected_features.json`
- **Classification Threshold**: `0.50` (`combined_ml/results/phase3b/threshold_config.json`)
- **Label & Probability Convention**: `0 = Phishing` (`clf.classes_ = [0, 1]`, probability index `0`), `1 = Legitimate`.
- **TreeExplainer Class-0 Additivity Proof**:
  - In LightGBM binary classification (`classes_ = [0, 1]`), `shap.TreeExplainer(clf)` outputs margins in `log-odds(class 1 = Legitimate)` space (`expected_value_class1 = +3.660188`).
  - Phase 3C negates both `expected_value` (`expected_value_phish = -3.660188`, baseline prior probability `sigmoid(-3.660188) = 0.0251`) and SHAP matrices (`shap_values_phish = -shap_values`) so **positive SHAP values strictly increase `P(Phishing)` (`y = 0`)**.
  - Verified across all `9,455` validation rows and all local/error sets: `max |sigmoid(expected_value_phish + sum(shap_values_phish)) - predict_proba(X)[:, 0]| = 0.00e+00`.
- **Preservation Check**: SHA-256 checksums of `selected_phase3b_candidate.joblib`, `selected_features.json`, and `threshold_config.json` were verified identical before and after Phase 3C execution (`combined_ml/results/phase3c/phase3c_artifact_manifest.json`).

---

## 2. Global SHAP Explainability (`val_split.parquet`, `n = 9,455`)

### 2.1 Category-Level Contributions (`total mean(|SHAP|) = 10.9826`)

| Feature Category | Features | Sum of `mean(|SHAP|)` | Share of Total Importance |
| :--- | :---: | :---: | :---: |
| **HTML structure features** | 23 | **4.7424** | **43.18%** |
| **URL features** | 20 | 3.1983 | **29.12%** |
| **Website content features** | 9 | 2.3414 | **21.32%** |
| **Domain features** | 3 | 0.7004 | **6.38%** |

Over **`70.88%`** of global SHAP attribution comes from HTML DOM structure, page content, and domain lexical cues combined, explaining the `+0.148` PR-AUC advantage over URL-only models observed in Phase 3B.

### 2.2 Top 20 Most Influential Features (Validation Global SHAP)

| Rank | Feature | Category | `mean(|SHAP|)` | Share | Feature–SHAP Corr (`r`) | Behavioral Interpretation (Class `0 = Phishing`) |
| :---: | :--- | :--- | :---: | :---: | :---: | :--- |
| 1 | `total_links` | HTML | **0.7979** | 7.27% | `-0.3422` | Sparse-link pages push toward Phishing; rich navigation (`>= 50` links) lowers Phishing log-odds. |
| 2 | `visible_text_length` | Content | **0.7174** | 6.53% | `-0.3439` | Thin body text increases Phishing risk; substantial real content strongly decreases it. |
| 3 | `special_char_count_url` | URL | **0.6081** | 5.54% | `-0.8033` | Higher counts correlate with legitimate query/tracking parameters in training (`Ariyadasa` legitimate URLs). |
| 4 | `domain_token_in_title` | Content | **0.5525** | 5.03% | `-0.9662` | Brand/domain name appearing in `<title>` strongly reduces Phishing probability; `0` raises it. |
| 5 | `external_link_ratio` | HTML | **0.5299** | 4.83% | `+0.8753` | High ratio of outbound `<a>` links strongly increases Phishing probability. |
| 6 | `dot_count_url` | URL | **0.4556** | 4.15% | `-0.5471` | Multi-level paths/subdomains interact nonlinearly with URL query patterns. |
| 7 | `empty_link_ratio` | HTML | **0.4286** | 3.90% | `+0.9337` | Dead/placeholder `#` links (`empty_link_ratio -> 1.0`) strongly increase Phishing log-odds. |
| 8 | `password_fields` | HTML | **0.3808** | 3.47% | `+0.7554` | Credential `<input type="password">` forms push sharply toward Phishing. |
| 9 | `inline_scripts` | HTML | **0.3547** | 3.23% | `-0.5440` | Richer legitimate frontends typically embed more inline scripts than stripped phish clones. |
| 10 | `is_https` | URL | **0.3234** | 2.95% | `-0.9329` | Absence of HTTPS (`0`) increases Phishing probability; HTTPS (`1`) decreases it. |
| 11 | `hidden_elements` | HTML | 0.2974 | 2.71% | `+0.2714` | Hidden DOM elements correlate with cloaking/obfuscation on phishing kits. |
| 12 | `hyphen_count_host` | URL | 0.2956 | 2.69% | `+0.8673` | Hyphenated spoofed hostnames strongly push toward Phishing. |
| 13 | `external_iframes` | HTML | 0.2918 | 2.66% | `-0.4054` | Embedded third-party analytics/widgets appear more frequently on full legitimate pages. |
| 14 | `hostname_length` | URL | 0.2757 | 2.51% | `+0.3311` | Longer hostnames push slightly toward Phishing. |
| 15 | `tld_length` | Domain | 0.2735 | 2.49% | `-0.1313` | Non-standard or very short/long TLDs shift prior odds modestly. |
| 16 | `domain_shannon_entropy` | Domain | 0.2715 | 2.47% | `+0.8267` | Higher randomized hostname entropy pushes toward Phishing. |
| 17 | `unrelated_domain_scripts` | HTML | 0.2623 | 2.39% | `-0.2024` | Legitimate sites load CDNs/analytics from external domains; stripped clones often lack them. |
| 18 | `slash_count_path` | URL | 0.2545 | 2.32% | `+0.9027` | Deeper nested URL paths push toward Phishing (partly reflecting dataset URL-path priors). |
| 19 | `external_links` | HTML | 0.2517 | 2.29% | `-0.1055` | Balances raw external link count against `total_links`. |
| 20 | `button_count` | Content | 0.2297 | 2.09% | `+0.2161` | Interactive form buttons contribute moderately in phishing login flows. |

**Generated Visualizations** (`combined_ml/reports/phase3c/plots/`):
- `shap_summary_beeswarm.png` (top 20 feature distributions & Phishing log-odds direction)
- `shap_global_bar.png` (top 20 features colored by feature category)
- `shap_group_contributions.png` (category percentage breakdown)

---

## 3. Local Explainability (`test_split.parquet`, Post-Hoc Only)

Eight representative held-out test records (`2` TP, `2` FN, `2` TN, `2` FP — rendered in `local_shap_quadrants.png` and logged in `combined_ml/results/phase3c/local_explanations.json`):

| Outcome | Source (`sample_id` / Domain) | Actual -> Pred | `P(Phish)` | Top Positive Phishing Drivers (`+SHAP`) | Top Legitimate Drivers (`-SHAP`) |
| :--- | :--- | :---: | :---: | :--- | :--- |
| **TP #1** | `ariyadasa_2021` (`roopfashion.com`) | Phish -> Phish | **0.99998** | `empty_link_ratio=1.0` (`+3.354`), `has_at_symbol=1.0` (`+1.729`), `visible_text_length=115` (`+1.303`), `password_fields=1.0` (`+1.284`), `slash_count_path=4` (`+0.848`) | *(None in top 10 — all 10 push toward Phishing)* |
| **TP #2** | `compphish_v4` (`activehosted.com`) | Phish -> Phish | **0.99295** | `external_link_ratio=1.0` (`+3.282`), `password_fields=1.0` (`+0.987`), `total_links=8` (`+0.803`), `domain_shannon_entropy=3.979` (`+0.663`), `domain_digit_ratio=0.077` (`+0.646`) | *(None in top 10 — all 10 push toward Phishing)* |
| **FN #1** | `ariyadasa_2021` (`fischerpanda.co.uk`) | Phish -> **Legit** | **0.00017** | `inline_scripts=1` (`+0.949`), `image_count=22` (`+0.331`), `tld_length=2` (`+0.287`) | `special_char_count_url=8` (`-1.788`), `visible_text_length=6039` (`-0.630`), `external_link_ratio=0.057` (`-0.622`), `total_links=53` (`-0.500`), `title_length=65` (`-0.352`) |
| **FN #2** | `ariyadasa_2021` (`joocasino19.com`) | Phish -> **Legit** | **0.12968** | `empty_link_ratio=1.0` (`+2.040`), `domain_digit_ratio=0.105` (`+0.830`), `visible_text_length=0` (`+0.790`), `total_links=1` (`+0.668`), `digit_ratio_url=0.071` (`+0.503`) | `image_count=0` (`-0.789`), `external_resources=16` (`-0.694`), `total_forms=0` (`-0.417`) — *combined with `-3.660` prior kept score below `0.50`* |
| **TN #1** | `ariyadasa_2021` (`digitalocean.com`) | Legit -> Legit | **0.000003** | *(None in top 10)* | `special_char_count_url=10` (`-1.875`), `visible_text_length=26744` (`-1.097`), `domain_token_in_title=1` (`-0.799`), `total_links=134` (`-0.730`), `external_link_ratio=0.142` (`-0.432`) |
| **TN #2** | `compphish_v4` (`themilfmovies.com`) | Legit -> Legit | **0.00143** | `image_count=122` (`+0.783`), `special_char_count_url=0` (`+0.483`), `external_links=5` (`+0.294`), `domain_shannon_entropy=3.559` (`+0.276`) | `total_links=244` (`-0.966`), `domain_token_in_title=1` (`-0.781`), `visible_text_length=3006` (`-0.491`), `dot_count_url=2` (`-0.359`), `empty_link_ratio=0` (`-0.311`) |
| **FP #1** | `compphish_v4` (`ipfs.io`) | Legit -> **Phish** | **0.99962** | `empty_link_ratio=1.0` (`+2.423`), `visible_text_length=391` (`+1.236`), `password_fields=1` (`+1.150`), `dot_count_url=1` (`+0.948`), `total_links=3` (`+0.831`) | *(None in top 10 — minimal portal/login structure triggered high confidence FP)* |
| **FP #2** | `compphish_v4` (`lineblog.me`) | Legit -> **Phish** | **0.74019** | `total_links=0` (`+1.318`), `dot_count_url=1` (`+1.311`), `special_char_count_url=0` (`+0.652`), `visible_text_length=105` (`+0.649`), `tld_length=2` (`+0.539`) | `url_length=20` (`-0.428`) |

Full top-10 breakdown for all 8 samples is saved in `combined_ml/results/phase3c/local_explanations.json`.

---

## 4. Robustness Analysis (Controlled Validation Deep Copies, `n = 9,455`)

All tests mutated strict deep copies of `val_split.parquet`, keeping the original validation file untouched:

| Condition Type | Scenario | Accuracy | Phish Recall (`0`) | FPR | PR-AUC (`0`) | Flip Rate | Operational Finding |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| Baseline | `clean_baseline_val` | `0.9546` | `0.9051` | `0.0305` | `0.9647` | `0.0000` | Reference clean performance |
| **Realistic Missing Data** | `realistic_partial_url_missing_10pct` (`10% NaN` URL) | `0.9529` | `0.8973` | `0.0304` | `0.9632` | `0.0051` | `SimpleImputer` handles sparse URL missingness smoothly (`-0.0015` PR-AUC) |
| **Realistic Missing Data** | `realistic_missing_html_25pct` (`25%` HTML fetch fail) | `0.9163` | `0.7122` | `0.0224` | `0.8959` | `0.0508` | Recall degrades proportionally (`-19.3 pp`) on failed HTML scrapes |
| **Realistic Missing Data** | `realistic_missing_html_100pct` (`html_available=0`, HTML=`NaN`) | `0.8056` | **`0.1659`** | `0.0025` | **`0.7486`** | `0.1937` | **CRITICAL**: Median imputation fills HTML with benign majority medians, collapsing Recall (`-73.9 pp`) |
| **Realistic Missing Data** | `realistic_empty_html_dom_zeros` (`html_available=1`, 0-DOM) | `0.3967` | `0.9913` | **`0.7817`** | **`0.7164`** | `0.5983` | **CRITICAL**: Empty/JS-only SPA shells (`total_links=0`, `text=0`) suffer `78.2%` FPR |
| **Artificial Stress Test** | `stress_unusual_long_urls` (`+200 len`, `+150 path`, `+6 slashes`) | `0.8990` | `0.9574` | **`0.1185`** | `0.9446` | `0.0831` | Long query/path URLs trigger `3.9×` higher FPR (`3.05% -> 11.85%`) |
| **Artificial Stress Test** | `stress_special_chars_and_queries` (special chars/digits spike) | `0.9289` | `0.9051` | `0.0639` | `0.9413` | `0.0405` | Moderately resilient (`PR-AUC 0.9413`), FPR doubles (`3.05% -> 6.39%`) |
| **Artificial Stress Test** | `stress_extreme_valid_dom_p99` (`99th pct` DOM sizes) | `0.9155` | `0.7227` | `0.0267` | `0.9066` | `0.0707` | Stuffed benign DOM elements shield `18.2%` of phishing pages (`Recall 72.3%`) |

Plot: `combined_ml/reports/phase3c/plots/robustness_degradation_plot.png`.

---

## 5. Held-Out Test Error Analysis (`test_split.parquet`, `n = 9,445`, Post-Hoc Only)

Frozen Test Outcomes: `TP = 2,012`, `FN = 164`, `FP = 265`, `TN = 7,004` (`FPR = 3.65%`, `FNR = 7.54%`).

### 5.1 Error Concentration by Source Dataset

| Source | Test Samples | Actual Phish | Actual Legit | `FP` | `FN` | `FPR` | `FNR` | Precision (`0`) | Recall (`0`) | PR-AUC (`0`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ariyadasa_2021` | `7,884` | `1,782` | `6,102` | `204` | `127` | **0.0334** | **0.0713** | **0.8903** | **0.9287** | **0.9708** |
| `compphish_v4` | `1,561` | `394` | `1,167` | `61` | `37` | `0.0523` | `0.0939` | `0.8541` | `0.9061` | `0.9400` |

Errors are disproportionately denser in `compphish_v4` (`1.57×` higher `FPR` and `1.32×` higher `FNR` than `ariyadasa_2021`).

### 5.2 Structural Signatures of Mistakes
- **False Positives (`265` legitimate sites misflagged)**:
  - **Minimalist / thin DOM pages**: Median `total_links = 3.0` (`FP`) vs `92.0` (`TN`); `total_links <= 5` occurs on **`57.36%`** of FPs vs only **`10.18%`** of TNs!
  - **Thin body text & missing SEO/metadata**: Median `visible_text_length = 267.0` vs `5,146.5` (`TN`); `has_meta_description == 0` on **`75.09%`** of FPs vs **`31.41%`** of TNs; `domain_token_in_title` mean `0.0642` vs `0.3751` (`TN`); lower HTTPS (`66.04%` vs `90.71%`).
  - **Root-path bias**: `path_length <= 1` on `39.25%` of FPs vs `26.96%` of TNs; higher `external_link_ratio` (`0.2686` vs `0.1536`).
  - **Top FP SHAP pushers**: `total_links` (`+0.800`), `visible_text_length` (`+0.735`), `external_link_ratio` (`+0.588`), `domain_token_in_title` (`+0.342`), `inline_scripts` (`+0.276`).
- **False Negatives (`164` phishing sites missed)**:
  - **Legitimate-looking rich clones & HTTPS**: `is_https == 1` on **`75.00%`** of FNs vs **`55.42%`** of TPs; `total_links > 20` on **`50.00%`** of FNs vs **`16.70%`** of TPs (median `19.5` vs `3.0` links); median `visible_text_length = 1,482.5` vs `312.0` (`TP`).
  - **Brand impersonation in `<title>`**: `domain_token_in_title == 1` on **`17.07%`** of FNs vs **`3.13%`** of TPs (`5.5×` higher).
  - **Shorter URLs & fewer explicit password inputs**: Median `url_length = 37.5` (`FN`) vs `49.0` (`TP`); `password_fields` mean `0.1524` (`FN`) vs `0.4687` (`TP`).
  - **Top FN SHAP suppressors** (features pulling predictions toward Legitimate): `password_fields` (`-0.120`), `hidden_elements` (`-0.079`), `hostname_length` (`-0.063`), `image_count` (`-0.061`), `external_scripts` (`-0.029`).

---

## 6. Cross-Source Explainability (`ariyadasa_2021` vs `compphish_v4`, Validation Split)

Without passing `source_dataset` as an input feature:

| Metric / Group | `ariyadasa_2021` (`n = 7,849`) | `compphish_v4` (`n = 1,606`) | Key Distribution & Attribution Difference |
| :--- | :---: | :---: | :--- |
| Val Accuracy / PR-AUC (`@0.50`) | `0.9588` / `0.9697` | `0.9340` / `0.9399` | Strong within-domain performance on both; lower `compphish` recall (`0.8507` vs `0.9174`) |
| HTML / URL / Content / Domain Shares | `43.3% / 29.0% / 21.4% / 6.3%` | `42.5% / 29.6% / 21.0% / 6.8%` | Macro-category balance is stable across both crawls |
| Mean `url_length` / `path_length` | `60.02` / `28.91` | `35.67` / `4.99` | `CompPhish` URLs are `41%` shorter and predominantly root paths (`slash=1.20` vs `2.39`) |
| Mean `total_links` / `visible_text_length` | `104.43` / `6,557.8` | `169.95` / `8,593.0` | `CompPhish` captures fuller DOMs on legitimate root landing pages |

**Feature Reliance Shifts** (`cross_source_shap_comparison.png`):
- **`Ariyadasa`-heavier features**: `special_char_count_url` (`0.6418` vs `0.4434`, signed mean `-0.1138` vs `+0.3236` — opposite directional priors because CompPhish lacks legitimate deep query URLs!), `password_fields` (`0.4069` vs `0.2534`), `visible_text_length` (`0.7401` vs `0.6068`), `is_https` (`0.3331` vs `0.2765`).
- **`CompPhish`-heavier features**: `domain_token_in_title` (`0.6753` vs `0.5274`), `external_link_ratio` (`0.6131` vs `0.5129`), `dot_count_url` (`0.5538` vs `0.4355`), `hyphen_count_host` (`0.3788` vs `0.2785`), `external_links` (`0.3168` vs `0.2384`).

This explains why cross-source transfer degrades: features like `special_char_count_url` and `visible_text_length` encode different priors on deep-path pages (`Ariyadasa`) vs root landing pages (`CompPhish`).

---

## 7. Key Limitations Identified Before Any Production Integration

1. **Median Imputation Collapse When HTML Is Missing (`16.59%` Recall)**: Never invoke this 55-feature HTML model with training-median imputation when `html_available == 0`; production must route `html_available == 0` scans directly to the `url11` fallback (or a dedicated URL-only model) so failed fetches cannot masquerade as legitimate pages.
2. **SPA / Empty-DOM False Positives (`78.17%` FPR on 0-element DOMs)**: Static `BeautifulSoup` parsing sees `total_links=0` and `visible_text_length=0` on JavaScript-rendered SPAs, consent walls, or minimal HTTP bodies, causing strong false-positive spikes.
3. **Rich-DOM Adversarial / Clone Vulnerability (`FNs`)**: Compromised legitimate hosts or full-site template phish (`is_https=1`, `total_links > 20`, large text) drop phishing recall (`72.3%` in extreme `p99` DOM stress tests).
4. **URL Length / Dataset Prior Sensitivity**: `stress_unusual_long_urls` increases FPR from `3.05% -> 11.85%`, and `compphish_v4` shows higher error rates than `ariyadasa_2021` (`FPR 5.23%` vs `3.34%`).

---

## 8. Generated Phase 3C Artifacts & Verification

- **Modules & Runner**:
  - `combined_ml/explainability/__init__.py`
  - `combined_ml/explainability/phase3c_shap.py`
  - `combined_ml/explainability/phase3c_robustness.py`
  - `combined_ml/scripts/run_phase3c_analysis.py`
  - `tests/test_phase3c_explainability.py`
- **Results (`combined_ml/results/phase3c/`)**: `global_shap_summary.json`, `local_explanations.json`, `robustness_results.json`, `error_analysis.json`, `cross_source_explainability.json`, `phase3c_artifact_manifest.json`
- **Plots (`combined_ml/reports/phase3c/plots/`)**: `shap_summary_beeswarm.png`, `shap_global_bar.png`, `shap_group_contributions.png`, `local_shap_quadrants.png`, `robustness_degradation_plot.png`, `cross_source_shap_comparison.png`
- **Report**: `combined_ml/reports/phase3c/PHASE3C_EXPLAINABILITY_REPORT.md`
