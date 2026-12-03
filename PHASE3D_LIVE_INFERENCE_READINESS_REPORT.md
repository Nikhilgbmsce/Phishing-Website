# PhishGuard AI — Phase 3D Live Inference Readiness & Fallback Model Report

## 1. Executive Summary

Phase 3D prepares the Phase 3B combined `LightGBM` phishing detector for real-world live inference by building a dedicated URL-only fallback classifier and evaluating a three-way routing architecture without touching any production code or retraining the frozen combined model.

Key outcomes:
- **Dedicated URL-Only Fallback Selected (`LightGBM` on `url_domain_23`, `threshold = 0.65`)**:
  - Adding the 3 zero-network hostname lexical features (`tld_length`, `domain_digit_ratio`, `domain_shannon_entropy`) over `url_20` improved validation `PR-AUC` across all three tested classifiers (`LightGBM` `0.8210 -> 0.8384`, `XGBoost` `0.8190 -> 0.8366`, `Random Forest` `0.8070 -> 0.8218`).
  - On the untouched domain-grouped **held-out test set (`n = 9,445`)**, the frozen fallback (`url_domain_23`, `threshold = 0.65`) achieved **Accuracy `0.8831`**, **Precision (`0`) `0.7509`**, **Phishing Recall (`0`) `0.7371`**, **F1 (`0`) `0.7440`**, **ROC-AUC `0.9309`**, **PR-AUC (`0`) `0.8341`**, and **FPR `0.0732`** (`TP=1,604`, `FN=572`, `FP=532`, `TN=6,737`).
- **Missing-HTML Failure Mitigated (`16.59% -> 72.23%` Recall)**: Under `100%` HTML scrape failure (`html_available=0`), routing to the URL-only fallback prevents the catastrophic Phase 3C median-imputation recall collapse (`16.59%` -> **`72.23%`** on validation at `6.28%` FPR).
- **Empty-DOM False-Positive Spike Mitigated (`78.17% -> 6.28%` FPR)**: Under empty/minimal HTML shells (`0` links/forms/scripts, `<50` visible text chars), routing away from the 55-feature model eliminates the `78.17%` false-positive burst (`5,685 / 7,273` FPs -> `457` FPs under fallback, or `0` FPs under explicit `insufficient_page_content` abstention).

---

## 2. Feature Compatibility Analysis

| Pipeline / Model | Feature Count | Input Source | Encoding / Semantics | Dataset & Split Origin | Interchangeable? |
| :--- | :---: | :--- | :--- | :--- | :---: |
| **Production `url11`** (`ml_training/feature_extractor.py`) | `11` | URL string only | Discrete UCI integers (`-1=Phish`, `0=Suspicious`, `1=Legit`) | `dataset/phishing.csv` (`11,055` rows, random 80/20 split, NOT domain-grouped) | **No** (different encoding, schema & dataset) |
| **Combined `url_20`** (`URL_ONLY_FEATURES`) | `20` | Normalized URL string | Continuous counts/ratios/entropy + binary `0/1` flags | `combined_features_v2.parquet` (`62,976` rows, domain-grouped) | Subset of `url_domain_23` & `all_55` |
| **Combined `url_domain_23`** (`URL_DOMAIN_FEATURE_NAMES`) | `23` | Normalized URL + `parsed.hostname` (zero network) | `url_20` + `tld_length`, `domain_digit_ratio`, `domain_shannon_entropy` | `combined_features_v2.parquet` (`62,976` rows, domain-grouped) | **Yes — Phase 3D Fallback Schema** |
| **Frozen Phase 3B `all_55`** (`COMBINED_CORE_FEATURES`) | `55` | Live URL + Static `BeautifulSoup` HTML | `url_domain_23` + `23` HTML DOM structure + `9` page content features | `combined_features_v2.parquet` (`62,976` rows, domain-grouped) | **No** (requires live HTML parsing) |

Because `combined_ml/preprocessing/url_utils.py::extract_url_and_domain_features()` deterministically extracts all `23` URL + hostname lexical metrics locally from any submitted HTTP/HTTPS URL string with **zero HTML retrieval, zero WHOIS/DNS lookups, and zero `source_dataset` input**, both `url_20` and `url_domain_23` are 100% live-compatible without network calls.

---

## 3. URL-Only Fallback Model Selection (`val_split.parquet`, `n = 9,455`)

All candidates were fitted strictly on `train_split.parquet` (`44,076` rows) with training-only `SimpleImputer(strategy="median")` (`0 = Phishing` positive) and compared on `val_split.parquet` (`9,455` rows, `0` overlapping domains):

| Feature Set | Model | Default `@0.50` PR-AUC | `@0.50` ROC-AUC | `@0.50` Recall | `@0.50` FPR | `@0.50` F1 | Opt Thresh | Opt F1 | Opt Recall | Opt FPR |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`url_domain_23` (23f)** | **LightGBM** | **0.8384** | 0.9266 | 0.8066 | 0.1112 | **0.7409** | **`0.65`** | 0.7478 | 0.7223 | **0.0628** |
| `url_domain_23` (23f) | XGBoost | 0.8366 | **0.9270** | **0.8162** | 0.1167 | 0.7402 | `0.65` | **0.7521** | 0.7342 | 0.0654 |
| `url_domain_23` (23f) | Random Forest | 0.8218 | 0.9237 | 0.7644 | **0.0962** | 0.7332 | `0.55` | 0.7357 | 0.7241 | 0.0733 |
| `url_20` (20f) | LightGBM | 0.8210 | 0.9218 | 0.8176 | 0.1376 | 0.7183 | `0.60` | 0.7306 | 0.7521 | 0.0920 |
| `url_20` (20f) | XGBoost | 0.8190 | 0.9214 | 0.8089 | 0.1257 | 0.7262 | `0.55` | 0.7307 | 0.7791 | 0.1060 |
| `url_20` (20f) | Random Forest | 0.8070 | 0.9167 | 0.7411 | 0.0906 | 0.7254 | `0.50` | 0.7254 | 0.7411 | 0.0906 |

**Selected Fallback**: **`LightGBM` (`url_domain_23`, `threshold = 0.65`)**, selected by highest Validation `PR-AUC` (`0.8384`) and lowest optimal-threshold `FPR` (`0.0628`). Best parameters: `n_estimators=400`, `num_leaves=45`, `max_depth=-1`, `learning_rate=0.08`, `min_child_samples=35`, `subsample=0.9` (`subsample_freq=1`), `colsample_bytree=0.7`, `reg_lambda=1.0`, `reg_alpha=0.0`, `class_weight="balanced"`.

---

## 4. Final Held-Out Test Comparison (`test_split.parquet`, `n = 9,445`)

Evaluated **once** after freezing hyperparameters, `url_domain_23`, and `threshold = 0.65`:

| Model / Benchmark | Dataset & Split | Features | Thresh | Acc | Prec (`0`) | Recall (`0`) | F1 (`0`) | ROC-AUC | PR-AUC (`0`) | FPR | FNR |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Phase 3D Fallback `LightGBM`** | Combined `test_split` (`9,445`, domain-disjoint) | `url_domain_23` (23) | **`0.65`** | **0.8831** | **0.7509** | 0.7371 | **0.7440** | **0.9309** | **0.8341** | **0.0732** | 0.2629 |
| Phase 3D Fallback `LightGBM` | Combined `test_split` (`9,445`, domain-disjoint) | `url_domain_23` (23) | `0.50` | 0.8639 | 0.6656 | **0.8231** | 0.7360 | **0.9309** | **0.8341** | 0.1238 | **0.1769** |
| Phase 3A `LightGBM` Baseline (Val ref) | Combined `val_split` (`9,455`, domain-disjoint) | `A_url_only` (20) | `0.50` | 0.8546 | 0.6462 | 0.8171 | 0.7217 | 0.9213 | 0.8204 | 0.1342 | 0.1829 |
| Phase 3A `Random Forest` Baseline (Val ref) | Combined `val_split` (`9,455`, domain-disjoint) | `A_url_only` (20) | `0.50` | 0.8638 | 0.6832 | 0.7640 | 0.7213 | 0.9170 | 0.8078 | 0.1063 | 0.2360 |
| **Phase 3B Combined `LightGBM`** | Combined `test_split` (`9,445`, domain-disjoint) | `all_55` (55) | `0.50` | **0.9546** | **0.8836** | **0.9246** | **0.9037** | **0.9866** | **0.9656** | **0.0365** | **0.0754** |
| *Legacy Production `url11` (`RF`)* *(Non-comparable benchmark)* | *UCI `phishing.csv` (`2,211` test, random 80/20 — NOT domain-grouped)* | *11 UCI flags* | *0.50* | *0.9086* | *0.9219* | *0.8673* | *0.8938* | *0.9624* | *—* | *—* | *—* |

*Important Methodological Note*: Legacy production `url11` numbers (`0.9086` Acc, `0.9624` AUC) are measured on the small `11,055`-row 2015 UCI dataset with a **random 80/20 split** (domains can repeat across train/test) and legacy ternary rules. On our modern `62,976`-row `40,641`-domain combined benchmark with strict unseen-domain evaluation, URL-only features reach `0.9309` ROC-AUC / `0.8341` PR-AUC, while full URL+HTML inspection (`Phase 3B`) adds `+0.1315` PR-AUC and halves false positives (`7.32% -> 3.65%`).

Held-out Test Confusion Matrix of Frozen Fallback (`threshold = 0.65`): `TP = 1,604`, `FN = 572`, `FP = 532`, `TN = 6,737`.

---

## 5. Missing-HTML & Empty-DOM Routing Evaluation

### 5.1 Three-Regime Architecture (`combined_ml/inference/live_router.py`)
- **Case A (`URL + meaningful HTML`)**: `html_available == 1` AND `(total_links >= 1 OR total_forms >= 1 OR total_scripts >= 1 OR visible_text_length >= 50)` -> Frozen Phase 3B **Combined `LightGBM` (`55f`, `th=0.50`)**.
- **Case B (`HTML extraction failed / unavailable`)**: `html_available == 0` -> Frozen Phase 3D **URL-only Fallback (`23f`, `th=0.65`)**. Never run 55-feature median imputation.
- **Case C (`HTML fetched, empty or incomplete DOM`)**: `html_available == 1` AND minimal shell (`links=0, forms=0, scripts=0, text < 50 chars`) -> Evaluated across three explicit policies:
  1. `fallback_to_url`: Route cleanly to URL-only fallback without flagging uncertainty.
  2. `mark_uncertain` *(Recommended default)*: Score via URL-only fallback AND mark `uncertain = True`, `status = "uncertain_incomplete_dom"` so UI/analysts know page body lacked renderable HTML (JavaScript SPA / bot gate / blank page).
  3. `insufficient_page_content`: Return `predicted_class = -1`, `status = "insufficient_page_content"` (zero prediction when HTML body is unusable).

### 5.2 Quantitative Routing Comparison (`val_split` `n = 9,455` & `test_split` `n = 9,445`)

| Scenario / Policy | Coverage | Uncertain Rate | Accuracy | Prec (`0`) | Recall (`0`) | FPR | PR-AUC | Comparison vs No Routing (Phase 3C) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| Clean `val_split` -> `fallback_to_url` (`9,336` A / `117` C / `2` B) | 100.0% | 1.83% | 0.9527 | **0.9022** | 0.8918 | **0.0290** | 0.9625 | Cuts baseline FPR (`0.0305 -> 0.0290`) on 117 real empty DOMs |
| Clean `val_split` -> `mark_uncertain` *(Recommended)* | 100.0% | 2.85% | 0.9527 | **0.9022** | 0.8918 | **0.0290** | 0.9625 | Preserves 100% predictions while surfacing 117 incomplete-DOM warnings |
| Clean `val_split` -> `insufficient_page_content` | 98.76% | 2.85% | **0.9560** | 0.9004 | **0.9034** | **0.0288** | **0.9643** | Abstained on `117` incomplete DOM rows |
| `missing_html_100pct` -> Routed to URL Fallback | 100.0% | 7.21% | **0.8876** | 0.7752 | **0.7223** | 0.0628 | **0.8384** | Phase 3C without router collapsed to **`16.59%`** Recall / `0.7486` PR-AUC |
| `missing_html_25pct` -> Mixed A/B/C Routing | 100.0% | 3.37% | **0.9362** | 0.8712 | **0.8492** | 0.0377 | **0.9371** | +13.7 pp Recall & +0.041 PR-AUC vs Phase 3C median-imputed `71.22%` / `0.8959` |
| `empty_dom_100pct` -> `fallback_to_url` | 100.0% | 7.21% | **0.8876** | 0.7752 | 0.7223 | **0.0628** | **0.8384** | Cuts empty-DOM FPR **`12.4×`** vs Phase 3C **`78.17%`** FPR |
| `empty_dom_100pct` -> `mark_uncertain` | 100.0% | 100.0% | **0.8876** | 0.7752 | 0.7223 | **0.0628** | **0.8384** | Avoids false phishing accusations + alerts user of blank DOM |
| `empty_dom_100pct` -> `insufficient_page_content` | 0.0% | 100.0% | — | — | — | — | — | Safe explicit abstention when zero DOM structure is returned |
| Untouched `test_split` -> Routed `mark_uncertain` (`9,344` A / `93` C / `8` B) | 100.0% | 2.96% | **0.9535** | **0.8872** | **0.9145** | **0.0348** | **0.9653** | Cuts test FPs (`265 -> 253`), boosts Precision (`0.8836 -> 0.8872`) |

### 5.3 Policy Tradeoffs for Case C (`empty / incomplete DOM`)
- **`fallback_to_url`**: Maximizes availability (`100%` scored), keeps FPR low (`6.28%`), but hides from the user that HTML inspection contributed nothing.
- **`mark_uncertain` (Recommended)**: Best balance for PhishGuard AI — returns URL-only risk score (`6.28%` FPR vs `78.17%` naive) while explicitly warning that the DOM was empty/unrendered (`uncertain_incomplete_dom`), preventing empty pages from being labeled phishing merely for lacking static links.
- **`insufficient_page_content`**: Safest for zero-false-positive gating, but declines to classify SPAs or minimal URLs without an interactive browser renderer.

---

## 6. Confidence Calibration, Thresholds & Abstention Analysis (`val_split`)

- **Separate Thresholds Justified**:
  - **Combined `all_55` `LightGBM`**: Raw probabilities are already sharp and well calibrated (**`Brier = 0.0350`**, **`10-bin ECE = 0.0166`**; 5-fold domain-grouped OOF Platt calibration changes Brier marginally to `0.0339`). Threshold **`0.50`** sits cleanly at the optimal recall/precision balance (`Rec 0.9051`, `FPR 0.0305`).
  - **URL-only `url_domain_23` `LightGBM` Fallback**: Because `class_weight="balanced"` rescales positive odds upward under a `3.34:1` class imbalance without compensating HTML certainty, raw probabilities over-predict phishing confidence (**`Brier = 0.0953`**, **`ECE = 0.0823`** — e.g., `[0.6, 0.7]` bin has `0.648` mean predicted probability vs `0.388` empirical phishing rate). Validation threshold **`0.65`** naturally compensates for this upward log-odds shift (`F1 = 0.7478`, `Acc = 0.8876`, `FPR = 0.0628`), and out-of-fold Platt scaling lowers Brier from **`0.0953 -> 0.0818`** (`Isotonic = 0.0821`).
- **Uncertainty Band (`threshold ± 0.10`) Value**:
  - Combined `LightGBM` `[0.40, 0.60]`: flags only **`1.69%`** (`160 / 9,455`) of validation scans as uncertain (where error rate is `48.13%`), lifting accuracy on the remaining `98.31%` confident scans to **`96.21%`**.
  - Fallback `LightGBM` `[0.55, 0.75]`: flags **`7.21%`** (`682 / 9,455`, error rate `44.87%`), lifting accuracy on the remaining `92.79%` confident fallback scans from `88.76% ->` **`91.37%`**.

---

## 7. Cross-Source Generalization of Fallback (`url_domain_23`, `threshold = 0.65` vs `0.50`)

Evaluated strictly without `source_dataset` across domain-disjoint source crawls:

| Split / Direction | Eval Samples | Thresh | Accuracy | Prec (`0`) | Recall (`0`) | F1 (`0`) | ROC-AUC | PR-AUC (`0`) | FPR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Within `ariyadasa_2021` Test | `7,893` | `0.65` | 0.8856 | 0.7655 | 0.7062 | 0.7346 | 0.9233 | 0.8193 | 0.0626 |
| Within `compphish_v4` Test | `1,557` | `0.65` | **0.9049** | **0.8403** | **0.7868** | **0.8127** | **0.9494** | **0.9050** | **0.0531** |
| Cross `ariyadasa -> compphish` | `7,721` | `0.65` | 0.7783 | 0.6210 | 0.6667 | 0.6430 | 0.8202 | 0.7240 | 0.1740 |
| Cross `ariyadasa -> compphish` | `7,721` | `0.50` | 0.7296 | 0.5345 | **0.7527** | 0.6251 | 0.8202 | 0.7240 | 0.2803 |
| Cross `compphish -> ariyadasa` | `44,424` | `0.65` | **0.5579** | 0.3351 | 0.7845 | **0.4696** | 0.7189 | 0.5204 | **0.5175** |
| Cross `compphish -> ariyadasa` | `44,424` | `0.50` | 0.5153 | 0.3194 | **0.8336** | 0.4618 | 0.7189 | 0.5204 | 0.5905 |

**Key Insight**: URL-only cross-source transfer (`compphish -> ariyadasa`: `PR-AUC 0.5204`, `FPR 51.75%`) drops far more severely than combined URL+HTML cross-source transfer (`PR-AUC 0.7519`, `FPR 30.35%`). When `CompPhish`'s root-landing-page legitimate URLs are used to train a URL-only classifier, deep legitimate paths in `Ariyadasa` are overwhelmingly misclassified as phishing (`17,254` FPs out of `33,341`). Training on diverse `Ariyadasa` URLs transfers substantially better to `CompPhish` (`PR-AUC 0.7240`, `Acc 0.7783`).

---

## 8. Limitations & Phase 3D Artifacts

### Limitations
1. **URL-Only Ceiling Without HTML (`73.71%` Recall, `7.32%` FPR)**: URL structure alone cannot detect legitimate-looking phishing URLs hosted on compromised or benign-looking domains without HTML content inspection.
2. **Probabilistic Calibration Gap on URL Fallback**: Raw `LightGBM` (`class_weight="balanced"`) probabilities require either threshold `0.65` or post-hoc Platt scaling (`Brier 0.0953 -> 0.0818`) before surfacing calibrated confidence percentages in UI.
3. **JS-Rendered SPAs & Bot-Protected Sites**: Case C routing prevents false phishing accusations on static `BeautifulSoup` empty DOMs, but without headless rendering it drops back to URL-only detection accuracy (`~72%` recall).

### Saved Artifacts
- **Code**: `combined_ml/training/phase3d_fallback.py`, `combined_ml/inference/live_router.py`, `combined_ml/scripts/run_phase3d_experiments.py`, `tests/test_phase3d_readiness.py`
- **Models (`combined_ml/models/phase3d/`, gitignored)**: `fallback_lgb.joblib`, `fallback_xgb.joblib`, `fallback_rf.joblib`, `selected_fallback_model.joblib`
- **Results (`combined_ml/results/phase3d/`)**: `feature_compatibility.json`, `fallback_validation_results.json`, `fallback_threshold_config.json`, `confidence_calibration.json`, `routing_evaluation.json`, `cross_source_fallback.json`, `final_test_results.json`, `phase3d_artifact_manifest.json`
- **Report**: `PHASE3D_LIVE_INFERENCE_READINESS_REPORT.md` & `combined_ml/reports/phase3d/PHASE3D_LIVE_INFERENCE_READINESS_REPORT.md`
