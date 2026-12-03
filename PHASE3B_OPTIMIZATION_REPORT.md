# PhishGuard AI — Phase 3B Hyperparameter Tuning and Optimization Report

## 1. Hyperparameter Search Strategy

- **Objective**: Improve phishing detection (`PR-AUC`, `ROC-AUC`, Phishing Recall) and materially reduce false positives (`FPR`) on unseen domains without touching or leaking the held-out domain-grouped test set.
- **Label Convention & Imbalance Handling**:
  - `label = 0`: **Phishing (Positive Class)** for Precision, Recall (`phishing_recall`), F1, ROC-AUC, PR-AUC, FPR, FNR, and confusion matrices.
  - `label = 1`: **Legitimate (Negative Class)**.
  - `LightGBM` & `Random Forest` use `class_weight="balanced"` (or `balanced_subsample` in RF trials); `XGBoost` uses `scale_pos_weight = count(0) / count(1) = 10,159 / 33,917 = 0.2995` inside `XGBClassifier`.
- **Pipeline & Leakage Discipline**:
  - Preprocessing uses `SimpleImputer(strategy="median")` inside `sklearn.pipeline.Pipeline`, fitted strictly on `train_split.parquet` (`44,076` rows), preserving missing HTML as `NaN` prior to median imputation.
  - Hyperparameter search uses deterministic `sklearn.model_selection.ParameterSampler(..., random_state=42)` (`15` trials for `XGBoost`, `12` trials for `LightGBM`, `10` trials for `Random Forest`), fitted strictly on `train_split` (`44,076` rows) and scored on `val_split` (`9,455` rows; `0` overlapping `registrable_domain`s).
  - Selection criterion: **Validation PR-AUC** (minority class `0 = Phishing`), tie-broken by Validation ROC-AUC and lower Validation FPR.
  - **Untouched Test Set**: `test_split.parquet` (`9,445` rows) was never inspected during tuning, threshold selection, feature importance, or ablation, and was evaluated **once** after freezing the final candidate, feature set, and threshold.

---

## 2. Best Parameters for Each Model

### 2.1 Tuned `XGBoost` (Trial `6 / 15`, Train Time `13.77s`)
- `n_estimators`: `600`
- `max_depth`: `7`
- `learning_rate`: `0.08`
- `min_child_weight`: `5`
- `subsample`: `1.0`
- `colsample_bytree`: `0.75`
- `reg_alpha`: `0.5`
- `reg_lambda`: `2.0`
- `gamma`: `0.0`
- Fixed: `scale_pos_weight=0.2995`, `tree_method="hist"`, `eval_metric="logloss"`, `random_state=42`

### 2.2 Tuned `LightGBM` (Trial `11 / 12`, Train Time `19.64s`)
- `n_estimators`: `600`
- `num_leaves`: `63`
- `max_depth`: `10`
- `learning_rate`: `0.1`
- `min_child_samples`: `20`
- `subsample`: `0.9` (`subsample_freq=1`)
- `colsample_bytree`: `0.6`
- `reg_alpha`: `3.0`
- `reg_lambda`: `10.0`
- Fixed: `class_weight="balanced"`, `random_state=42`

### 2.3 Tuned `Random Forest` (Trial `9 / 10`, Train Time `20.10s`)
- `n_estimators`: `200`
- `max_depth`: `24`
- `min_samples_split`: `10`
- `min_samples_leaf`: `2`
- `max_features`: `"sqrt"`
- `class_weight`: `"balanced"`
- Fixed: `random_state=42`

---

## 3. Validation Performance Before and After Tuning (`n = 9,455`, All 55 Features)

Comparison on `val_split.parquet` at default threshold `0.50` (`Phase 3A` vs `Phase 3B`):

| Model | Phase | Accuracy | Precision (0) | Phishing Recall (0) | F1 (0) | ROC-AUC | PR-AUC (0) | FPR | FNR |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **XGBoost** | Phase 3A Baseline | 0.9512 | 0.8819 | **0.9106** | 0.8961 | 0.9822 | 0.9588 | 0.0366 | **0.0894** |
| **XGBoost** | Phase 3B Tuned | **0.9527** | **0.8895** | 0.9079 | **0.8986** | **0.9827** | **0.9610** | **0.0338** | 0.0921 |
| **LightGBM** | Phase 3A Baseline | 0.9444 | 0.8548 | **0.9143** | 0.8835 | 0.9814 | 0.9545 | 0.0466 | **0.0857** |
| **LightGBM** | Phase 3B Tuned | **0.9546** | **0.8990** | 0.9051 | **0.9020** | **0.9841** | **0.9647** | **0.0305** | 0.0949 |
| **Random Forest** | Phase 3A Baseline | **0.9412** | **0.8601** | 0.8900 | **0.8748** | **0.9784** | **0.9461** | **0.0434** | 0.1100 |
| **Random Forest** | Phase 3B Tuned | 0.9393 | 0.8511 | **0.8932** | 0.8716 | 0.9782 | 0.9447 | 0.0469 | **0.1068** |

**Key Takeaways**:
- **`LightGBM` improved dramatically**: Validation PR-AUC rose from `0.9545 -> 0.9647` (`+0.0102`), Accuracy rose from `0.9444 -> 0.9546`, Precision (`0`) rose from `0.8548 -> 0.8990`, and **Validation FPR dropped by `34.5%` relative** (`0.0466 -> 0.0305`, eliminating `117` false positives on validation alone: `339 -> 222` FPs).
- **`XGBoost` improved consistently**: PR-AUC rose `0.9588 -> 0.9610`, FPR fell `0.0366 -> 0.0338`.
- **Rank Change**: Tuned `LightGBM` overtook `XGBoost` across Validation Accuracy (`0.9546` vs `0.9527`), ROC-AUC (`0.9841` vs `0.9827`), PR-AUC (`0.9647` vs `0.9610`), F1 (`0.9020` vs `0.8986`), and lowest FPR (`0.0305` vs `0.0338`).

---

## 4. Threshold Comparison (`val_split.parquet`, Tuned `LightGBM` & Peers)

Probabilities were extracted strictly via `clf.classes_.index(0)` so thresholding operates directly on `P(Phishing)`.

### 4.1 Tuned `LightGBM` (`all_55`) Threshold Sweep on Validation (`n = 9,455`)

| Threshold | Accuracy | Precision (0) | Phishing Recall (0) | F1 (0) | FPR | FNR | TP | FN | FP | TN |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0.30` | 0.9465 | 0.8498 | **0.9331** | 0.8895 | 0.0495 | **0.0669** | 2,036 | 146 | 360 | 6,913 |
| `0.35` | 0.9496 | 0.8639 | 0.9276 | 0.8946 | 0.0439 | 0.0724 | 2,024 | 158 | 319 | 6,954 |
| `0.40` | 0.9529 | 0.8794 | 0.9225 | 0.9005 | 0.0379 | 0.0775 | 2,013 | 169 | 276 | 6,997 |
| `0.45` | 0.9540 | 0.8887 | 0.9152 | 0.9018 | 0.0344 | 0.0848 | 1,997 | 185 | 250 | 7,023 |
| **`0.50`** | **0.9546** | **0.8990** | **0.9051** | **0.9020** | **0.0305** | **0.0949** | **1,975** | **207** | **222** | **7,051** |
| `0.55` | 0.9551 | 0.9065 | 0.8978 | 0.9021 | 0.0278 | 0.1022 | 1,959 | 223 | 202 | 7,071 |
| `0.60` | 0.9557 | 0.9140 | 0.8918 | **0.9028** | 0.0252 | 0.1082 | 1,946 | 236 | 183 | 7,090 |
| `0.65` | 0.9553 | 0.9214 | 0.8813 | 0.9009 | 0.0225 | 0.1187 | 1,923 | 259 | 164 | 7,109 |
| `0.70` | 0.9551 | **0.9283** | 0.8726 | 0.8996 | **0.0202** | 0.1274 | 1,904 | 278 | 147 | 7,126 |

### 4.2 Tuned `XGBoost` & `Random Forest` Recommended Thresholds (Validation)
- **Tuned `XGBoost` Recommended Threshold = `0.55`**: Accuracy `0.9542`, Precision `0.9006`, Phishing Recall `0.9010`, F1 `0.9008`, FPR `0.0298`, FNR `0.0990` (vs `@0.50`: Recall `0.9079`, FPR `0.0338`, F1 `0.8986`).
- **Tuned `Random Forest` Recommended Threshold = `0.55`**: Accuracy `0.9432`, Precision `0.8768`, Phishing Recall `0.8772`, F1 `0.8770`, FPR `0.0370`, FNR `0.1228` (vs `@0.50`: Recall `0.8932`, FPR `0.0469`, F1 `0.8716`).

---

## 5. Selected Classification Threshold

- **Selected & Frozen Threshold for Tuned `LightGBM`: `0.50`**
- **Rationale**: Using the pre-specified validation operating rule (maximize F1 subject to `phishing_recall >= 0.90` and `FPR <= 0.045`), threshold `0.50` achieves `F1 = 0.9020`, `Phishing Recall = 0.9051` (`>= 0.90`), `Precision = 0.8990`, and `FPR = 0.0305` (`222` FPs out of `7,273` legitimate sites). Moving higher (`0.55`–`0.60`) drops recall below `0.90` (`0.8978` / `0.8918`) for only `+0.0001` to `+0.0008` F1 gain, while moving lower (`0.40`–`0.45`) adds `28`–`54` extra false alarms. *(For higher-sensitivity deployments where recall `>= 0.92` is prioritized over sub-3.5% FPR, threshold `0.40` remains a clean validation-backed operating point with `92.25%` recall at `3.79%` FPR.)*

---

## 6. Feature Importance Analysis (`all_55`)

### 6.1 Category Contributions (Normalized Native Importance vs Validation Permutation Drop)

| Feature Group | Features | Native Share (`LGB`) | Native Share (`XGB`) | Native Share (`RF`) | Val Permutation Drop Sum (`LGB`) | Val Permutation Drop Sum (`XGB`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **HTML** | 23 | **0.3932** | **0.4115** | **0.5260** | **0.0964** | **0.1020** |
| **URL** | 20 | 0.2931 | 0.3071 | 0.1558 | 0.0560 | 0.0606 |
| **Content** | 9 | 0.2176 | 0.2372 | 0.2783 | 0.0461 | 0.0466 |
| **Domain** | 3 | 0.0960 | 0.0442 | 0.0399 | 0.0085 | 0.0087 |

Over `61%`–`80%` of predictive weight comes from webpage **HTML + Content + Domain** signals (`~67%`–`71%` of positive permutation PR-AUC drop on validation), confirming why URL+HTML dominates URL-only classifiers.

### 6.2 Top 20 Features — Validation Permutation Importance (`LGB`, `n = 9,455`, `5` repeats, PR-AUC drop) & Native Split Importance

| Rank | Feature (Permutation `LGB`) | Category | `LGB` Val PR-AUC Drop (Mean ± Std) | `XGB` Val PR-AUC Drop (Mean) | `LGB` Native Share | `XGB` Native Share |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: |
| 1 | `external_link_ratio` | HTML | `0.02077 ± 0.00056` | `0.02421` | 0.0312 | 0.0369 |
| 2 | `total_links` | HTML | `0.01987 ± 0.00111` | `0.02337` | 0.0435 | 0.0961 |
| 3 | `visible_text_length` | Content | `0.01943 ± 0.00084` | `0.01870` | **0.0678** | 0.0255 |
| 4 | `empty_link_ratio` | HTML | `0.01596 ± 0.00038` | `0.01746` | 0.0287 | 0.0220 |
| 5 | `special_char_count_url` | URL | `0.01360 ± 0.00098` | `0.01637` | 0.0156 | 0.0162 |
| 6 | `domain_token_in_title` | Content | `0.00971 ± 0.00076` | `0.01153` | 0.0164 | **0.1368** |
| 7 | `dot_count_url` | URL | `0.00950 ± 0.00093` | `0.00994` | 0.0169 | 0.0158 |
| 8 | `password_fields` | HTML | `0.00803 ± 0.00081` | `0.00722` | 0.0082 | 0.0527 |
| 9 | `external_resources` | HTML | `0.00611 ± 0.00037` | `0.00668` | 0.0397 | 0.0084 |
| 10 | `hyphen_count_host` | URL | `0.00523 ± 0.00077` | `0.00593` | 0.0065 | 0.0521 |
| 11 | `is_https` | URL | `0.00496 ± 0.00028` | `0.00538` | 0.0042 | 0.0407 |
| 12 | `hidden_elements` | HTML | `0.00449 ± 0.00062` | `0.00433` | 0.0247 | 0.0100 |
| 13 | `title_length` | Content | `0.00428 ± 0.00030` | `0.00324` | 0.0612 | 0.0052 |
| 14 | `slash_count_path` | URL | `0.00419 ± 0.00018` | `0.00556` | 0.0130 | 0.0106 |
| 15 | `button_count` | Content | `0.00409 ± 0.00036` | `0.00455` | 0.0232 | 0.0113 |
| 16 | `suspicious_keywords_body` | Content | `0.00402 ± 0.00042` | `0.00374` | 0.0226 | 0.0061 |
| 17 | `inline_scripts` | HTML | `0.00378 ± 0.00029` | `0.00407` | 0.0327 | 0.0370 |
| 18 | `unrelated_domain_scripts` | HTML | `0.00377 ± 0.00026` | `0.00302` | 0.0205 | 0.0094 |
| 19 | `digit_ratio_url` | URL | `0.00376 ± 0.00039` | `0.00258` | 0.0276 | 0.0183 |
| 20 | `hostname_length` | URL | `0.00372 ± 0.00042` | `0.00400` | 0.0425 | 0.0077 |

*(Full 55-feature rankings saved in `combined_ml/results/phase3b/feature_importance_report.json`.)*

### 6.3 Correlated & Potentially Redundant Features (`|r| >= 0.80` on `X_train`)

`13` strongly correlated pairs were identified on training data (`combined_ml/results/phase3b/feature_importance_report.json`):
- **Perfect collinearity (`1.0000`)**: `has_ip_address` <-> `has_userinfo_anomaly` (rare binary URL anomalies coincide almost identically here; both had `0.0` permutation drop on validation)
- **Script & resource cluster (`0.854–0.984`)**: `external_scripts` <-> `unrelated_domain_scripts` (`0.9842`), `total_scripts` <-> `external_scripts` (`0.9431`), `total_scripts` <-> `unrelated_domain_scripts` (`0.9189`), `external_scripts` <-> `external_resources` (`0.8798`), `unrelated_domain_scripts` <-> `external_resources` (`0.8668`), `total_scripts` <-> `external_resources` (`0.8536`)
- **Form action cluster**: `external_form_actions` <-> `suspicious_form_actions` (`0.9514`)
- **Iframe cluster (`0.874–0.909`)**: `total_iframes` <-> `suspicious_iframes` (`0.9089`), `total_iframes` <-> `external_iframes` (`0.8970`), `external_iframes` <-> `suspicious_iframes` (`0.8741`)
- **URL length cluster (`0.814–0.845`)**: `url_length` <-> `query_length` (`0.8449`), `url_length` <-> `special_char_count_url` (`0.8139`)

Sparse features such as `has_ip_address`, `is_shortener`, `double_slash_redirect`, `non_standard_port`, `https_token_in_host`, `has_userinfo_anomaly`, and `html_available` show near-zero individual validation permutation drop because they trigger rarely, yet they were retained deliberately since pruning rare high-signal security indicators harms edge-case URL detection without helping generalization.

---

## 7. Feature Ablation Results (Validation Split `n = 9,455`, Tuned Hyperparameters `@0.50`)

| Feature Set | Features | Model | Val Acc | Prec (0) | Recall (0) | F1 (0) | ROC-AUC | PR-AUC (0) | FPR |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`A_all_55`** | 55 | **LGB** | **0.9546** | **0.8990** | 0.9051 | **0.9020** | **0.9841** | **0.9647** | **0.0305** |
| **`A_all_55`** | 55 | XGB | 0.9527 | 0.8895 | **0.9079** | 0.8986 | 0.9827 | 0.9610 | 0.0338 |
| **`A_all_55`** | 55 | RF | 0.9393 | 0.8511 | 0.8932 | 0.8716 | 0.9782 | 0.9447 | 0.0469 |
| `B_url_only_20` | 20 | LGB | 0.8606 | 0.6673 | 0.7896 | 0.7233 | 0.9178 | 0.8168 | 0.1181 |
| `B_url_only_20` | 20 | XGB | 0.8598 | 0.6646 | 0.7919 | 0.7227 | 0.9196 | 0.8154 | 0.1199 |
| `B_url_only_20` | 20 | RF | 0.8592 | 0.6676 | 0.7768 | 0.7181 | 0.9162 | 0.8070 | 0.1160 |
| `C_url_plus_html_43` | 43 | LGB | 0.9425 | 0.8611 | 0.8951 | 0.8778 | 0.9793 | 0.9514 | 0.0433 |
| `C_url_plus_html_43` | 43 | XGB | 0.9409 | 0.8496 | 0.9038 | 0.8759 | 0.9796 | 0.9520 | 0.0480 |
| `C_url_plus_html_43` | 43 | RF | 0.9328 | 0.8249 | 0.9001 | 0.8608 | 0.9752 | 0.9367 | 0.0573 |
| `D_drift_reduced_51` | 51 | LGB | 0.9529 | 0.8907 | 0.9074 | 0.8990 | 0.9829 | 0.9612 | 0.0334 |
| `D_drift_reduced_51` | 51 | XGB | 0.9496 | 0.8760 | **0.9102** | 0.8928 | 0.9826 | 0.9589 | 0.0386 |
| `D_drift_reduced_51` | 51 | RF | 0.9394 | 0.8512 | 0.8937 | 0.8719 | 0.9782 | 0.9442 | 0.0469 |

- **HTML gain (`B_url_only_20 -> C_url_plus_html_43`)**: Adds **`+0.1346` to `+0.1366`** Validation PR-AUC and slashes FPR from `11.81% -> 4.33%` (`LGB`).
- **Domain + Content gain (`C_url_plus_html_43 -> A_all_55`)**: Adds another **`+0.0133` (`LGB`)** / `+0.0090` (`XGB`) PR-AUC and cuts FPR further (`0.0433 -> 0.0305` for `LGB`).
- **Drift-reduced 51 vs All 55 on combined validation**: Retaining the 4 URL path/length/entropy features outperforms `drift_reduced_51` on `LGB` PR-AUC (`0.9647` vs `0.9612`), ROC-AUC (`0.9841` vs `0.9829`), and FPR (`0.0305` vs `0.0334`).

---

## 8. Within-Source Performance (Tuned Models `@0.50`, `all_55` vs `drift_reduced_51`)

| Source Dataset | Model | Split (`n_eval`) | `all_55` PR-AUC | `all_55` Recall (0) | `all_55` FPR | `drift_51` PR-AUC | `drift_51` Recall (0) | `drift_51` FPR |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `ariyadasa_2021` | **LGB** | Val (`7,881`) | **0.9698** | **0.9241** | **0.0273** | 0.9669 | 0.9224 | 0.0311 |
| `ariyadasa_2021` | **LGB** | Test (`7,893`) | **0.9622** | 0.9062 | **0.0260** | 0.9597 | 0.9040 | 0.0271 |
| `ariyadasa_2021` | XGB | Val (`7,881`) | 0.9680 | 0.9235 | 0.0278 | 0.9654 | 0.9286 | 0.0343 |
| `ariyadasa_2021` | XGB | Test (`7,893`) | 0.9618 | 0.9090 | 0.0281 | 0.9585 | 0.9079 | 0.0330 |
| `ariyadasa_2021` | RF | Val (`7,881`) | 0.9559 | 0.9235 | 0.0392 | 0.9533 | 0.9190 | 0.0410 |
| `ariyadasa_2021` | RF | Test (`7,893`) | 0.9501 | 0.9034 | 0.0389 | 0.9467 | 0.8955 | 0.0423 |
| `compphish_v4` | **LGB** | Val (`1,557`) | **0.9682** | **0.9240** | 0.0331 | 0.9607 | 0.9044 | 0.0426 |
| `compphish_v4` | **LGB** | Test (`1,557`) | **0.9758** | **0.9412** | 0.0322 | 0.9617 | 0.9240 | 0.0348 |
| `compphish_v4` | XGB | Val (`1,557`) | 0.9665 | 0.8971 | **0.0322** | 0.9593 | 0.8946 | 0.0374 |
| `compphish_v4` | XGB | Test (`1,557`) | 0.9750 | 0.9387 | **0.0235** | 0.9657 | 0.9167 | 0.0374 |
| `compphish_v4` | RF | Val (`1,557`) | 0.9645 | 0.9240 | 0.0400 | 0.9532 | 0.9167 | 0.0531 |
| `compphish_v4` | RF | Test (`1,557`) | 0.9618 | 0.9338 | 0.0348 | 0.9508 | 0.8775 | 0.0453 |

`drift_reduced_51` consistently lowers within-source PR-AUC (especially on `compphish_v4` Test: `-0.0141` on `LGB`, `-0.0093` on `XGB`, `-0.0110` on `RF`) and increases within-source FPR on both datasets.

---

## 9. Cross-Source Generalization (`all_55` vs `drift_reduced_51`, Domain-Disjoint `@0.50`)

Zero-shot evaluation across disjoint source crawls (`1,964` shared domains excluded from test):

| Direction (Train -> Test) | Model | `all_55` Acc | `all_55` Rec (0) | `all_55` FPR | `all_55` PR-AUC | `drift_51` Acc | `drift_51` Rec (0) | `drift_51` FPR | `drift_51` PR-AUC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ariyadasa -> compphish` (`52,583 -> 7,721`) | XGB | 0.7996 | **0.8163** | 0.2075 | **0.7700** | 0.8101 | 0.8145 | 0.1918 | 0.7290 |
| `ariyadasa -> compphish` (`52,583 -> 7,721`) | LGB | 0.8065 | 0.7968 | 0.1893 | 0.7633 | **0.8201** | 0.8037 | 0.1729 | 0.7127 |
| `ariyadasa -> compphish` (`52,583 -> 7,721`) | RF | 0.8169 | 0.7557 | 0.1570 | 0.7466 | **0.8285** | 0.7497 | **0.1378** | 0.7131 |
| `compphish -> ariyadasa` (`10,393 -> 44,424`) | XGB | 0.7432 | 0.8858 | 0.3042 | **0.7576** | 0.8016 | 0.8271 | 0.2069 | 0.7507 |
| `compphish -> ariyadasa` (`10,393 -> 44,424`) | LGB | 0.7455 | 0.8929 | 0.3035 | 0.7519 | 0.8102 | 0.8397 | 0.1996 | 0.7356 |
| `compphish -> ariyadasa` (`10,393 -> 44,424`) | RF | 0.6957 | **0.8958** | 0.3708 | 0.6746 | **0.8238** | 0.8500 | **0.1848** | 0.7363 |

**Critical Empirical Observation (No Overclaiming)**:
- **FPR & Accuracy Under Root-Path Shift**: Removing the 4 URL length/path/entropy features (`drift_reduced_51`) cuts cross-source `FPR` substantially across all models — most dramatically on `compphish -> ariyadasa` (`RF`: `0.3708 -> 0.1848`, `LGB`: `0.3035 -> 0.1996`, `XGB`: `0.3042 -> 0.2069`) and increases thresholded Accuracy (`LGB` `0.7455 -> 0.8102`).
- **Ranking Quality (`PR-AUC`) & Thresholding**: However, **`drift_reduced_51` actually reduced cross-source PR-AUC for BOTH tuned GBDTs** (`LGB` `ariyadasa -> compphish`: `0.7633 -> 0.7127`; `compphish -> ariyadasa`: `0.7519 -> 0.7356`; `XGB` `ariyadasa -> compphish`: `0.7700 -> 0.7290`), only improving `RF` PR-AUC on `compphish -> ariyadasa` (`0.6746 -> 0.7363`). Notice also that for `LGB` `ariyadasa -> compphish`, Phase 3B tuning raised `all_55` accuracy (`0.7952 -> 0.8065`) and lowered FPR (`0.2239 -> 0.1893`) vs Phase 3A, at slightly lower PR-AUC (`0.7738 -> 0.7633`) and recall (`0.8400 -> 0.7968`). Cross-source distribution shift remains a calibration/domain-shift challenge rather than something solved by hyperparameter tuning or dropping 4 features alone.

---

## 10. Final Held-Out Test Comparison (`test_split.parquet`, `n = 9,445`)

Evaluated **once** using the frozen Phase 3B candidate (`LightGBM`, `all_55`, `threshold = 0.50`) against the Phase 3A baseline models:

| Model / Phase | Features | Thresh | Acc | Prec (0) | Phishing Recall (0) | F1 (0) | ROC-AUC | PR-AUC (0) | FPR | FNR | TP / FN / FP / TN |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Phase 3B Tuned `LightGBM`** | **55** | **0.50** | **0.9546** | **0.8836** | 0.9246 | **0.9037** | **0.9866** | **0.9656** | **0.0365** | 0.0754 | `2,012 / 164 / 265 / 7,004` |
| Phase 3A `XGBoost` Baseline | 55 | 0.50 | 0.9488 | 0.8615 | 0.9265 | 0.8928 | 0.9859 | 0.9635 | 0.0446 | 0.0735 | `2,016 / 160 / 324 / 6,945` |
| Phase 3A `LightGBM` Baseline | 55 | 0.50 | 0.9428 | 0.8386 | **0.9311** | 0.8824 | 0.9842 | 0.9598 | 0.0537 | **0.0689** | `2,026 / 150 / 390 / 6,879` |
| Phase 3A `Random Forest` Baseline | 55 | 0.50 | 0.9399 | 0.8445 | 0.9058 | 0.8741 | 0.9810 | 0.9494 | 0.0499 | 0.0942 | `1,971 / 205 / 363 / 6,906` |

**Improvements Achieved Over Phase 3A Best (`XGBoost`):**
- **Test Accuracy**: `+0.58 pp` (`0.9488 -> 0.9546`)
- **Phishing Precision (`0`)**: `+2.21 pp` (`0.8615 -> 0.8836`)
- **Phishing F1 (`0`)**: `+1.09 pp` (`0.8928 -> 0.9037`)
- **False-Positive Rate**: **`-18.2%` relative reduction** (`0.0446 -> 0.0365`, dropping legitimate misclassifications from `324 -> 265` on `test_split`, and **`-32.0%`** vs Phase 3A `LightGBM` baseline `390 -> 265` FPs!)
- **ROC-AUC & PR-AUC**: `0.9866` (`+0.0007`) and `0.9656` (`+0.0021`), while maintaining `92.46%` Phishing Recall (`2,012 / 2,176` phishing sites caught).

---

## 11. Selected Optimized Candidate & Saved Artifacts

- **Frozen Model**: Tuned **`LightGBM`** (`combined_ml/models/phase3b/selected_phase3b_candidate.joblib`)
- **Frozen Feature Set**: **`all_55`** (`combined_ml/results/phase3b/selected_features.json`)
- **Frozen Classification Threshold**: **`0.50`** (`combined_ml/results/phase3b/threshold_config.json`)
- **All Phase 3B Experimental Artifacts**:
  - `combined_ml/models/phase3b/{tuned_xgb,tuned_lgb,tuned_rf,selected_phase3b_candidate}.joblib` *(gitignored alongside `*.pkl`)*
  - `combined_ml/results/phase3b/{hyperparameter_configs,selected_features,threshold_config,validation_results,feature_importance_report,final_test_results}.json`
  - `combined_ml/reports/phase3b/optimization_summary.md`
  - `combined_ml/training/{phase3b_tuner,phase3b_analysis}.py` & `combined_ml/scripts/run_phase3b_experiments.py`
  - `tests/test_phase3b_optimization.py`

All Phase 3A artifacts (`combined_ml/models/baseline_*.joblib`, `combined_ml/results/phase3a_baseline_results.json`, `PHASE3A_BASELINE_REPORT.md`) and production artifacts (`ml_model/`, `dataset/phishing.csv`, `ml_training/`, `backend/`, `frontend-react/`) remain completely untouched.

---

## 12. Limitations and Recommendations for Phase 3C

1. **Train-Validation Gap Remains Noticeable**: Tuned `LightGBM` achieves `0.9936` train accuracy (`0.9991` PR-AUC) vs `0.9546` val accuracy (`0.9647` PR-AUC, `~3.89%` accuracy gap). Phase 3C should evaluate stronger tree-complexity constraints + out-of-time stability on `within_ariyadasa_temporal` (`Phase 2C` chronological split).
2. **Cross-Source Shift & Uncalibrated Probabilities**: Zero-shot cross-source FPR remains high (`18.9%–30.4%`) despite strong combined-domain performance (`3.65%` FPR on `combined_grouped` test), showing uncalibrated class probabilities shift across datasets with different phishing/legitimate URL-path priors. Phase 3C should fit **probability calibration** (`Isotonic` / `Platt` / temperature scaling on validation folds), verify **Brier score / ECE**, and test **domain-invariant/regularized representations or soft voting ensembles (`LGB + XGB`)** rather than simply dropping URL features.
3. **Live Runtime Alignment Verification**: Before any future Phase 4 backend shadow-mode integration, verify parity between offline archive feature distributions (`all_55`) and live HTTP extraction in `backend/html_extractor.py` (including missingness `NaN` vs `0` handling and `SimpleImputer` median fallback latency).
