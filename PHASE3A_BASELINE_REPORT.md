# PhishGuard AI — Phase 3A Baseline Model Report

## 1. Executive Summary

Phase 3A establishes isolated, reproducible baseline machine learning benchmarks on the Phase 2C multi-source dataset (`combined_data/processed/combined_features_v2.parquet`, `62,976` samples across `40,641` unique registrable domains and `55` core features). Every model was trained and evaluated using the pre-generated domain-grouped splits so zero registrable domains overlap across training, validation, and held-out test sets.

Key findings:
- **Best Validation Baseline (`XGBoost`)**: Selected by validation minority-class PR-AUC (`0.9588`) and ROC-AUC (`0.9822`). On the untouched held-out domain-grouped test set (`9,445` samples), `XGBoost` achieved **Accuracy `0.9488`**, **ROC-AUC `0.9859`**, **PR-AUC `0.9635`**, **Phishing Recall `0.9265`**, **F1 `0.8928`**, and **FPR `0.0446`**.
- **Top Three Models**: Gradient-boosted decision trees (`XGBoost`, `LightGBM`, `HistGradientBoosting`) outperformed bagging trees (`Random Forest`, `Extra Trees`) and the linear baseline (`Logistic Regression`) across both Validation ROC-AUC (`0.9813`–`0.9822`) and Validation PR-AUC (`0.9544`–`0.9588`).
- **Multimodal HTML Feature Gain**: In controlled ablations, adding HTML inspection features (`Group B`, 43 features) over URL-only features (`Group A`, 20 features) boosted Validation PR-AUC by **+0.1313** for `Random Forest` (`0.8078 -> 0.9391`) and **+0.1240** for `LightGBM` (`0.8204 -> 0.9444`). Adding domain lexical + page content features (`Group D`, 55 features) further pushed Validation PR-AUC to **`0.9461`** (`RF`) and **`0.9545`** (`LGB`).
- **Cross-Source Shift Quantified**: Within-source domain-grouped test PR-AUC reaches **`0.9561`** (`ariyadasa_2021`, `LGB`) and **`0.9766`** (`compphish_v4`, `LGB`), whereas zero-shot cross-source transfer (`compphish -> ariyadasa`) drops to `0.6822` PR-AUC (`RF`) / `0.7719` (`LGB`) due to dataset collection shift (`compphish_v4` root-path/URL length differences). Removing just four URL path/length/entropy features (`drift_reduced_51`) immediately improved cross-source accuracy from `0.7244 -> 0.8357` (`RF`) and `0.7504 -> 0.8126` (`LGB`).

---

## 2. Experimental Setup

- **Source Dataset**: `combined_data/processed/combined_features_v2.parquet` (`62,976` clean deduplicated rows; `14,517` Phishing [`23.05%`, label `0`]; `48,459` Legitimate [`76.95%`, label `1`]; Legitimate:Phishing ratio `3.34:1`; HTML available on `62,951` rows [`99.96%`]).
- **Label Convention & Positive Class**:
  - `label = 0`: **Phishing (Positive Class)** for Precision, Recall (`phishing_recall`), F1, ROC-AUC, PR-AUC, FPR, FNR, and confusion matrices.
  - `label = 1`: **Legitimate (Negative Class)**.
- **Splits (`combined_data/processed/v2_splits/combined_grouped`)**:
  - `train_split.parquet`: `44,076` rows (`10,159` Phishing, `33,917` Legitimate)
  - `val_split.parquet`: `9,455` rows (`2,182` Phishing, `7,273` Legitimate)
  - `test_split.parquet`: `9,445` rows (`2,176` Phishing, `7,269` Legitimate)
- **Preprocessing Discipline**:
  - `SimpleImputer(strategy="median")` inside `sklearn.pipeline.Pipeline`, fitted **only on `X_train`**.
  - `25` rows with unavailable HTML retain `NaN` prior to training-median imputation (never filled with `0` at preprocessing time).
  - `StandardScaler()` applied **only** to `Logistic Regression`; tree models consume raw numeric/imputed features directly.
- **Imbalance Handling**:
  - `Random Forest`, `LightGBM`, `Extra Trees`, `HistGradientBoosting`, `Logistic Regression`: `class_weight="balanced"`.
  - `XGBoost`: `scale_pos_weight = count(y_train == 0) / count(y_train == 1) = 10,159 / 33,917 = 0.2995` (because XGBoost scales class `1` by `scale_pos_weight`, setting `n_phish / n_legit` upweights minority Phishing class `0` identically to balanced weighting).
- **Reproducibility**: Fixed `RANDOM_SEED = 42` across all estimators (`combined_ml/results/baseline_config.json`).

---

## 3. Leakage Verification & Metadata Exclusion

Strict column isolation in `combined_ml/training/baseline_preprocess.py` selects explicitly from the `55` core schema columns and raises an error if any metadata or leakage column enters `X`:
- **Excluded columns**: `raw_url`, `url`, `registrable_domain`, `sample_id`, `source_dataset`, `label_provenance`, `collection_timestamp`, `html_status`, `html_bytes`, `html_sha256`, `label`.
- **Disjoint Domain Verification**: `verify_domain_disjoint_splits()` asserted before every fit/evaluation that `train ∩ val`, `train ∩ test`, and `val ∩ test` have `0` shared `registrable_domain` values (including cross-source splits where `1,964` shared domains were quarantined out of test manifests in Phase 2C).

---

## 4. Baseline Model Comparison (All 55 Core Features)

Ranked by **Validation PR-AUC** (minority Phishing class `0`), tie-broken by Validation ROC-AUC:

### 4.1 Validation Set Performance (`n = 9,455`: `2,182` Phishing, `7,273` Legitimate)

| Rank | Model | Accuracy | Precision | Phishing Recall | F1 | ROC-AUC | PR-AUC | FPR | FNR | Train (s) | Predict (ms/1k) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | **XGBoost** | **0.9512** | **0.8819** | 0.9106 | **0.8961** | **0.9822** | **0.9588** | **0.0366** | 0.0894 | 12.00 | 10.34 |
| 2 | **LightGBM** | 0.9444 | 0.8548 | **0.9143** | 0.8835 | 0.9814 | 0.9545 | 0.0466 | **0.0857** | 10.21 | 17.17 |
| 3 | **HistGradientBoosting** | 0.9439 | 0.8551 | 0.9115 | 0.8824 | 0.9813 | 0.9544 | 0.0463 | 0.0885 | 28.31 | 37.70 |
| 4 | **Random Forest** | 0.9412 | 0.8601 | 0.8900 | 0.8748 | 0.9784 | 0.9461 | 0.0434 | 0.1100 | 15.04 | 48.27 |
| 5 | **Extra Trees** | 0.9093 | 0.7615 | 0.8836 | 0.8180 | 0.9649 | 0.9159 | 0.0830 | 0.1164 | 7.41 | 49.79 |
| 6 | **Logistic Regression** | 0.8749 | 0.6734 | 0.8891 | 0.7663 | 0.9447 | 0.8372 | 0.1294 | 0.1109 | **2.84** | **4.90** |

### 4.2 Training Set Fit & Validation Confusion Matrices (`0 = Phishing`)

| Model | Train Acc | Train ROC-AUC | Train PR-AUC | Train Recall | Val TP (Phish Caught) | Val FN (Phish Missed) | Val FP (Legit Flagged) | Val TN (Legit Correct) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **XGBoost** | 0.9822 | 0.9985 | 0.9949 | 0.9882 | 1,987 | 195 | **266** | **7,007** |
| **LightGBM** | 0.9683 | 0.9962 | 0.9879 | 0.9753 | **1,995** | **187** | 339 | 6,934 |
| **HistGradientBoosting** | 0.9673 | 0.9957 | 0.9867 | 0.9711 | 1,989 | 193 | 337 | 6,936 |
| **Random Forest** | 0.9875 | 0.9996 | 0.9988 | 0.9959 | 1,942 | 240 | 316 | 6,957 |
| **Extra Trees** | 0.9392 | 0.9897 | 0.9729 | 0.9515 | 1,928 | 254 | 604 | 6,669 |
| **Logistic Regression** | 0.8804 | 0.9485 | 0.8660 | 0.8959 | 1,940 | 242 | 941 | 6,332 |

---

## 5. Selected Best Baseline on Held-Out Test Set

`XGBoost` was selected solely from validation metrics prior to evaluating `test_split.parquet` (`n = 9,445`: `2,176` Phishing, `7,269` Legitimate):

| Split | Samples | Accuracy | Precision | Phishing Recall | F1 | ROC-AUC | PR-AUC | FPR | FNR | Predict (ms/1k) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Validation** | 9,455 | 0.9512 | 0.8819 | 0.9106 | 0.8961 | 0.9822 | 0.9588 | 0.0366 | 0.0894 | 10.34 |
| **Held-Out Test** | 9,445 | **0.9488** | **0.8615** | **0.9265** | **0.8928** | **0.9859** | **0.9635** | **0.0446** | **0.0735** | 16.60 |

Held-out Test Confusion Matrix (`XGBoost`, `0 = Phishing`):
- **True Positives (Phishing caught)**: `2,016`
- **False Negatives (Phishing missed)**: `160` (`7.35%` FNR)
- **False Positives (Legitimate flagged as phishing)**: `324` (`4.46%` FPR)
- **True Negatives (Legitimate cleared)**: `6,945`

---

## 6. Feature Group Ablation Study (`combined_grouped` Validation)

Ablations evaluated cumulative feature groups on `Random Forest` and `LightGBM`:
- **Group A (`A_url_only`, 20 features)**: URL lexical + entropy features only
- **Group B (`B_url_plus_html`, 43 features)**: Group A + 23 HTML structure/form/script/link features
- **Group C (`C_url_html_domain`, 46 features)**: Group B + 3 domain lexical features (`tld_length`, `domain_digit_ratio`, `domain_shannon_entropy`)
- **Group D (`D_all_55`, 55 features)**: Group C + 9 content/title features

| Feature Group | Features | Model | Val Acc | Precision | Phishing Recall | F1 | ROC-AUC | PR-AUC | FPR |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `A_url_only` | 20 | Random Forest | 0.8638 | 0.6832 | 0.7640 | 0.7213 | 0.9170 | 0.8078 | 0.1063 |
| `A_url_only` | 20 | LightGBM | 0.8546 | 0.6462 | 0.8171 | 0.7217 | 0.9213 | 0.8204 | 0.1342 |
| `B_url_plus_html` | 43 | Random Forest | 0.9343 | 0.8354 | 0.8909 | 0.8623 | 0.9758 | 0.9391 | 0.0527 |
| `B_url_plus_html` | 43 | LightGBM | 0.9342 | 0.8178 | **0.9198** | 0.8658 | 0.9774 | 0.9444 | 0.0615 |
| `C_url_html_domain` | 46 | Random Forest | 0.9328 | 0.8318 | 0.8886 | 0.8593 | 0.9753 | 0.9374 | 0.0539 |
| `C_url_html_domain` | 46 | LightGBM | 0.9343 | 0.8248 | 0.9083 | 0.8646 | 0.9780 | 0.9471 | 0.0579 |
| `D_all_55` | 55 | Random Forest | **0.9412** | **0.8601** | 0.8900 | **0.8748** | **0.9784** | **0.9461** | **0.0434** |
| `D_all_55` | 55 | LightGBM | **0.9444** | **0.8548** | 0.9143 | **0.8835** | **0.9814** | **0.9545** | **0.0466** |

Key takeaway: HTML structure (`Group A -> Group B`) contributes the single largest accuracy and PR-AUC leap (`+7.05%` to `+7.96%` accuracy; `+0.1240` to `+0.1313` PR-AUC), while page title & content cues (`Group C -> Group D`) contribute an additional `+0.0073` (`LGB`) to `+0.0088` (`RF`) PR-AUC and reduce false positives from `421 -> 339` (`LGB`) and `392 -> 316` (`RF`).

---

## 7. Within-Source Evaluation (Domain-Grouped Splits)

Evaluating single-source domain-grouped splits isolates whether performance comes from source-specific artifacts:

| Source Dataset | Model | Split (Train / Eval) | Accuracy | Precision | Phishing Recall | F1 | ROC-AUC | PR-AUC | FPR |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ariyadasa_2021` | LightGBM | Val (`36,809` / `7,881`) | 0.9536 | 0.8719 | 0.9292 | 0.8996 | 0.9858 | 0.9648 | 0.0394 |
| `ariyadasa_2021` | LightGBM | Test (`36,809` / `7,893`) | 0.9516 | 0.8743 | 0.9158 | 0.8946 | 0.9812 | 0.9561 | 0.0381 |
| `ariyadasa_2021` | Random Forest | Val (`36,809` / `7,881`) | 0.9529 | 0.8768 | 0.9190 | 0.8974 | 0.9828 | 0.9578 | 0.0373 |
| `ariyadasa_2021` | Random Forest | Test (`36,809` / `7,893`) | 0.9487 | 0.8802 | 0.8927 | 0.8864 | 0.9789 | 0.9495 | 0.0351 |
| `compphish_v4` | LightGBM | Val (`7,279` / `1,557`) | 0.9518 | 0.9173 | 0.8971 | 0.9071 | 0.9865 | 0.9697 | 0.0287 |
| `compphish_v4` | LightGBM | Test (`7,279` / `1,557`) | **0.9608** | **0.9201** | **0.9314** | **0.9257** | **0.9892** | **0.9766** | **0.0287** |
| `compphish_v4` | Random Forest | Val (`7,279` / `1,557`) | 0.9544 | 0.9100 | 0.9167 | 0.9133 | 0.9841 | 0.9661 | 0.0322 |
| `compphish_v4` | Random Forest | Test (`7,279` / `1,557`) | 0.9570 | 0.9108 | 0.9265 | 0.9186 | 0.9825 | 0.9639 | 0.0322 |

Both sources individually exceed `0.948` accuracy and `0.949` PR-AUC on unseen domains, confirming strong genuine phishing vs legitimate separability within both benchmarks.

---

## 8. Cross-Source Generalization & Drift-Reduced Feature Test

To test generalization across completely independent capture pipelines (`1,964` shared domains excluded from test manifests), models trained on one source were evaluated zero-shot on the other using both all `55` features and `drift_reduced_51` (which excludes `url_length`, `path_length`, `slash_count_path`, and `url_shannon_entropy` — the main URL-path artifacts identified in Phase 2B/2C):

| Direction (Train -> Test) | Feature Set | Model | Accuracy | Precision | Phishing Recall | F1 | ROC-AUC | PR-AUC | FPR |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ariyadasa -> compphish` (`52,583 -> 7,721`) | `all_55` | LGB | 0.7952 | 0.6160 | 0.8400 | 0.7108 | 0.8818 | **0.7738** | 0.2239 |
| `ariyadasa -> compphish` (`52,583 -> 7,721`) | `drift_reduced_51` | LGB | 0.8065 | 0.6325 | **0.8452** | **0.7235** | 0.8831 | 0.7550 | 0.2101 |
| `ariyadasa -> compphish` (`52,583 -> 7,721`) | `all_55` | RF | 0.8223 | 0.6887 | 0.7423 | 0.7145 | 0.8797 | 0.7411 | 0.1435 |
| `ariyadasa -> compphish` (`52,583 -> 7,721`) | `drift_reduced_51` | RF | **0.8237** | **0.6954** | 0.7324 | 0.7134 | **0.8845** | 0.7139 | **0.1372** |
| `compphish -> ariyadasa` (`10,393 -> 44,424`) | `all_55` | LGB | 0.7504 | 0.4999 | **0.8859** | 0.6391 | 0.8887 | **0.7719** | 0.2946 |
| `compphish -> ariyadasa` (`10,393 -> 44,424`) | `drift_reduced_51` | LGB | 0.8126 | 0.5876 | 0.8343 | 0.6895 | 0.8959 | 0.7679 | 0.1947 |
| `compphish -> ariyadasa` (`10,393 -> 44,424`) | `all_55` | RF | 0.7244 | 0.4721 | 0.8845 | 0.6156 | 0.8644 | 0.6822 | 0.3288 |
| `compphish -> ariyadasa` (`10,393 -> 44,424`) | `drift_reduced_51` | RF | **0.8357** | **0.6288** | 0.8335 | **0.7168** | **0.9002** | 0.7435 | **0.1636** |

**Diagnosis**: When training on `compphish_v4` (where legitimate sites are disproportionately root URLs), models with all 55 features heavily memorize short-path/low-length heuristics, producing `32.88%` FPR (`RF`) and `29.46%` FPR (`LGB`) on `ariyadasa_2021` deep URLs. Dropping the four URL path/length/entropy columns cuts `RF` cross-source FPR in half (`0.3288 -> 0.1636`) and boosts cross-source accuracy by **`+11.13%`** (`0.7244 -> 0.8357`) and ROC-AUC to **`0.9002`**.

---

## 9. Honest Comparison Against Legacy Production `url11` Baseline

From `ml_model/model_metadata.json`, the existing production `url11` model reports:
- **Dataset & Split**: UCI Phishing Websites (`11,055` rows, `11` URL-only features, random stratified `80/20` split — `8,844` train / `2,211` test — **not** domain-grouped)
- **Production Best (`Random Forest`)**: Test Accuracy `0.9086`, ROC-AUC `0.9624`, Phishing Precision `0.9219`, Phishing Recall `0.8673`, F1 `0.8938`.

Why raw numbers are **not** directly comparable across the two benchmarks:
1. **Split Leakage vs Domain Disjointness**: `url11` uses a random `80/20` split where identical or similar domains can appear in train and test, inflating URL-only accuracy (`0.9086` vs `0.8638` on our `Group A` domain-grouped URL-only split).
2. **Dataset Size & Feature Representation**: Phase 3A covers `62,976` real HTML+URL records (`5.7×` larger) across `40,641` unique domains using domain-disjoint evaluation.
3. **Combined Signal Advantage**: Even under strict zero-domain-overlap evaluation, our `XGBoost` 55-feature combined baseline surpasses the legacy `url11` test benchmark on overall accuracy (`0.9488` vs `0.9086`), ROC-AUC (`0.9859` vs `0.9624`), and Phishing Recall (`0.9265` vs `0.8673`).

---

## 10. Overfitting & Latency Analysis

- **Generalization Gap (Train Acc − Val Acc / Train PR-AUC − Val PR-AUC)**:
  - `Random Forest`: `0.9875 -> 0.9412` (`4.63%` acc gap; `0.9988 -> 0.9461`, `0.0527` PR-AUC gap) — deeper default trees memorize training domains more than boosted models.
  - `XGBoost`: `0.9822 -> 0.9512` (`3.10%` acc gap; `0.9949 -> 0.9588`, `0.0361` PR-AUC gap).
  - `LightGBM`: `0.9683 -> 0.9444` (`2.39%` acc gap; `0.9879 -> 0.9545`, `0.0334` PR-AUC gap).
  - `HistGradientBoosting`: `0.9673 -> 0.9439` (`2.34%` acc gap; `0.9867 -> 0.9544`, `0.0323` PR-AUC gap).
  - `Extra Trees`: `0.9392 -> 0.9093` (`2.99%` acc gap; lower overall ceiling `0.9159` PR-AUC).
  - `Logistic Regression`: `0.8804 -> 0.8749` (`0.55%` acc gap; underfits nonlinear URL+HTML interactions).
- **Inference Latency (`ms per 1,000 validation rows`)**:
  - `Logistic Regression`: `4.90 ms/1k`
  - `XGBoost`: `10.34 ms/1k` (Val) / `16.60 ms/1k` (Test)
  - `LightGBM`: `17.17 ms/1k`
  - `HistGradientBoosting`: `37.70 ms/1k`
  - `Random Forest`: `48.27 ms/1k`
  - `Extra Trees`: `49.79 ms/1k`

`XGBoost` and `LightGBM` simultaneously deliver the highest detection metrics **and** `~3–5×` faster batch prediction than tree-bagging baselines (`RF`/`ET`), well under `0.02 ms` per sample.

---

## 11. Artifacts Generated & Production Isolation Guarantees

All Phase 3A code, models, results, and tests remain strictly isolated outside production directories:
- `combined_ml/training/__init__.py`
- `combined_ml/training/baseline_preprocess.py`
- `combined_ml/training/baseline_trainer.py`
- `combined_ml/scripts/run_phase3a_experiments.py`
- `combined_ml/results/baseline_config.json`
- `combined_ml/results/phase3a_baseline_results.json`
- `combined_ml/models/baseline_{rf,xgb,lgb,et,hgb,lr}.joblib` (excluded from Git in `.gitignore` alongside `*.pkl` to avoid committing ~130 MB of binary weights)
- `combined_ml/reports/model_comparison_summary.md`
- `tests/test_phase3a_baselines.py`

Zero modifications were made to `ml_model/`, `dataset/phishing.csv`, `ml_training/`, `backend/`, or `frontend-react/`.

---

## 12. Limitations Observed in Phase 3A

1. **Default Baseline Hyperparameters Only**: No hyperparameter tuning, regularization search, or early stopping was performed yet (hence `Random Forest` and `XGBoost` still exhibit `3.1%`–`4.6%` Train-Val accuracy gaps).
2. **Default `0.50` Decision Threshold & Uncalibrated Probabilities**: Balanced weighting optimizes minority recall (`91%`–`92.6%`) at `3.66%`–`4.46%` FPR; probability calibration (`Platt` / `Isotonic`) and threshold selection by target FPR (e.g., `<= 2%` or `<= 3%` FPR) remain unapplied.
3. **Cross-Source URL-Length/Path Sensitivity**: Models using all 55 features still over-rely on URL length/path artifacts (`FPR = 29.5%–32.9%` in `compphish -> ariyadasa`).
4. **Temporal Validation Pending**: The Phase 2C chronological split (`within_ariyadasa_temporal`) was reserved for Phase 3B tuning/temporal robustness analysis rather than baseline model selection.

---

## 13. Recommendations for Phase 3B

1. **Tune & Regularize Top Three GBDT Candidates (`XGBoost`, `LightGBM`, `HistGradientBoosting`)**: Focus on `max_depth` / `num_leaves`, `min_child_samples`, `subsample` / `colsample_bytree`, and `reg_lambda` / `reg_alpha` using validation PR-AUC on `combined_grouped` to close the Train-Val generalization gap without degrading minority-class recall.
2. **Evaluate Chronological Generalization (`within_ariyadasa_temporal`)**: Measure temporal decay across capture dates before locking any candidate model for production consideration.
3. **Evaluate Feature Regularization Against URL-Length Drift**: Compare `all_55` vs `drift_reduced_51` (or monotonic/regularized URL path features) during Phase 3B tuning so cross-source FPR stays low under `ariyadasa <-> compphish` domain shifts.
4. **Probability Calibration & Threshold Tuning**: Fit post-hoc calibration (`CalibratedClassifierCV` on validation folds or dedicated split) and document ROC/PR operating points (e.g., `FPR <= 2%`, `FPR <= 3%`, max-F1) before any future shadow-mode backend integration.
