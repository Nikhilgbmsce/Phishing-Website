# Combined ML Baseline Model Comparison Summary (Phase 3A)

- **Dataset**: `combined_data/processed/combined_features_v2.parquet` (`62,976` samples, `55` core features, `40,641` unique registrable domains)
- **Domain-Grouped Splits**: Train `44,076` | Validation `9,455` | Test `9,445` (`0` overlapping registrable domains across splits)
- **Label Encoding**: `0 = Phishing (positive class)` | `1 = Legitimate`
- **Preprocessing**: Training-only `SimpleImputer(strategy='median')` (no zero-filling for missing HTML); `StandardScaler()` applied only to Logistic Regression.

## Validation & Held-Out Test Leaderboard (All 55 Features)

| Rank | Model | Split | Accuracy | Precision (0) | Phishing Recall (0) | F1 (0) | ROC-AUC | PR-AUC (0) | FPR | FNR | Train (s) | Predict (ms/1k) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | **XGBoost** | Val | **0.9512** | **0.8819** | 0.9106 | **0.8961** | **0.9822** | **0.9588** | **0.0366** | 0.0894 | 12.00 | 10.34 |
| — | **XGBoost** | **Test** | **0.9488** | **0.8615** | **0.9265** | **0.8928** | **0.9859** | **0.9635** | **0.0446** | **0.0735** | — | 16.60 |
| 2 | LightGBM | Val | 0.9444 | 0.8548 | **0.9143** | 0.8835 | 0.9814 | 0.9545 | 0.0466 | **0.0857** | 10.21 | 17.17 |
| 3 | HistGradientBoosting | Val | 0.9439 | 0.8551 | 0.9115 | 0.8824 | 0.9813 | 0.9544 | 0.0463 | 0.0885 | 28.31 | 37.70 |
| 4 | Random Forest | Val | 0.9412 | 0.8601 | 0.8900 | 0.8748 | 0.9784 | 0.9461 | 0.0434 | 0.1100 | 15.04 | 48.27 |
| 5 | Extra Trees | Val | 0.9093 | 0.7615 | 0.8836 | 0.8180 | 0.9649 | 0.9159 | 0.0830 | 0.1164 | 7.41 | 49.79 |
| 6 | Logistic Regression | Val | 0.8749 | 0.6734 | 0.8891 | 0.7663 | 0.9447 | 0.8372 | 0.1294 | 0.1109 | 2.84 | 4.90 |

Machine-readable full results: `combined_ml/results/phase3a_baseline_results.json`.
