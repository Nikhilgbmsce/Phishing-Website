# PhishGuard AI — Model Evaluation Report

All metrics in this report are verified directly against frozen evaluation artifacts (`combined_ml/results/phase3b/validation_results.json`, `phase3b/final_test_results.json`, `phase3c/robustness_results.json`, `phase3d/fallback_validation_results.json`, `phase3d/final_test_results.json`, `phase3d/cross_source_fallback.json`, and `ml_model/model_metadata.json`). Positive class for Precision, Recall, F1, ROC-AUC, PR-AUC, and FPR is **`0 = Phishing`**.

---

## 1. Production Models — Summary Comparison

### 1.1 Combined `LightGBM` (`all_55`, 55 features, Threshold `0.50`)
*Hyperparameters*: `n_estimators=600`, `num_leaves=63`, `max_depth=10`, `learning_rate=0.1`, `min_child_samples=20`, `subsample=0.9` (`subsample_freq=1`), `colsample_bytree=0.6`, `reg_alpha=3.0`, `reg_lambda=10.0`, `class_weight="balanced"`. Median `SimpleImputer` fitted strictly on `train_split` (`44,076` rows).

| Evaluation Split | Samples (`n`) | Threshold | Accuracy | Precision (`0`) | Recall (`0`) | F1-Score (`0`) | ROC-AUC | PR-AUC (`0`) | FPR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Training (`train_split`)** | `44,076` | `0.50` | `99.36%` | `97.36%` | `99.91%` | `98.62%` | `0.9998` | `0.9991` | `0.81%` |
| **Validation (`val_split`)** | `9,455` | `0.50` | `95.46%` | `89.90%` | `90.51%` | `90.20%` | `0.9841` | `0.9647` | `3.05%` |
| **Held-Out Test (`test_split`)** | **`9,445`** | **`0.50`** | **`95.46%`** | **`88.36%`** | **`92.46%`** | **`90.37%`** | **`0.9866`** | **`0.9656`** | **`3.65%`** |

*Held-Out Test Confusion Matrix (`n = 9,445`)*: `TP = 2,012`, `FN = 164`, `FP = 265`, `TN = 7,004` (`FNR = 7.54%`).

### 1.2 URL-Only Fallback `LightGBM` (`url_domain_23`, 23 features, Threshold `0.65`)
*Hyperparameters*: `n_estimators=400`, `num_leaves=45`, `max_depth=-1`, `learning_rate=0.08`, `min_child_samples=35`, `subsample=0.9` (`subsample_freq=1`), `colsample_bytree=0.7`, `reg_lambda=1.0`, `reg_alpha=0.0`, `class_weight="balanced"`.

| Evaluation Split | Samples (`n`) | Threshold | Accuracy | Precision (`0`) | Recall (`0`) | F1-Score (`0`) | ROC-AUC | PR-AUC (`0`) | FPR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Validation (`val_split`)** | `9,455` | `0.50` | `86.98%` | `68.51%` | `80.66%` | `74.09%` | `0.9266` | `0.8384` | `11.12%` |
| **Validation (`val_split`)** | `9,455` | `0.65` | `88.76%` | `77.52%` | `72.23%` | `74.78%` | `0.9266` | `0.8384` | `6.28%` |
| **Held-Out Test (`test_split`)** | **`9,445`** | **`0.65`** | **`88.31%`** | **`75.09%`** | **`73.71%`** | **`74.40%`** | **`0.9309`** | **`0.8341%` (`0.8341`)** | **`7.32%`** |

*Held-Out Test Confusion Matrix (`n = 9,445` @ `0.65`)*: `TP = 1,604`, `FN = 572`, `FP = 532`, `TN = 6,737` (`FNR = 26.29%`). Raising the fallback threshold from `0.50` to `0.65` reduces false positives from `900` (`12.38%` FPR) to `532` (`7.32%` FPR) on held-out test data while preserving balanced F1 (`74.40%`).

---

## 2. Why `LightGBM` Was Selected Over `Random Forest` and `XGBoost`

Comparison on domain-disjoint Validation (`val_split`, `n = 9,455`, Tuned Hyperparameters, `all_55`, threshold `0.50`):

| Model | Val Accuracy | Precision (`0`) | Recall (`0`) | F1 (`0`) | ROC-AUC | PR-AUC (`0`) | FPR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Tuned `LightGBM`** | **`95.46%`** | **`89.90%`** | `90.51%` | **`90.20%`** | **`0.9841`** | **`0.9647`** | **`3.05%`** |
| Tuned `XGBoost` | `95.27%` | `88.95%` | **`90.79%`** | `89.86%` | `0.9827` | `0.9610` | `3.38%` |
| Tuned `Random Forest` | `93.93%` | `85.11%` | `89.32%` | `87.16%` | `0.9782` | `0.9447` | `4.69%` |

**Reasons for Selecting `LightGBM`**:
1. **Highest Precision-Recall AUC & Lowest False Positives**: Beat Tuned Random Forest by `+0.0200` PR-AUC (`0.9647` vs `0.9447`) and cut validation FPR by **`34.9%` relative** (`3.05%` vs `4.69%`), eliminating `119` false positives (`222` vs `341`).
2. **Held-Out Generalization**: Improved test PR-AUC over Phase 3A `XGBoost` (`0.9656` vs `0.9635`) and achieved `92.46%` held-out phishing recall.
3. **Production Footprint & Fast SHAP**: Lightweight serialization and native C++ `TreeExplainer` runtime (`~63 ms` for 55 features in single-request inference), avoiding heavy tree-ensemble SHAP startup latency seen in large Random Forests.

---

## 3. Feature Group Importance, Robustness & Dataset Shift

### 3.1 SHAP Global Drivers (`val_split`, `n = 9,455`)
In `combined_ml/results/phase3c/global_shap_summary.json`, top global `mean(|SHAP|)` drivers include `total_links` (`0.7979`), `visible_text_length` (`0.7174`), `special_char_count_url` (`0.6081`), `domain_token_in_title` (`0.5525`), `external_link_ratio` (`0.5299`), and `dot_count_url` (`0.4556`). In Phase 3B feature-importance analysis, `61%`–`80%` of predictive weight derives from webpage HTML + content + domain signals.

### 3.2 Missing-HTML & Empty-DOM Robustness (`val_split`, `n = 9,455`)
Phase 3C (`robustness_results.json`) uncovered two critical failure modes when running the `55f` model alone without routing:
- **100% Missing HTML (Median Imputed)**: Recall collapsed from `90.51%` -> **`16.59%`** (`F1 = 0.2826`). **Mitigated in Phase 3D/4** by Case B routing (`url_domain_23`, `72.23%` val / `73.71%` test recall).
- **Empty Static DOM (`0` links/forms/scripts, `<50` text chars)**: FPR spiked from `3.05%` -> **`78.17%`** (`5,685 / 7,273` legitimate sites flagged as phishing!). **Mitigated in Phase 3D/4** by Case C `incomplete_dom_fallback`, eliminating empty-DOM false-positive bursts and flagging uncertainty.

### 3.3 Cross-Source Dataset Shift (`phase3d/cross_source_fallback.json` & `phase3c`)
When evaluating fallback (`url_domain_23` @ `0.65`) trained on one source against the other:
- **Ariyadasa (`52,583`) -> CompPhish (`7,721`)**: Accuracy `77.83%`, ROC-AUC `0.8202`, PR-AUC `0.7240`, FPR `17.40%`.
- **CompPhish (`10,393`) -> Ariyadasa (`44,424`)**: Accuracy `55.79%`, ROC-AUC `0.7189`, PR-AUC `0.5204`, FPR `51.75%`.
This demonstrates why training on the unified multi-source dataset and pairing URL signals with live HTML features is critical for real-world generalization.

---

## 4. Preserved Legacy UCI `url11` Benchmark (`n = 11,055`, Non-Comparable)
Kept strictly separated in `ml_model/model_metadata.json` (`8,844` train / `2,211` random 80/20 test, 5-fold CV selected **Random Forest**):
- **Random Forest (`url11` Best CV)**: CV Acc `90.56%`, Test Acc `90.86%`, Test AUC `0.9624`, Precision `92.19%`, Recall `86.73%`, F1 `89.38%`, Brier `0.0709`.
- *Other 7 legacy UCI benchmark models (`XGBoost`, `LightGBM`, `Decision Tree`, `MLP`, `Logistic Regression`, `Naive Bayes`, `Stacking`)* remain intact in `ml_model/all_results.pkl` and are rendered cleanly in a separated Dashboard section.
