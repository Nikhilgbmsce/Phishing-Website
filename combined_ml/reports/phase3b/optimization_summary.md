# Phase 3B Optimization Summary

- **Frozen Candidate**: `LightGBM` (`LGB`)
- **Frozen Feature Set**: `all_55` (`55` features)
- **Frozen Classification Threshold**: `0.50` (class `0 = Phishing`)

## Held-Out Domain-Grouped Test Comparison (`n = 9,445`)

| Candidate | Thresh | Acc | Prec (0) | Recall (0) | F1 (0) | ROC-AUC | PR-AUC (0) | FPR | FNR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Phase 3B **LightGBM (all_55)** | 0.50 | **0.9546** | **0.8836** | **0.9246** | **0.9037** | **0.9866** | **0.9656** | **0.0365** | **0.0754** |
| Phase 3B LightGBM (default thresh) | 0.50 | 0.9546 | 0.8836 | 0.9246 | 0.9037 | 0.9866 | 0.9656 | 0.0365 | 0.0754 |
| Phase 3A XGBoost baseline (55f) | 0.50 | 0.9488 | 0.8615 | 0.9265 | 0.8928 | 0.9859 | 0.9635 | 0.0446 | 0.0735 |
