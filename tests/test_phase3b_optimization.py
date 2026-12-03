"""Unit tests for Phase 3B tuning, threshold selection, importance & isolation."""

from __future__ import annotations

import os
import sys
import unittest

import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from combined_ml.extraction.offline_extractor import COMBINED_CORE_FEATURES  # noqa: E402
from combined_ml.training.phase3b_analysis import (  # noqa: E402
    DRIFT_REDUCED_51_FEATURES,
    DRIFT_URL_ARTIFACTS,
    analyze_correlated_features,
    compute_native_and_group_importance,
    compute_val_permutation_importance,
)
from combined_ml.training.phase3b_tuner import (  # noqa: E402
    THRESHOLDS_TO_COMPARE,
    evaluate_probabilities,
    sweep_thresholds,
    tune_model_on_val,
)


def _make_synthetic_split(n_rows: int = 120, seed: int = 7) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    data = {col: rng.normal(loc=0.0, scale=1.0, size=n_rows) for col in COMBINED_CORE_FEATURES}
    y = np.array([0] * (n_rows // 3) + [1] * (n_rows - n_rows // 3), dtype=int)
    rng.shuffle(y)
    # Inject genuine signal for class 0 (Phishing) vs class 1 (Legitimate)
    phish_mask = y == 0
    X_df = pd.DataFrame(data)
    X_df.loc[phish_mask, "suspicious_form_actions"] += 2.5
    X_df.loc[phish_mask, "url_shannon_entropy"] += 1.5
    X_df.loc[phish_mask, "is_https"] = 0.0
    X_df.loc[~phish_mask, "is_https"] = 1.0
    # Add missingness to confirm median imputer works cleanly
    X_df.loc[:4, "total_forms"] = np.nan
    return X_df, y


class TestPhase3BOptimization(unittest.TestCase):
    def test_threshold_sweep_and_class_zero_metrics(self) -> None:
        y_val = np.array([0, 0, 0, 1, 1, 1, 1, 1], dtype=int)
        # p_phish corresponds strictly to P(y == 0)
        p_phish = np.array([0.85, 0.72, 0.58, 0.62, 0.42, 0.30, 0.20, 0.10], dtype=float)
        sweep = sweep_thresholds(p_phish, y_val)
        self.assertEqual([r["threshold"] for r in sweep["thresholds"]], THRESHOLDS_TO_COMPARE)

        at_0_65 = next(r for r in sweep["thresholds"] if r["threshold"] == 0.65)
        # Above 0.65: first 2 true phish caught (TP=2, FN=1), 0 FP -> FPR=0.0, Recall=2/3
        self.assertAlmostEqual(at_0_65["phishing_recall"], 2.0 / 3.0, places=5)
        self.assertAlmostEqual(at_0_65["fpr"], 0.0, places=5)
        self.assertIn(sweep["recommended"]["threshold"], THRESHOLDS_TO_COMPARE)

        m50 = evaluate_probabilities(p_phish, y_val, threshold=0.50)
        self.assertEqual(m50["confusion_matrix_phish_pos"]["tp_phish_caught"], 3)
        self.assertEqual(m50["confusion_matrix_phish_pos"]["fp_legit_flagged_phish"], 1)

    def test_tune_importance_permutation_correlation_and_drift51(self) -> None:
        self.assertEqual(len(DRIFT_REDUCED_51_FEATURES), 51)
        for art in DRIFT_URL_ARTIFACTS:
            self.assertNotIn(art, DRIFT_REDUCED_51_FEATURES)

        X_tr, y_tr = _make_synthetic_split(n_rows=150, seed=11)
        X_va, y_va = _make_synthetic_split(n_rows=90, seed=29)

        tuned = tune_model_on_val(
            "LGB",
            X_tr,
            y_tr,
            X_va,
            y_va,
            n_iter_override=2,
            random_state=42,
            log_progress=False,
        )
        self.assertEqual(tuned["n_trials"], 2)
        self.assertIn("best_params", tuned)
        self.assertGreater(tuned["val_metrics_default_0_50"]["pr_auc"], 0.7)

        imp = compute_native_and_group_importance(tuned["pipeline"], COMBINED_CORE_FEATURES)
        self.assertEqual(len(imp["top_20_features"]), 20)
        self.assertAlmostEqual(sum(g["importance_share"] for g in imp["group_contributions"]), 1.0, places=4)

        perm = compute_val_permutation_importance(
            tuned["pipeline"], X_va, y_va, n_repeats=2, max_samples=90, random_state=42
        )
        self.assertEqual(len(perm["top_20_permutation"]), 20)

        # Inject duplicate correlated feature pair check
        X_corr = X_tr.copy()
        X_corr["path_length"] = X_corr["url_length"] * 2.0 + 1.0
        pairs = analyze_correlated_features(X_corr, threshold=0.95)
        self.assertTrue(any({p["feature_a"], p["feature_b"]} == {"url_length", "path_length"} for p in pairs))


if __name__ == "__main__":
    unittest.main()
