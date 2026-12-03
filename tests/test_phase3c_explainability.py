"""Automated tests for Phase 3C explainability, robustness, reproducibility, and preservation."""

from __future__ import annotations

import json
import os
import sys
import unittest

import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from combined_ml.explainability.phase3c_robustness import (  # noqa: E402
    explain_local_samples,
    run_robustness_scenarios,
)
from combined_ml.explainability.phase3c_shap import (  # noqa: E402
    compute_file_sha256,
    extract_phishing_shap,
    load_frozen_phase3b_bundle,
    predict_phishing_proba,
    summarize_global_shap,
)
from combined_ml.extraction.offline_extractor import COMBINED_CORE_FEATURES  # noqa: E402


def _make_sample_df(n_rows: int = 36, seed: int = 17) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    data = {col: np.abs(rng.normal(loc=5.0, scale=2.0, size=n_rows)) for col in COMBINED_CORE_FEATURES}
    df = pd.DataFrame(data)
    df["html_available"] = 1.0
    df["is_https"] = rng.integers(0, 2, size=n_rows).astype(float)
    df["label"] = np.array([0] * (n_rows // 2) + [1] * (n_rows - n_rows // 2), dtype=int)
    df["sample_id"] = [f"s_{i}" for i in range(n_rows)]
    df["source_dataset"] = ["ariyadasa_2021" if i % 2 == 0 else "compphish_v4" for i in range(n_rows)]
    df["registrable_domain"] = [f"example{i}.com" for i in range(n_rows)]
    # Inject realistic missing HTML on first 3 rows
    df.loc[:2, "html_available"] = 0.0
    df.loc[:2, "total_links"] = np.nan
    df.loc[:2, "visible_text_length"] = np.nan
    return df


class TestPhase3CExplainability(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.bundle = load_frozen_phase3b_bundle(PROJECT_ROOT)

    def test_frozen_model_loading_feature_order_and_class_zero_proba(self) -> None:
        features = self.bundle["features"]
        self.assertEqual(len(features), 55)
        self.assertEqual(features, list(COMBINED_CORE_FEATURES))
        self.assertEqual(self.bundle["threshold"], 0.50)
        self.assertEqual(self.bundle["phish_class_index"], 0)

        clf = self.bundle["pipeline"].named_steps["clf"]
        self.assertEqual(list(clf.classes_), [0, 1])

        df = _make_sample_df(16)
        p0 = predict_phishing_proba(self.bundle["pipeline"], df[features])
        raw_probs = self.bundle["pipeline"].predict_proba(df[features].astype(float))
        np.testing.assert_allclose(p0, raw_probs[:, 0], atol=1e-12)

    def test_shap_dimensions_sign_additivity_missing_values_and_reproducibility(self) -> None:
        features = self.bundle["features"]
        df = _make_sample_df(20)
        X_in = df[features].copy()

        res1 = extract_phishing_shap(self.bundle["pipeline"], X_in, features, verify_additivity=True)
        res2 = extract_phishing_shap(self.bundle["pipeline"], X_in, features, verify_additivity=True)

        sv1 = res1["shap_values_phish"]
        self.assertEqual(sv1.shape, (20, 55))
        self.assertLess(res1["max_prob_reconstruction_error"], 1e-4)
        np.testing.assert_allclose(sv1, res2["shap_values_phish"], atol=1e-12)
        np.testing.assert_allclose(res1["p_phish"], res2["p_phish"], atol=1e-12)

        # Verify positive SHAP sum increases phishing probability relative to baseline expected value
        base_p = 1.0 / (1.0 + np.exp(-res1["expected_value_phish"]))
        for i in range(len(df)):
            if sv1[i].sum() > 0:
                self.assertGreater(res1["p_phish"][i], base_p)
            else:
                self.assertLess(res1["p_phish"][i], base_p)

        g_sum = summarize_global_shap(sv1, features, X_imputed_df=res1["X_imputed_df"])
        self.assertEqual(len(g_sum["top_20_features"]), 20)
        total_share = sum(g["share_of_total"] for g in g_sum["group_contributions"])
        self.assertAlmostEqual(total_share, 1.0, places=4)

    def test_local_explanation_robustness_non_mutation_and_preservation(self) -> None:
        features = self.bundle["features"]
        df = _make_sample_df(40)
        original_nans = int(df["total_links"].isna().sum())

        local_res = explain_local_samples(
            self.bundle["pipeline"], df, features, self.bundle["threshold"], samples_per_quadrant=1
        )
        self.assertGreaterEqual(len(local_res["selected_samples"]), 1)
        for item in local_res["selected_samples"]:
            self.assertEqual(len(item["top_10_contributors"]), 10)
            for c in item["top_10_contributors"]:
                expected_dir = (
                    "increases_phishing_probability"
                    if c["shap_value_phish"] >= 0
                    else "decreases_phishing_probability"
                )
                self.assertEqual(c["direction"], expected_dir)

        rob_rows = run_robustness_scenarios(
            self.bundle["pipeline"], df, features, self.bundle["threshold"], random_state=42
        )
        # Ensure robustness perturbations never mutated df
        self.assertEqual(int(df["total_links"].isna().sum()), original_nans)
        scenario_names = {r["scenario"] for r in rob_rows}
        self.assertIn("realistic_missing_html_100pct", scenario_names)
        self.assertIn("stress_unusual_long_urls", scenario_names)

        # Verify frozen Phase 3B artifacts remain intact on disk
        self.assertEqual(
            compute_file_sha256(self.bundle["paths"]["model_path"]),
            self.bundle["hashes"]["selected_phase3b_candidate.joblib"],
        )
        # Verify Phase 3A & legacy production files still present
        self.assertTrue(os.path.isfile(os.path.join(PROJECT_ROOT, "combined_ml", "results", "phase3a_baseline_results.json")))
        self.assertTrue(os.path.isfile(os.path.join(PROJECT_ROOT, "ml_model", "best_model.pkl")))


if __name__ == "__main__":
    unittest.main()
