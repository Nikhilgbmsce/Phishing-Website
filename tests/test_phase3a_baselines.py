"""Unit & leakage tests for Phase 3A baseline preprocessing, imbalance weighting & evaluation."""

from __future__ import annotations

import os
import sys
import unittest

import numpy as np
import pandas as pd

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from combined_ml.extraction.offline_extractor import COMBINED_CORE_FEATURES  # noqa: E402
from combined_ml.training.baseline_preprocess import (  # noqa: E402
    FEATURE_GROUPS,
    prepare_feature_matrix,
    verify_domain_disjoint_splits,
)
from combined_ml.training.baseline_trainer import (  # noqa: E402
    compute_xgb_scale_pos_weight,
    evaluate_phishing_classifier,
    get_baseline_model_specs,
    train_and_evaluate_spec,
)


class TestPhase3ABaselines(unittest.TestCase):
    def _make_sample_df(self, domains: list[str], labels: list[int]) -> pd.DataFrame:
        rng = np.random.default_rng(7)
        rows = []
        for idx, (dom, lbl) in enumerate(zip(domains, labels)):
            row = {
                "sample_id": f"id_{idx}",
                "url": f"https://{dom}/p",
                "domain": dom,
                "registrable_domain": dom,
                "collection_timestamp": "2024-01-01T00:00:00Z",
                "source_dataset": "compphish_v4" if idx % 2 == 0 else "ariyadasa_2021",
                "label": lbl,
                "label_provenance": "test",
                "html_status": "available" if idx != 0 else "missing",
                "html_bytes": 1000 if idx != 0 else 0,
                "html_sha256": f"hash_{idx}",
            }
            for f in COMBINED_CORE_FEATURES:
                if f == "html_available":
                    row[f] = 0.0 if idx == 0 else 1.0
                elif idx == 0 and f not in FEATURE_GROUPS["A_url_only"] and f not in ("tld_length", "domain_digit_ratio", "domain_shannon_entropy"):
                    row[f] = np.nan
                else:
                    base = 5.0 if lbl == 0 else 1.0
                    row[f] = float(base + rng.uniform(0.0, 1.0))
            rows.append(row)
        return pd.DataFrame(rows)

    def test_metadata_excluded_and_domain_leakage_caught(self):
        tr = self._make_sample_df(["a.com", "b.com", "c.com", "d.com"], [0, 0, 1, 1])
        va_clean = self._make_sample_df(["e.com", "f.com"], [0, 1])
        va_leaky = self._make_sample_df(["b.com", "f.com"], [0, 1])

        verify_domain_disjoint_splits(tr, va_clean, None)
        with self.assertRaises(AssertionError):
            verify_domain_disjoint_splits(tr, va_leaky, None)

        with self.assertRaises(ValueError):
            prepare_feature_matrix(tr, ["source_dataset", "url_length"])

        X_tr, y_tr = prepare_feature_matrix(tr, COMBINED_CORE_FEATURES)
        self.assertEqual(X_tr.shape, (4, 55))
        self.assertNotIn("source_dataset", X_tr.columns)
        self.assertEqual(list(y_tr), [0, 0, 1, 1])

    def test_xgb_scale_pos_weight_and_phishing_recall_class_zero(self):
        # 2 phishing (0), 8 legitimate (1) -> scale_pos_weight = 2 / 8 = 0.25
        y = np.array([0, 0, 1, 1, 1, 1, 1, 1, 1, 1])
        self.assertAlmostEqual(compute_xgb_scale_pos_weight(y), 0.25)

        tr = self._make_sample_df([f"tr{i}.example" for i in range(16)], [0] * 4 + [1] * 12)
        va = self._make_sample_df([f"va{i}.example" for i in range(8)], [0] * 2 + [1] * 6)
        X_tr, y_tr = prepare_feature_matrix(tr, COMBINED_CORE_FEATURES)
        X_va, y_va = prepare_feature_matrix(va, COMBINED_CORE_FEATURES)

        lr_spec = [s for s in get_baseline_model_specs(y_tr) if s["short"] == "LR"][0]
        res = train_and_evaluate_spec(lr_spec, X_tr, y_tr, X_va, y_va)
        vm = res["val_metrics"]
        self.assertEqual(vm["samples"], 8)
        self.assertIn("phishing_recall", vm)
        self.assertIn("fpr", vm)
        self.assertIn("pr_auc", vm)
        cm = vm["confusion_matrix_phish_pos"]
        self.assertEqual(cm["tp_phish_caught"] + cm["fn_phish_missed"], 2)
        self.assertEqual(cm["tn_legit_correct"] + cm["fp_legit_flagged_phish"], 6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
