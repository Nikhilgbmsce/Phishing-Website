"""Unit tests for Phase 3D fallback model, routing engine, and artifact preservation."""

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

from combined_ml.explainability.phase3c_shap import compute_file_sha256, predict_phishing_proba  # noqa: E402
from combined_ml.extraction.offline_extractor import COMBINED_CORE_FEATURES  # noqa: E402
from combined_ml.inference.live_router import Phase3DLiveRouter, is_meaningful_dom_row  # noqa: E402
from combined_ml.preprocessing.url_utils import URL_DOMAIN_FEATURE_NAMES  # noqa: E402


class TestPhase3DReadiness(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.router = Phase3DLiveRouter.from_project_root(PROJECT_ROOT)
        with open(
            os.path.join(PROJECT_ROOT, "combined_ml", "results", "phase3d", "phase3d_artifact_manifest.json"),
            "r",
            encoding="utf-8",
        ) as fh:
            cls.manifest = json.load(fh)

    def test_fallback_model_loading_feature_order_and_class_zero_proba(self) -> None:
        self.assertGreater(len(self.router.fallback_features), 0)
        self.assertTrue(set(self.router.fallback_features).issubset(set(URL_DOMAIN_FEATURE_NAMES)))
        self.assertEqual(self.router.combined_features, list(COMBINED_CORE_FEATURES))

        clf = self.router.fallback_pipeline.named_steps["clf"]
        self.assertEqual(list(clf.classes_), [0, 1])

        payload = self.router.extract_single_payload("https://secure-login-verify.example.com/auth?id=12", html_text=None)
        df_f = pd.DataFrame([payload])[self.router.fallback_features].astype(float)
        p0 = predict_phishing_proba(self.router.fallback_pipeline, df_f)
        np.testing.assert_allclose(p0, self.router.fallback_pipeline.predict_proba(df_f)[:, 0], atol=1e-12)

    def test_url_only_inference_missing_url_features_and_threshold_application(self) -> None:
        # Case B: no HTML supplied -> must route cleanly to URL-only fallback
        res = self.router.route_single("https://login-update-billing.example.org/signin.php?token=999", html_text=None)
        self.assertEqual(res["routing_case"], "B_missing_html")
        self.assertEqual(res["model_used"], "url_fallback")
        expected_cls = 0 if res["phishing_probability"] >= self.router.fallback_threshold else 1
        self.assertEqual(res["predicted_class"], expected_cls)

        # Missing continuous URL features handled gracefully by training SimpleImputer
        df_nan = pd.DataFrame([self.router.extract_single_payload("https://example.com/about", html_text=None)])
        df_nan.loc[0, "hostname_length"] = np.nan
        df_nan.loc[0, "url_shannon_entropy"] = np.nan
        routed = self.router.predict_batch(df_nan)
        self.assertEqual(routed.iloc[0]["routing_case"], "B_missing_html")
        self.assertTrue(0.0 <= float(routed.iloc[0]["phishing_probability"]) <= 1.0)

    def test_routing_decisions_for_all_three_html_regimes(self) -> None:
        rich_html = """
        <html>
          <head><title>Example Portal Documentation</title><meta name="description" content="Official docs"></head>
          <body>
            <h1>Example Portal</h1>
            <p>Welcome to our verified public documentation hub with many helpful developer guides and resources.</p>
            <a href="/docs">Docs</a><a href="/pricing">Pricing</a><a href="/about">About</a>
            <script>console.log('ready');</script>
          </body>
        </html>
        """
        empty_dom_html = "<html><head><title>App</title></head><body><div id='root'></div></body></html>"

        # Case A: Meaningful HTML -> Combined 55-feature LightGBM
        res_a = self.router.route_single("https://example.com/docs", html_text=rich_html)
        self.assertEqual(res_a["routing_case"], "A_meaningful_html")
        self.assertEqual(res_a["model_used"], "combined_lgb_55")

        # Case B: Missing HTML -> Fallback
        res_b = self.router.route_single("https://example.com/docs", html_text=None)
        self.assertEqual(res_b["routing_case"], "B_missing_html")
        self.assertEqual(res_b["model_used"], "url_fallback")

        # Case C: Empty / Incomplete DOM -> All 3 policy behaviors
        res_c1 = self.router.route_single("https://example.com/", html_text=empty_dom_html, empty_dom_policy="fallback_to_url")
        self.assertEqual(res_c1["routing_case"], "C_empty_incomplete_dom")
        self.assertEqual(res_c1["model_used"], "url_fallback")

        res_c2 = self.router.route_single("https://example.com/", html_text=empty_dom_html, empty_dom_policy="mark_uncertain")
        self.assertEqual(res_c2["routing_case"], "C_empty_incomplete_dom")
        self.assertTrue(bool(res_c2["uncertain"]))
        self.assertEqual(res_c2["status"], "uncertain_incomplete_dom")

        res_c3 = self.router.route_single("https://example.com/", html_text=empty_dom_html, empty_dom_policy="insufficient_page_content")
        self.assertEqual(res_c3["routing_case"], "C_empty_incomplete_dom")
        self.assertEqual(res_c3["status"], "insufficient_page_content")
        self.assertEqual(res_c3["predicted_class"], -1)

        self.assertTrue(is_meaningful_dom_row({"html_available": 1, "total_links": 2, "visible_text_length": 10}))
        self.assertFalse(is_meaningful_dom_row({"html_available": 1, "total_links": 0, "visible_text_length": 5, "total_forms": 0, "total_scripts": 0}))

    def test_preservation_of_all_previous_phase_artifacts(self) -> None:
        # Verify frozen Phase 3B hashes remained identical
        self.assertEqual(
            compute_file_sha256(os.path.join(PROJECT_ROOT, "combined_ml", "models", "phase3b", "selected_phase3b_candidate.joblib")),
            self.manifest["phase3b_hashes_verified_unchanged"]["selected_phase3b_candidate.joblib"],
        )
        self.assertEqual(
            compute_file_sha256(os.path.join(PROJECT_ROOT, "combined_ml", "results", "phase3b", "selected_features.json")),
            self.manifest["phase3b_hashes_verified_unchanged"]["selected_features.json"],
        )
        self.assertEqual(
            compute_file_sha256(os.path.join(PROJECT_ROOT, "combined_ml", "results", "phase3b", "threshold_config.json")),
            self.manifest["phase3b_hashes_verified_unchanged"]["threshold_config.json"],
        )
        # Verify Phase 3A, 3C, and production model files intact
        for rel in (
            "ml_model/best_model.pkl",
            "combined_ml/results/phase3a_baseline_results.json",
            "combined_ml/results/phase3c/global_shap_summary.json",
        ):
            self.assertTrue(os.path.isfile(os.path.join(PROJECT_ROOT, rel)), f"Missing preserved file: {rel}")


if __name__ == "__main__":
    unittest.main()
