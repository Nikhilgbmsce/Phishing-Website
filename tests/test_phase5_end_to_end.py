"""Phase 5 End-to-End Test Suite for PhishGuard AI.

Tests all 8 Section 2 scenarios (A-H) through Flask endpoints + website_scanner + html_extractor
+ ProductionInferenceRouter using a controlled local HTTP server and mocked SSRF-safe socket/DNS
hooks (zero requests to external/suspicious live websites, zero weakening of SSRF rules).
Also verifies React/API schema parity (55f/23f/11f), Dashboard non-mixing of combined vs legacy
metrics, sequential scan state isolation, and responsive/CSS guard invariants.
"""

from __future__ import annotations

import http.server
import json
import os
import re
import socket
import sys
import threading
import time
import unittest
from unittest.mock import MagicMock, patch

import requests

_HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(_HERE)
BACKEND_DIR = os.path.join(PROJECT_ROOT, "backend")
ML_TRAINING_DIR = os.path.join(PROJECT_ROOT, "ml_training")
FRONTEND_SRC = os.path.join(PROJECT_ROOT, "frontend-react", "src")

for _p in (PROJECT_ROOT, BACKEND_DIR, ML_TRAINING_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import app as flask_app_module  # noqa: E402
from combined_ml.extraction.offline_extractor import COMBINED_CORE_FEATURES  # noqa: E402
from combined_ml.preprocessing.url_utils import URL_DOMAIN_FEATURE_NAMES  # noqa: E402
from feature_extractor import URL_FEATURE_NAMES  # noqa: E402
from website_scanner import scan_and_extract_website  # noqa: E402


MEANINGFUL_HTML = b"""<!DOCTYPE html>
<html>
<head>
  <title>Example Cloud Docs - Trusted Developer Portal</title>
  <meta name="description" content="Official developer documentation for Example Cloud."/>
</head>
<body>
  <header>
    <nav>
      <a href="/docs">Documentation</a>
      <a href="/guides">Guides</a>
      <a href="/pricing">Pricing</a>
      <a href="/support">Support</a>
    </nav>
  </header>
  <main>
    <h1>Welcome to Example Cloud Documentation</h1>
    <p>Build reliable API integrations with typed SDKs, webhook guides, and authentication tutorials.</p>
    <button type="button">Get Started</button>
    <img src="/assets/diagram.png" alt="Architecture"/>
  </main>
  <script src="/assets/bundle.js"></script>
</body>
</html>"""

INCOMPLETE_SPA_HTML = b"""<!DOCTYPE html>
<html><head><title>App Shell</title></head><body><div id="root"></div></body></html>"""


class _ControlledHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, format, *args):  # silence test HTTP server access logs
        return

    def do_GET(self):
        if self.path.startswith("/meaningful"):
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(MEANINGFUL_HTML)))
            self.end_headers()
            self.wfile.write(MEANINGFUL_HTML)
        elif self.path.startswith("/empty"):
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", "0")
            self.end_headers()
        elif self.path.startswith("/incomplete"):
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(INCOMPLETE_SPA_HTML)))
            self.end_headers()
            self.wfile.write(INCOMPLETE_SPA_HTML)
        elif self.path.startswith("/binary"):
            payload = b"%PDF-1.6\nMock PDF payload"
            self.send_response(200)
            self.send_header("Content-Type", "application/pdf")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
        elif self.path.startswith("/error403"):
            self.send_response(403)
            self.send_header("Content-Type", "text/html")
            self.end_headers()
            self.wfile.write(b"<html><body>Forbidden</body></html>")
        else:
            self.send_response(404)
            self.end_headers()


def _public_dns_stub(_host, port, *args, **kwargs):
    return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", int(port or 80)))]


class TestPhase5EndToEnd(unittest.TestCase):
    server: http.server.ThreadingHTTPServer
    server_thread: threading.Thread
    port: int

    @classmethod
    def setUpClass(cls):
        cls.client = flask_app_module.app.test_client()
        cls.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _ControlledHandler)
        cls.port = cls.server.server_address[1]
        cls.server_thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.server_thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def _scan_via_local_controlled_server(self, fake_public_url: str, local_path: str) -> dict:
        """
        Execute real website_scanner + html_extractor + content extractor against
        local HTTPServer response while keeping production url_validator active on real IP checks.
        """
        local_url = f"http://127.0.0.1:{self.port}{local_path}"
        with requests.get(local_url, stream=True, timeout=5) as real_resp:
            mock_session = MagicMock()
            mock_session.get.return_value = real_resp
            with patch("url_validator.socket.getaddrinfo", side_effect=_public_dns_stub):
                return scan_and_extract_website(fake_public_url, session=mock_session)

    def test_scenario_a_meaningful_html_combined_55f(self):
        url = "https://example.org/meaningful/docs"
        report = self._scan_via_local_controlled_server(url, "/meaningful")
        self.assertTrue(report["html_extracted"])
        self.assertEqual(report["inspection_status"], "success")
        self.assertIsNotNone(report["content_features"])

        with patch.object(flask_app_module, "scan_and_extract_website", return_value=report):
            resp = self.client.post("/predict", json={"url": url, "include_html": True})
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertEqual(data["analysis_mode"], "combined_url_html")
        self.assertEqual(data["feature_count"], 55)
        self.assertEqual(data["threshold"], 0.50)
        self.assertEqual(data["predicted_class"], 1)
        self.assertEqual(data["predicted_label"], "Legitimate")
        self.assertFalse(data["uncertain_incomplete_dom"])
        self.assertAlmostEqual(data["phishing_probability"] + data["legitimate_probability"], 100.0, delta=0.05)
        self.assertEqual(data["shap_explanation_status"], "success")

    def test_scenario_b_html_fetch_failure_403_uses_fallback_23f(self):
        url = "https://example.org/error403"
        report = self._scan_via_local_controlled_server(url, "/error403")
        self.assertEqual(report["http_status"], 403)

        with patch.object(flask_app_module, "scan_and_extract_website", return_value=report):
            resp = self.client.post("/predict", json={"url": url})
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertEqual(data["analysis_mode"], "url_only_fallback")
        self.assertEqual(data["feature_count"], 23)
        self.assertEqual(data["threshold"], 0.65)
        self.assertFalse(data["html_available"])

    def test_scenario_c_empty_html_body_routes_to_fallback(self):
        url = "https://example.org/empty"
        report = self._scan_via_local_controlled_server(url, "/empty")
        self.assertFalse(report["html_extracted"])
        self.assertEqual(report["inspection_status"], "extraction_failed")

        with patch.object(flask_app_module, "scan_and_extract_website", return_value=report):
            resp = self.client.post("/predict", json={"url": url})
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertEqual(data["analysis_mode"], "url_only_fallback")
        self.assertEqual(data["feature_count"], 23)
        self.assertEqual(data["threshold"], 0.65)
        self.assertFalse(data["html_available"])

    def test_scenario_d_incomplete_dom_spa_flags_uncertainty(self):
        url = "https://example.org/incomplete/app"
        report = self._scan_via_local_controlled_server(url, "/incomplete")
        self.assertTrue(report["html_extracted"])
        self.assertEqual(report["inspection_status"], "success")

        with patch.object(flask_app_module, "scan_and_extract_website", return_value=report):
            resp = self.client.post("/predict", json={"url": url})
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertEqual(data["analysis_mode"], "incomplete_dom_fallback")
        self.assertEqual(data["feature_count"], 23)
        self.assertEqual(data["threshold"], 0.65)
        self.assertTrue(data["html_available"])
        self.assertTrue(data["uncertain_incomplete_dom"])
        self.assertEqual(data["uncertainty_status"], "uncertain_incomplete_dom")
        self.assertEqual(data["predicted_class"], 1)

    def test_scenario_e_invalid_url_returns_400(self):
        for bad in ("", "not-a-url", "ftp://files.example.org/a.zip", "https://bad host.com"):
            resp = self.client.post("/predict", json={"url": bad})
            self.assertEqual(resp.status_code, 400)
            self.assertIn("error", resp.get_json())

    def test_scenario_f_unsupported_mime_pdf_routes_to_fallback(self):
        url = "https://example.org/binary/doc"
        report = self._scan_via_local_controlled_server(url, "/binary")
        self.assertFalse(report["html_extracted"])
        self.assertEqual(report["inspection_status"], "unsupported_content")

        with patch.object(flask_app_module, "scan_and_extract_website", return_value=report):
            resp = self.client.post("/predict", json={"url": url})
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertEqual(data["analysis_mode"], "url_only_fallback")
        self.assertEqual(data["feature_count"], 23)
        self.assertEqual(data["html_inspection_evidence"]["inspection_status"], "unsupported_content")

    def test_scenario_g_http_timeout_routes_to_fallback(self):
        mock_sess = MagicMock()
        mock_sess.get.side_effect = requests.exceptions.Timeout("Read timed out")
        with patch("url_validator.socket.getaddrinfo", side_effect=_public_dns_stub):
            report = scan_and_extract_website("https://slow-site.example/", session=mock_sess)
        self.assertEqual(report["inspection_status"], "inaccessible")
        self.assertIn("timed out", report["status_message"].lower())
        self.assertFalse(report["html_extracted"])

        with patch.object(flask_app_module, "scan_and_extract_website", return_value=report):
            resp = self.client.post("/predict", json={"url": "https://slow-site.example/"})
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertEqual(data["analysis_mode"], "url_only_fallback")
        self.assertEqual(data["feature_count"], 23)
        self.assertFalse(data["html_available"])

    def test_scenario_h_blocked_private_and_localhost_destinations_real_ssrf(self):
        # Exercises genuine SSRF guard (no DNS stub) against live loopback/private targets
        for target in ("http://127.0.0.1:5000/health", f"http://127.0.0.1:{self.port}/meaningful", "http://192.168.0.10/"):
            resp = self.client.post("/predict", json={"url": target})
            self.assertEqual(resp.status_code, 200)
            data = resp.get_json()
            self.assertEqual(data["analysis_mode"], "url_only_fallback")
            self.assertFalse(data["html_available"])
            self.assertEqual(data["html_inspection_evidence"]["inspection_status"], "blocked")

    def test_models_dashboard_non_mixing_and_react_api_contract(self):
        m_resp = self.client.get("/models")
        self.assertEqual(m_resp.status_code, 200)
        m = m_resp.get_json()

        self.assertEqual(m["combined_dataset"]["total_samples"], 62976)
        self.assertEqual(m["combined_dataset"]["train_samples"], 44076)
        self.assertEqual(m["combined_dataset"]["val_samples"], 9455)
        self.assertEqual(m["combined_dataset"]["test_samples"], 9445)
        self.assertEqual(m["legacy_uci"]["dataset_samples"], 11055)
        self.assertEqual(m["legacy_uci"]["train_samples"], 8844)
        self.assertEqual(m["legacy_uci"]["test_samples"], 2211)

        prod = {p["role"]: p for p in m["production_models"]}
        self.assertEqual(prod["primary_combined"]["feature_count"], 55)
        self.assertAlmostEqual(prod["primary_combined"]["accuracy"], 0.9546, places=4)
        self.assertAlmostEqual(prod["primary_combined"]["pr_auc"], 0.9656, places=4)
        self.assertEqual(prod["url_only_fallback"]["feature_count"], 23)
        self.assertAlmostEqual(prod["url_only_fallback"]["accuracy"], 0.8831, places=4)
        self.assertAlmostEqual(prod["url_only_fallback"]["pr_auc"], 0.8341, places=4)

        # Ensure PredictionContext validation bounds & sequential state consistency
        ctx_path = os.path.join(FRONTEND_SRC, "context", "PredictionContext.jsx")
        with open(ctx_path, "r", encoding="utf-8") as fh:
            ctx_src = fh.read()
        self.assertIn("pPhish > 100", ctx_src)
        self.assertIn("setLatestResult(null)", ctx_src)

    def test_react_feature_explorer_parity_with_python_schemas(self):
        comb_js_path = os.path.join(FRONTEND_SRC, "data", "combinedFeatures.js")
        with open(comb_js_path, "r", encoding="utf-8") as fh:
            comb_src = fh.read()

        names = re.findall(r"name:\s*'([a-z0-9_]+)'", comb_src)
        self.assertEqual(len(names), 55)
        self.assertEqual(set(names), set(COMBINED_CORE_FEATURES))

        fallback_names = re.findall(r"name:\s*'([a-z0-9_]+)',\s*category:\s*'[^']+',\s*inFallback:\s*true", comb_src)
        self.assertEqual(fallback_names, list(URL_DOMAIN_FEATURE_NAMES))
        self.assertEqual(len(URL_FEATURE_NAMES), 11)

    def test_responsive_css_breakpoints_cover_all_required_viewports(self):
        with open(os.path.join(FRONTEND_SRC, "styles", "global.css"), encoding="utf-8") as fh:
            global_css = fh.read()
        with open(os.path.join(FRONTEND_SRC, "styles", "phase2.css"), encoding="utf-8") as fh:
            phase2_css = fh.read()
        with open(os.path.join(FRONTEND_SRC, "styles", "phase3.css"), encoding="utf-8") as fh:
            phase3_css = fh.read()

        self.assertIn("overflow-x: hidden", global_css)
        self.assertIn("@media (max-width: 1040px)", global_css)
        self.assertIn("@media (max-width: 900px)", global_css)
        self.assertIn("@media (max-width: 680px)", global_css)
        self.assertIn("@media (max-width: 980px)", phase2_css)
        self.assertIn("@media (max-width: 640px)", phase2_css)
        self.assertIn("@media (max-width: 680px)", phase3_css)
        self.assertIn("overflow-wrap: anywhere", phase2_css)

    def test_router_inference_latency_budget(self):
        url = "https://example.org/meaningful"
        report = self._scan_via_local_controlled_server(url, "/meaningful")
        # Warm up imputer/SHAP once, then measure steady-state single-request router latency
        _ = flask_app_module.inference_router.predict(url, report)
        t0 = time.perf_counter()
        res = flask_app_module.inference_router.predict(url, report)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.assertEqual(res["analysis_mode"], "combined_url_html")
        self.assertLess(elapsed_ms, 1000.0, f"Warm router prediction + SHAP exceeded 1s: {elapsed_ms:.1f}ms")

    def test_phase6_homepage_routes_and_payload_size_guard(self):
        with open(os.path.join(FRONTEND_SRC, "pages", "HomePage.jsx"), encoding="utf-8") as fh:
            home_src = fh.read()
        self.assertNotIn("11 deterministic URL features", home_src)
        self.assertNotIn("without fragile external webpage scraping", home_src)
        self.assertIn("55-feature Combined LightGBM", home_src)
        self.assertIn("23-feature URL-Only Fallback LightGBM", home_src)

        with open(os.path.join(FRONTEND_SRC, "App.jsx"), encoding="utf-8") as fh:
            app_src = fh.read()
        with open(os.path.join(FRONTEND_SRC, "components", "Navbar.jsx"), encoding="utf-8") as fh:
            nav_src = fh.read()
        for route in ("/", "/analyzer", "/dashboard", "/explainability", "/features"):
            self.assertIn(f'"{route}"' if f'"{route}"' in app_src else f"'{route}'", app_src)
            self.assertIn(f"'{route}'", nav_src)

        self.assertEqual(flask_app_module.app.config.get("MAX_CONTENT_LENGTH"), 1024 * 1024)


if __name__ == "__main__":
    unittest.main(verbosity=2)
