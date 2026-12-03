"""Comprehensive unit & integration tests for PhishGuard AI Website HTML Inspection & SSRF."""

from __future__ import annotations

import os
import socket
import sys
import unittest
from unittest.mock import MagicMock, patch

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BACKEND_DIR = os.path.join(ROOT_DIR, "backend")
TRAINING_DIR = os.path.join(ROOT_DIR, "ml_training")

if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)
if TRAINING_DIR not in sys.path:
    sys.path.insert(0, TRAINING_DIR)

import requests  # noqa: E402

import app as flask_app_module  # noqa: E402
from html_extractor import extract_html_features  # noqa: E402
from url_validator import URLValidationError, validate_target_url  # noqa: E402
from website_scanner import MAX_RESPONSE_BYTES, scan_and_extract_website  # noqa: E402


def _make_mock_response(
    *,
    status_code: int = 200,
    headers: dict[str, str] | None = None,
    body: bytes = b"",
    encoding: str = "utf-8",
    peer_ip: str = "93.184.216.34",
) -> MagicMock:
    resp = MagicMock(spec=requests.Response)
    resp.status_code = status_code
    resp.headers = headers or {}
    resp.encoding = encoding
    resp.apparent_encoding = encoding

    sock_mock = MagicMock()
    sock_mock.getpeername.return_value = (peer_ip, 443)
    conn_mock = MagicMock()
    conn_mock.sock = sock_mock
    raw_mock = MagicMock()
    raw_mock._connection = conn_mock
    resp.raw = raw_mock

    def _iter_content(chunk_size: int = 16384):
        for i in range(0, len(body), chunk_size):
            yield body[i : i + chunk_size]

    resp.iter_content.side_effect = _iter_content
    return resp


def _public_getaddrinfo(ip_addr: str = "93.184.216.34"):
    return lambda host, port, type=None: [
        (socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip_addr, port or 80))
    ]


class TestSSRFAndURLValidation(unittest.TestCase):
    def test_blocks_schemes_and_malformed_urls(self):
        for bad_url in [
            "",
            "   ",
            "not-a-url",
            "ftp://example.com/file",
            "file:///etc/passwd",
            "javascript:alert(1)",
            "data:text/html,<script>alert(1)</script>",
            "https://user:pass@example.com/",
        ]:
            with self.assertRaises(URLValidationError, msg=f"Should reject: {bad_url!r}"):
                validate_target_url(bad_url, resolve_dns=False)

    def test_blocks_localhost_private_loopback_metadata_and_obfuscated_ips(self):
        ssrf_targets = [
            "http://localhost:5000/health",
            "http://api.localhost/test",
            "http://internal.service.local/",
            "http://metadata.google.internal/computeMetadata/v1/",
            "http://127.0.0.1:5000/",
            "http://[::1]:5000/",
            "http://0.0.0.0:8000/",
            "http://10.0.0.5/",
            "http://172.16.10.4/",
            "http://192.168.1.1/paypal-login",
            "http://169.254.169.254/latest/meta-data/",
            "http://100.64.0.1/",
            "http://2130706433/",
            "http://0x7f000001/",
            "http://0177.0.0.1/",
        ]
        for url in ssrf_targets:
            with self.assertRaises(URLValidationError) as ctx:
                validate_target_url(url, resolve_dns=False)
            self.assertEqual(ctx.exception.code, "ssrf_blocked", f"Unexpected code for {url}")

    def test_blocks_dns_resolving_to_private_or_metadata_ip(self):
        for private_ip in ("127.0.0.1", "10.0.0.8", "192.168.0.1", "169.254.169.254", "::1"):
            with patch("url_validator.socket.getaddrinfo", side_effect=_public_getaddrinfo(private_ip)):
                with self.assertRaises(URLValidationError) as ctx:
                    validate_target_url("https://rebind-test.example/login", resolve_dns=True)
                self.assertEqual(ctx.exception.code, "ssrf_blocked")

    def test_allows_public_domain_with_public_dns(self):
        with patch("url_validator.socket.getaddrinfo", side_effect=_public_getaddrinfo("93.184.216.34")):
            res = validate_target_url("HTTPS://Example.COM:443/path?a=1#frag", resolve_dns=True)
        self.assertEqual(res["normalized_url"], "https://example.com/path?a=1")
        self.assertEqual(res["resolved_ips"], ["93.184.216.34"])

    def test_nat64_dns64_public_allowed_but_private_blocked(self):
        # 64:ff9b::14cf:4952 embeds public IPv4 20.207.73.82 (should be allowed)
        with patch("url_validator.socket.getaddrinfo", side_effect=_public_getaddrinfo("64:ff9b::14cf:4952")):
            res = validate_target_url("https://github.com", resolve_dns=True)
        self.assertEqual(res["resolved_ips"], ["64:ff9b::14cf:4952"])

        # 64:ff9b::7f00:1 (127.0.0.1) and 64:ff9b::a9fe:a9fe (169.254.169.254) must be blocked
        for blocked_nat64 in ("64:ff9b::7f00:1", "64:ff9b::a9fe:a9fe", "64:ff9b::c0a8:0101"):
            with patch("url_validator.socket.getaddrinfo", side_effect=_public_getaddrinfo(blocked_nat64)):
                with self.assertRaises(URLValidationError) as ctx:
                    validate_target_url("https://nat64-ssrf.example/", resolve_dns=True)
                self.assertEqual(ctx.exception.code, "ssrf_blocked")


class TestHTMLFeatureExtraction(unittest.TestCase):
    def test_legitimate_page_extraction(self):
        html = """
        <!doctype html>
        <html>
          <head>
            <title>Example Portal</title>
            <meta name="description" content="Official public information portal.">
            <script src="/static/app.js"></script>
          </head>
          <body>
            <img src="/logo.png" alt="logo">
            <a href="/about">About</a>
            <a href="https://docs.example.com/help">Docs</a>
            <a href="https://iana.org/domains">IANA</a>
            <button type="button">Learn More</button>
          </body>
        </html>
        """
        data = extract_html_features(html, final_url="https://example.com/")
        feats = data["html_features"]
        self.assertEqual(data["page_title"], "Example Portal")
        self.assertEqual(data["meta_description"], "Official public information portal.")
        self.assertEqual(feats["forms"]["total_forms"], 0)
        self.assertEqual(feats["hyperlinks"]["total_links"], 3)
        self.assertEqual(feats["hyperlinks"]["internal_links"], 2)
        self.assertEqual(feats["hyperlinks"]["external_links"], 1)
        self.assertEqual(feats["scripts"]["total_scripts"], 1)
        self.assertEqual(feats["scripts"]["external_scripts"], 1)
        self.assertEqual(feats["scripts"]["unrelated_domain_scripts"], 0)
        self.assertEqual(feats["page_info"]["image_count"], 1)
        self.assertEqual(feats["page_info"]["button_count"], 1)
        self.assertTrue(len(data["feature_explanations"]) >= 20)

    def test_login_form_external_action_iframes_and_scripts(self):
        html = """
        <html>
          <head>
            <title>Verify Account</title>
            <meta http-equiv="refresh" content="2;url=https://evil-redirect.example/step2">
            <script src="https://cdn1.example.net/a.js"></script>
            <script src="https://cdn2.example.org/b.js"></script>
            <script src="https://cdn3.example.info/c.js"></script>
            <script src="https://cdn4.example.biz/d.js"></script>
            <script>var x = 1;</script>
          </head>
          <body>
            <form action="https://attacker-collect.example/steal" method="POST">
              <input type="email" name="email">
              <input type="text" name="user">
              <input type="password" name="pw">
              <input type="hidden" name="token" value="abc">
              <button type="submit">Sign In</button>
            </form>
            <form action="">
              <input type="text" name="q">
            </form>
            <iframe src="https://tracker.example/frame" width="0" height="0"></iframe>
            <iframe src="about:blank" style="display:none"></iframe>
            <a href="#">Blank 1</a>
            <a href="javascript:void(0)">JS Link</a>
          </body>
        </html>
        """
        data = extract_html_features(html, final_url="https://login-portal.example/auth")
        feats = data["html_features"]
        self.assertEqual(feats["forms"]["total_forms"], 2)
        self.assertEqual(feats["forms"]["password_fields"], 1)
        self.assertEqual(feats["forms"]["email_fields"], 1)
        self.assertEqual(feats["forms"]["text_fields"], 2)
        self.assertEqual(feats["forms"]["hidden_fields"], 1)
        self.assertEqual(feats["forms"]["external_form_actions"], 1)
        self.assertEqual(feats["forms"]["empty_form_actions"], 1)
        self.assertEqual(feats["forms"]["suspicious_form_actions"], 1)
        self.assertEqual(feats["iframes"]["total_iframes"], 2)
        self.assertEqual(feats["iframes"]["external_iframes"], 1)
        self.assertEqual(feats["iframes"]["suspicious_iframes"], 2)
        self.assertEqual(feats["scripts"]["total_scripts"], 5)
        self.assertEqual(feats["scripts"]["external_scripts"], 4)
        self.assertEqual(feats["scripts"]["inline_scripts"], 1)
        self.assertEqual(feats["scripts"]["unrelated_domain_scripts"], 4)
        self.assertEqual(feats["hyperlinks"]["empty_links"], 1)
        self.assertEqual(feats["hyperlinks"]["suspicious_links"], 1)
        self.assertTrue(feats["security_flags"]["meta_refresh_redirect"])
        self.assertTrue(feats["security_flags"]["has_password_form"])
        self.assertTrue(feats["security_flags"]["suspicious_external_form_submission"])
        ind_ids = {i["id"] for i in data["security_indicators"]}
        self.assertIn("password_form", ind_ids)
        self.assertIn("external_form_submission", ind_ids)
        self.assertIn("iframes_present", ind_ids)
        self.assertIn("suspicious_redirect", ind_ids)

    def test_malformed_html_handled_gracefully(self):
        malformed = (
            "<HTML><head><TITLE>Broken <b>Title</head>"
            "<body><FORM action=/ok><input type=PASSWORD>"
            "<iframe src=https://x.example><div>unclosed"
        )
        data = extract_html_features(malformed, final_url="http://http-only.example/test")
        self.assertEqual(data["page_title"], "Broken Title")
        self.assertEqual(data["html_features"]["forms"]["total_forms"], 1)
        self.assertEqual(data["html_features"]["forms"]["password_fields"], 1)
        self.assertEqual(data["html_features"]["iframes"]["total_iframes"], 1)


class TestWebsiteScannerEdgeCases(unittest.TestCase):
    def test_safe_redirect_then_html_extraction(self):
        redir_resp = _make_mock_response(
            status_code=302,
            headers={"Location": "https://www.example.com/welcome"},
        )
        final_resp = _make_mock_response(
            status_code=200,
            headers={"Content-Type": "text/html; charset=utf-8"},
            body=b"<html><head><title>Welcome Example</title></head><body><a href='/home'>Home</a></body></html>",
        )
        mock_session = MagicMock(spec=requests.Session)
        mock_session.get.side_effect = [redir_resp, final_resp]

        with patch("url_validator.socket.getaddrinfo", side_effect=_public_getaddrinfo("93.184.216.34")):
            report = scan_and_extract_website("http://example.com", session=mock_session)

        self.assertTrue(report["website_accessible"])
        self.assertTrue(report["html_extracted"])
        self.assertEqual(report["inspection_status"], "success")
        self.assertEqual(report["http_status"], 200)
        self.assertEqual(report["redirects"]["count"], 1)
        self.assertEqual(report["final_url"], "https://www.example.com/welcome")
        self.assertEqual(report["page_title"], "Welcome Example")

    def test_redirect_to_private_ip_is_blocked(self):
        redir_resp = _make_mock_response(
            status_code=302,
            headers={"Location": "http://127.0.0.1:5000/internal"},
        )
        mock_session = MagicMock(spec=requests.Session)
        mock_session.get.return_value = redir_resp

        with patch("url_validator.socket.getaddrinfo", side_effect=_public_getaddrinfo("93.184.216.34")):
            report = scan_and_extract_website("https://public.example/jump", session=mock_session)

        self.assertFalse(report["website_accessible"])
        self.assertFalse(report["html_extracted"])
        self.assertEqual(report["inspection_status"], "blocked")
        self.assertEqual(report["redirects"]["count"], 1)
        self.assertTrue(report["redirects"]["chain"][0]["blocked"])
        self.assertEqual(mock_session.get.call_count, 1)

    def test_non_html_content_and_executable_urls_rejected(self):
        pdf_resp = _make_mock_response(
            status_code=200,
            headers={"Content-Type": "application/pdf"},
            body=b"%PDF-1.4 binary",
        )
        mock_session = MagicMock(spec=requests.Session)
        mock_session.get.return_value = pdf_resp

        with patch("url_validator.socket.getaddrinfo", side_effect=_public_getaddrinfo("93.184.216.34")):
            pdf_report = scan_and_extract_website("https://public.example/doc", session=mock_session)
            exe_report = scan_and_extract_website("https://public.example/installer.exe", session=mock_session)

        self.assertEqual(pdf_report["inspection_status"], "unsupported_content")
        self.assertFalse(pdf_report["html_extracted"])
        self.assertTrue(pdf_report["website_accessible"])
        self.assertEqual(exe_report["inspection_status"], "unsupported_content")
        self.assertFalse(exe_report["html_extracted"])

    def test_timeout_and_inaccessible_and_oversized(self):
        mock_session = MagicMock(spec=requests.Session)
        mock_session.get.side_effect = requests.exceptions.ReadTimeout("timed out")
        with patch("url_validator.socket.getaddrinfo", side_effect=_public_getaddrinfo("93.184.216.34")):
            timeout_report = scan_and_extract_website("https://slow.example/", session=mock_session)
        self.assertFalse(timeout_report["website_accessible"])
        self.assertEqual(timeout_report["inspection_status"], "inaccessible")

        with patch(
            "url_validator.socket.getaddrinfo",
            side_effect=socket.gaierror(-2, "Name or service not known"),
        ):
            dns_report = scan_and_extract_website("https://nonexistent.invalid/", session=mock_session)
        self.assertFalse(dns_report["website_accessible"])
        self.assertEqual(dns_report["inspection_status"], "inaccessible")

        big_body = b"<html><body>" + (b"A" * 2048) + b"</body></html>"
        oversized_resp = _make_mock_response(
            status_code=200,
            headers={"Content-Type": "text/html"},
            body=big_body,
        )
        mock_session2 = MagicMock(spec=requests.Session)
        mock_session2.get.return_value = oversized_resp
        with patch("url_validator.socket.getaddrinfo", side_effect=_public_getaddrinfo("93.184.216.34")):
            big_report = scan_and_extract_website(
                "https://huge.example/",
                max_bytes=512,
                session=mock_session2,
            )
        self.assertTrue(big_report["website_accessible"])
        self.assertFalse(big_report["html_extracted"])
        self.assertEqual(big_report["inspection_status"], "extraction_failed")
        self.assertGreater(MAX_RESPONSE_BYTES, 0)


class TestFlaskAPIIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = flask_app_module.app.test_client()

    def test_health_and_models_preserved(self):
        health = self.client.get("/health")
        self.assertEqual(health.status_code, 200)
        h_json = health.get_json()
        self.assertEqual(h_json["status"], "ok")
        self.assertTrue(h_json["html_inspection_ready"])
        self.assertTrue(h_json["shap_ready"])
        self.assertEqual(h_json["models_loaded"], 8)
        self.assertTrue(h_json["router_ready"])
        self.assertEqual(h_json["combined_feature_count"], 55)
        self.assertEqual(h_json["fallback_feature_count"], 23)

        models = self.client.get("/models")
        self.assertEqual(models.status_code, 200)
        m_json = models.get_json()
        self.assertEqual(len(m_json["models"]), 8)

    def test_predict_and_include_html_do_not_alter_ml_model_legacy_rollback(self):
        with patch.dict(os.environ, {"PHISHGUARD_PIPELINE_MODE": "url11"}):
            resp_plain = self.client.post("/predict", json={"url": "http://192.168.1.1/paypal-login"})
            self.assertEqual(resp_plain.status_code, 200)
            plain_json = resp_plain.get_json()
            self.assertEqual(len(plain_json["model_votes"]), 8)
            self.assertEqual(len(plain_json["shap_values"]), 11)

            resp_combined = self.client.post(
                "/predict",
                json={"url": "http://192.168.1.1/paypal-login", "include_html": True},
            )
            self.assertEqual(resp_combined.status_code, 200)
            comb_json = resp_combined.get_json()
            self.assertAlmostEqual(
                comb_json["phishing_probability"],
                plain_json["phishing_probability"],
                places=6,
            )
            self.assertEqual(comb_json["website_analysis"]["inspection_status"], "blocked")
            self.assertFalse(comb_json["website_analysis"]["website_accessible"])

    def test_analyze_website_endpoint_validation_and_ssrf(self):
        bad = self.client.post("/analyze-website", json={})
        self.assertEqual(bad.status_code, 400)

        ssrf = self.client.post("/analyze-website", json={"url": "http://127.0.0.1:5000"})
        self.assertEqual(ssrf.status_code, 200)
        s_json = ssrf.get_json()
        self.assertEqual(s_json["inspection_status"], "blocked")
        self.assertFalse(s_json["website_accessible"])
        self.assertIsNone(s_json["html_features"])

        invalid = self.client.post("/analyze-website", json={"url": "not-a-valid-url"})
        self.assertEqual(invalid.status_code, 200)
        self.assertEqual(invalid.get_json()["inspection_status"], "invalid_url")


if __name__ == "__main__":
    unittest.main(verbosity=2)
