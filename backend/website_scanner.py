"""website_scanner.py -- Safe HTTP/HTTPS webpage fetcher & coordinator for PhishGuard AI.

Safely fetches user-supplied URLs using strict SSRF protection (`url_validator`),
enforces connect/read timeouts and streaming response size limits, manually
validates every HTTP redirect destination before following it, rejects executable
and non-HTML responses, and extracts evidence-based HTML features without ever
executing JavaScript.
"""

from __future__ import annotations

import ipaddress
import os
import sys
import time
from typing import Any
from urllib.parse import urljoin, urlparse

import requests

from html_extractor import HTMLExtractionError, _registrable_domain, extract_html_features
from url_validator import URLValidationError, is_blocked_ip, validate_target_url

_SCANNER_ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _SCANNER_ROOT_DIR not in sys.path:
    sys.path.insert(0, _SCANNER_ROOT_DIR)

try:
    from combined_ml.extraction.offline_extractor import extract_content_features_from_html
except Exception:  # pragma: no cover - optional fallback if combined_ml missing
    extract_content_features_from_html = None  # type: ignore[assignment]

CONNECT_TIMEOUT = 5.0
READ_TIMEOUT = 8.0
MAX_RESPONSE_BYTES = 2 * 1024 * 1024  # 2 MB HTML ceiling
MAX_REDIRECTS = 5
_CHUNK_SIZE = 16384

_ALLOWED_HTML_MIME_TYPES = {
    "text/html",
    "application/xhtml+xml",
}

_BLOCKED_CONTENT_PREFIXES = (
    "application/octet-stream",
    "application/x-msdownload",
    "application/x-dosexec",
    "application/x-executable",
    "application/x-sh",
    "application/zip",
    "application/x-zip-compressed",
    "application/x-rar-compressed",
    "application/x-7z-compressed",
    "application/x-tar",
    "application/gzip",
    "application/pdf",
    "application/java-archive",
    "image/",
    "video/",
    "audio/",
    "font/",
)

_BLOCKED_EXTENSIONS = {
    ".exe", ".msi", ".bat", ".cmd", ".com", ".scr", ".pif", ".dll", ".sys",
    ".drv", ".apk", ".ipa", ".dmg", ".pkg", ".deb", ".rpm", ".bin", ".iso",
    ".jar", ".ps1", ".vbs", ".sh", ".elf", ".zip", ".rar", ".7z", ".tar",
    ".gz", ".bz2", ".xz", ".pdf",
}

_SCANNER_HEADERS = {
    "User-Agent": "PhishGuardAI-Scanner/1.0 (+explainable-ml-security-research)",
    "Accept": "text/html,application/xhtml+xml;q=0.9,*/*;q=0.1",
    "Accept-Language": "en-US,en;q=0.8",
}

_REDIRECT_STATUSES = {301, 302, 303, 307, 308}

_ML_SCOPE_NOTE = (
    "HTML indicators are extracted as a separate evidence layer and are NOT passed into "
    "the trained 11-feature UCI Random Forest model."
)


def _has_blocked_extension(url: str) -> str | None:
    path = (urlparse(url).path or "").lower()
    _, ext = os.path.splitext(path)
    if ext in _BLOCKED_EXTENSIONS:
        return ext
    return None


def _verify_socket_peer_ip(response: requests.Response) -> str | None:
    """Re-verify the actual connected socket peer IP against SSRF rules when available."""
    try:
        raw = getattr(response, "raw", None)
        conn = getattr(raw, "_connection", None)
        sock = getattr(conn, "sock", None)
        if sock is None:
            return None
        peer = sock.getpeername()
        if not peer:
            return None
        peer_ip = str(peer[0]).split("%", 1)[0]
        ip_obj = ipaddress.ip_address(peer_ip)
        blocked, reason = is_blocked_ip(ip_obj)
        if blocked:
            return reason or f"Blocked peer IP address ({peer_ip})."
    except Exception:
        return None
    return None


def _base_report(submitted_url: Any) -> dict[str, Any]:
    return {
        "submitted_url": str(submitted_url) if submitted_url is not None else "",
        "normalized_url": None,
        "final_url": None,
        "website_accessible": False,
        "html_extracted": False,
        "inspection_status": "inaccessible",
        "status_message": "",
        "http_status": None,
        "content_type": None,
        "response_bytes": 0,
        "elapsed_ms": 0,
        "page_title": None,
        "meta_description": None,
        "redirects": {
            "count": 0,
            "cross_domain_redirect": False,
            "chain": [],
        },
        "html_features": None,
        "content_features": None,
        "feature_explanations": [],
        "security_indicators": [],
        "indicator_summary": None,
        "scan_error": None,
        "scan_errors": [],
        "ml_scope_note": _ML_SCOPE_NOTE,
    }


def scan_and_extract_website(
    raw_url: str,
    *,
    connect_timeout: float = CONNECT_TIMEOUT,
    read_timeout: float = READ_TIMEOUT,
    max_bytes: int = MAX_RESPONSE_BYTES,
    max_redirects: int = MAX_REDIRECTS,
    session: requests.Session | None = None,
) -> dict[str, Any]:
    """
    Validate a URL, fetch its webpage safely with SSRF & redirect protection,
    and extract structured HTML phishing indicators.
    """
    start_ts = time.perf_counter()
    report = _base_report(raw_url)
    redirect_chain: list[dict[str, Any]] = []
    visited_urls: set[str] = set()

    def _finish(err_msg: str | None = None) -> dict[str, Any]:
        report["elapsed_ms"] = int((time.perf_counter() - start_ts) * 1000)
        report["redirects"]["count"] = len(redirect_chain)
        report["redirects"]["chain"] = redirect_chain
        if err_msg:
            report["scan_error"] = err_msg
            if err_msg not in report["scan_errors"]:
                report["scan_errors"].append(err_msg)
        return report

    # Validate initial target URL
    try:
        initial = validate_target_url(raw_url, resolve_dns=True)
    except URLValidationError as exc:
        report["inspection_status"] = (
            "blocked"
            if exc.code == "ssrf_blocked"
            else ("invalid_url" if exc.code in {"invalid_url", "unsupported_scheme"} else "inaccessible")
        )
        report["status_message"] = exc.message
        return _finish(exc.message)

    current_url = initial["normalized_url"]
    report["normalized_url"] = current_url
    report["final_url"] = current_url

    own_session = session is None
    sess = session or requests.Session()

    try:
        response: requests.Response | None = None

        for hop in range(max_redirects + 1):
            blocked_ext = _has_blocked_extension(current_url)
            if blocked_ext:
                report["inspection_status"] = "unsupported_content"
                report["website_accessible"] = False
                report["status_message"] = (
                    f"Blocked downloadable/binary file extension '{blocked_ext}'. "
                    "Only HTML webpages are inspected."
                )
                return _finish(report["status_message"])

            if current_url in visited_urls:
                report["inspection_status"] = "inaccessible"
                report["status_message"] = "Redirect loop detected while following webpage redirects."
                return _finish(report["status_message"])
            visited_urls.add(current_url)

            # Re-validate destination on every hop before opening any network socket
            if hop > 0:
                try:
                    hop_validated = validate_target_url(current_url, resolve_dns=True)
                    current_url = hop_validated["normalized_url"]
                except URLValidationError as exc:
                    report["inspection_status"] = (
                        "blocked" if exc.code == "ssrf_blocked" else "inaccessible"
                    )
                    report["website_accessible"] = False
                    report["final_url"] = current_url
                    report["status_message"] = f"Redirect blocked: {exc.message}"
                    return _finish(report["status_message"])

            try:
                resp = sess.get(
                    current_url,
                    headers=_SCANNER_HEADERS,
                    timeout=(connect_timeout, read_timeout),
                    allow_redirects=False,
                    stream=True,
                    verify=True,
                )
            except requests.exceptions.Timeout:
                report["inspection_status"] = "inaccessible"
                report["website_accessible"] = False
                report["final_url"] = current_url
                report["status_message"] = (
                    f"Connection timed out after {int(read_timeout)}s while requesting webpage."
                )
                return _finish(report["status_message"])
            except requests.exceptions.SSLError as exc:
                report["inspection_status"] = "inaccessible"
                report["website_accessible"] = False
                report["final_url"] = current_url
                report["status_message"] = f"TLS/SSL handshake failed: {exc}"
                return _finish(report["status_message"])
            except requests.exceptions.RequestException as exc:
                report["inspection_status"] = "inaccessible"
                report["website_accessible"] = False
                report["final_url"] = current_url
                report["status_message"] = f"Website inaccessible: {exc}"
                return _finish(report["status_message"])

            # Verify connected socket peer IP (guards against DNS rebinding)
            peer_err = _verify_socket_peer_ip(resp)
            if peer_err:
                resp.close()
                report["inspection_status"] = "blocked"
                report["website_accessible"] = False
                report["final_url"] = current_url
                report["status_message"] = f"SSRF socket guard blocked connection: {peer_err}"
                return _finish(report["status_message"])

            report["http_status"] = int(resp.status_code)

            if resp.status_code in _REDIRECT_STATUSES and resp.headers.get("Location"):
                raw_location = resp.headers.get("Location", "")
                next_url = urljoin(current_url, raw_location)
                resp.close()

                # Pre-check redirect destination before appending to chain
                try:
                    hop_check = validate_target_url(next_url, resolve_dns=True)
                    validated_next = hop_check["normalized_url"]
                except URLValidationError as exc:
                    redirect_chain.append({
                        "hop": hop + 1,
                        "status_code": int(resp.status_code),
                        "from_url": current_url,
                        "to_url": next_url[:300],
                        "blocked": True,
                        "reason": exc.message,
                    })
                    report["inspection_status"] = (
                        "blocked" if exc.code == "ssrf_blocked" else "inaccessible"
                    )
                    report["website_accessible"] = False
                    report["final_url"] = next_url[:300]
                    report["status_message"] = f"Blocked unsafe redirect destination: {exc.message}"
                    return _finish(report["status_message"])

                redirect_chain.append({
                    "hop": hop + 1,
                    "status_code": int(resp.status_code),
                    "from_url": current_url,
                    "to_url": validated_next,
                    "blocked": False,
                    "reason": None,
                })
                if hop >= max_redirects:
                    report["inspection_status"] = "inaccessible"
                    report["website_accessible"] = False
                    report["final_url"] = validated_next
                    report["status_message"] = f"Exceeded maximum redirect limit ({max_redirects})."
                    return _finish(report["status_message"])

                current_url = validated_next
                continue

            response = resp
            report["final_url"] = current_url
            break

        if response is None:
            report["inspection_status"] = "inaccessible"
            report["status_message"] = "Unable to obtain a final HTTP response."
            return _finish(report["status_message"])

        try:
            report["website_accessible"] = True

            raw_ct = str(response.headers.get("Content-Type") or "").strip()
            mime_type = raw_ct.split(";", 1)[0].strip().lower()
            report["content_type"] = mime_type or None

            if not mime_type or (
                any(mime_type.startswith(p) for p in _BLOCKED_CONTENT_PREFIXES)
                or mime_type not in _ALLOWED_HTML_MIME_TYPES
            ):
                report["inspection_status"] = "unsupported_content"
                report["html_extracted"] = False
                report["status_message"] = (
                    f"Unsupported Content-Type '{mime_type or 'missing'}'. "
                    "Only HTML webpages (text/html or application/xhtml+xml) are extracted."
                )
                return _finish(report["status_message"])

            content_len_hdr = response.headers.get("Content-Length")
            if content_len_hdr:
                try:
                    declared_bytes = int(content_len_hdr)
                    if declared_bytes > max_bytes:
                        report["inspection_status"] = "extraction_failed"
                        report["html_extracted"] = False
                        report["status_message"] = (
                            f"HTML response ({declared_bytes:,} bytes) exceeds maximum limit of "
                            f"{max_bytes:,} bytes."
                        )
                        return _finish(report["status_message"])
                except ValueError:
                    pass

            chunks = bytearray()
            try:
                for chunk in response.iter_content(chunk_size=_CHUNK_SIZE):
                    if not chunk:
                        continue
                    chunks.extend(chunk)
                    if len(chunks) > max_bytes:
                        report["response_bytes"] = len(chunks)
                        report["inspection_status"] = "extraction_failed"
                        report["html_extracted"] = False
                        report["status_message"] = (
                            f"HTML response exceeded maximum streaming limit of {max_bytes:,} bytes."
                        )
                        return _finish(report["status_message"])
            except requests.exceptions.Timeout:
                report["inspection_status"] = "inaccessible"
                report["website_accessible"] = False
                report["html_extracted"] = False
                report["status_message"] = "Timed out while downloading webpage HTML body."
                return _finish(report["status_message"])
            except requests.exceptions.RequestException as exc:
                report["inspection_status"] = "extraction_failed"
                report["html_extracted"] = False
                report["status_message"] = f"Failed while reading webpage stream: {exc}"
                return _finish(report["status_message"])

            report["response_bytes"] = len(chunks)
            if not chunks:
                report["inspection_status"] = "extraction_failed"
                report["html_extracted"] = False
                report["status_message"] = (
                    f"Website responded (HTTP {report['http_status']}) with an empty HTML body."
                )
                return _finish(report["status_message"])

            encoding = response.encoding or getattr(response, "apparent_encoding", None) or "utf-8"
            try:
                html_text = chunks.decode(encoding, errors="replace")
            except (LookupError, UnicodeDecodeError):
                html_text = chunks.decode("utf-8", errors="replace")

            try:
                extracted = extract_html_features(
                    html_text,
                    final_url=current_url,
                    redirect_chain=redirect_chain,
                )
            except HTMLExtractionError as exc:
                report["inspection_status"] = "extraction_failed"
                report["html_extracted"] = False
                report["status_message"] = str(exc)
                return _finish(report["status_message"])

            report["html_extracted"] = True
            report["inspection_status"] = "success"
            report["page_title"] = extracted["page_title"]
            report["meta_description"] = extracted["meta_description"]
            report["html_features"] = extracted["html_features"]
            if extract_content_features_from_html is not None:
                try:
                    reg_dom = _registrable_domain(urlparse(current_url).hostname or "")
                    report["content_features"] = extract_content_features_from_html(
                        html_text,
                        extracted["page_title"],
                        extracted["meta_description"],
                        extracted["html_features"].get("page_info", {}),
                        reg_dom,
                    )
                except Exception:
                    report["content_features"] = None
            report["feature_explanations"] = extracted["feature_explanations"]
            report["security_indicators"] = extracted["security_indicators"]
            report["indicator_summary"] = extracted["indicator_summary"]
            report["redirects"]["cross_domain_redirect"] = bool(
                extracted["html_features"]["security_flags"]["cross_domain_redirect"]
            )
            report["status_message"] = (
                f"Website accessible (HTTP {report['http_status']}); HTML structure extracted safely."
            )
            return _finish(None)
        finally:
            response.close()
    finally:
        if own_session:
            sess.close()
