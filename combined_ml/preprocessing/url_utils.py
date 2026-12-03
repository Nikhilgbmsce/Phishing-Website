"""url_utils.py -- Canonical URL normalization, domain extraction, and deterministic URL/domain ML features.

Follows COMBINED_FEATURE_SCHEMA.md (#1-#20 URL features + #58-#60 lexical domain features).
Never accesses external networks or WHOIS services.
"""

from __future__ import annotations

from collections import Counter
import ipaddress
import math
import os
import re
import sys
from typing import Any
from urllib.parse import parse_qs, urlparse, urlunparse

_HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(_HERE))
_TRAINING_DIR = os.path.join(PROJECT_ROOT, "ml_training")
_BACKEND_DIR = os.path.join(PROJECT_ROOT, "backend")

for p in (_TRAINING_DIR, _BACKEND_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from feature_extractor import SHORTENER_DOMAINS, _is_ip_host  # noqa: E402
from html_extractor import _registrable_domain  # noqa: E402

_HOST_LABEL_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$", re.IGNORECASE)
_SPECIAL_CHARS = set("?=&%_-~")

URL_DOMAIN_FEATURE_NAMES: list[str] = [
    "url_length",
    "hostname_length",
    "path_length",
    "query_length",
    "is_https",
    "has_ip_address",
    "is_shortener",
    "has_at_symbol",
    "double_slash_redirect",
    "hyphen_count_host",
    "subdomain_count",
    "non_standard_port",
    "https_token_in_host",
    "has_userinfo_anomaly",
    "dot_count_url",
    "slash_count_path",
    "query_param_count",
    "digit_ratio_url",
    "special_char_count_url",
    "url_shannon_entropy",
    "tld_length",
    "domain_digit_ratio",
    "domain_shannon_entropy",
]


def shannon_entropy(text: str) -> float:
    """Compute character Shannon entropy (bits/char) safely."""
    if not text:
        return 0.0
    n = len(text)
    counts = Counter(text)
    return float(-sum((c / n) * math.log2(c / n) for c in counts.values() if c > 0))


def normalize_canonical_url(raw_url: str) -> dict[str, Any]:
    """
    Validate and canonically normalize an HTTP/HTTPS URL while preserving meaningful
    paths and query parameters.

    Returns dict with normalized_url, scheme, domain, registrable_domain, port, parsed.
    Raises ValueError on empty, whitespace, unsupported scheme, or malformed host.
    """
    if not isinstance(raw_url, str):
        raise ValueError("URL must be a string.")
    cleaned = raw_url.strip()
    if not cleaned:
        raise ValueError("URL is empty.")
    if any(ch.isspace() or ord(ch) < 32 for ch in cleaned):
        raise ValueError("URL contains whitespace or control characters.")

    parsed = urlparse(cleaned)
    scheme = (parsed.scheme or "").lower()
    if scheme not in {"http", "https"}:
        raise ValueError(f"Unsupported URL scheme '{scheme or 'missing'}'.")

    raw_host = parsed.hostname
    if not raw_host:
        raise ValueError("URL missing hostname.")

    try:
        port_num = parsed.port
    except ValueError as exc:
        raise ValueError("URL contains invalid port.") from exc

    if port_num is not None and not (1 <= port_num <= 65535):
        raise ValueError("URL port outside 1..65535.")

    hostname = raw_host.lower().rstrip(".")
    is_ip = _is_ip_host(hostname)
    if not is_ip:
        try:
            hostname_ascii = hostname.encode("idna").decode("ascii").lower()
        except UnicodeError as exc:
            raise ValueError("Hostname failed IDNA normalization.") from exc
        if hostname_ascii != "localhost" and "." not in hostname_ascii:
            raise ValueError("Hostname must contain a dot or be an IP.")
        labels = hostname_ascii.split(".")
        if any(not _HOST_LABEL_RE.match(lbl) for lbl in labels):
            raise ValueError("Hostname contains invalid characters.")
        normalized_host = hostname_ascii
    else:
        try:
            ip_obj = ipaddress.ip_address(hostname.strip("[]"))
            normalized_host = f"[{ip_obj}]" if isinstance(ip_obj, ipaddress.IPv6Address) else str(ip_obj)
        except ValueError:
            normalized_host = hostname

    default_port = 80 if scheme == "http" else 443
    netloc = normalized_host if (port_num is None or port_num == default_port) else f"{normalized_host}:{port_num}"
    if parsed.username is not None:
        userinfo = parsed.username if parsed.password is None else f"{parsed.username}:{parsed.password}"
        netloc = f"{userinfo}@{netloc}"

    path = parsed.path or "/"
    normalized_url = urlunparse((scheme, netloc, path, parsed.params, parsed.query, ""))
    reg_domain = _registrable_domain(normalized_host.strip("[]")) or normalized_host.strip("[]")

    return {
        "normalized_url": normalized_url,
        "scheme": scheme,
        "domain": normalized_host.strip("[]"),
        "registrable_domain": reg_domain,
        "port": port_num,
        "parsed": urlparse(normalized_url),
    }


def extract_url_and_domain_features(raw_url: str) -> dict[str, Any]:
    """
    Extract the 20 URL features + 3 lexical domain features defined in COMBINED_FEATURE_SCHEMA.md.
    Uses canonical normalization cleanly without network access.
    """
    norm = normalize_canonical_url(raw_url)
    url = norm["normalized_url"]
    parsed = norm["parsed"]
    scheme = norm["scheme"]
    hostname = norm["domain"]
    port_num = norm["port"]

    has_ip = _is_ip_host(hostname)
    bare_host = hostname[4:] if hostname.startswith("www.") else hostname
    is_shortener = bare_host in SHORTENER_DOMAINS or hostname in SHORTENER_DOMAINS

    proto_offset = 7 if scheme == "https" else 6
    has_dbl_slash = url.rfind("//") > proto_offset
    subdomain_count = 0 if has_ip else max(0, bare_host.count(".") - 1)
    non_std_port = int(
        port_num is not None
        and not ((scheme == "http" and port_num == 80) or (scheme == "https" and port_num == 443))
    )
    has_https_token = int("http" in hostname or "https" in hostname)
    has_userinfo_anomaly = int(has_ip or parsed.username is not None or parsed.password is not None)

    path_str = parsed.path or ""
    query_str = parsed.query or ""
    query_param_count = len(parse_qs(query_str, keep_blank_values=True)) if query_str else 0

    url_digits = sum(1 for ch in url if ch.isdigit())
    dom_digits = sum(1 for ch in hostname if ch.isdigit())
    special_count = sum(1 for ch in url if ch in _SPECIAL_CHARS)
    tld_len = 0 if (has_ip or "." not in hostname) else len(hostname.rsplit(".", 1)[-1])

    return {
        "url_length": int(len(url)),
        "hostname_length": int(len(hostname)),
        "path_length": int(len(path_str)),
        "query_length": int(len(query_str)),
        "is_https": int(scheme == "https"),
        "has_ip_address": int(has_ip),
        "is_shortener": int(is_shortener),
        "has_at_symbol": int("@" in url),
        "double_slash_redirect": int(has_dbl_slash),
        "hyphen_count_host": int(hostname.count("-")),
        "subdomain_count": int(subdomain_count),
        "non_standard_port": int(non_std_port),
        "https_token_in_host": int(has_https_token),
        "has_userinfo_anomaly": int(has_userinfo_anomaly),
        "dot_count_url": int(url.count(".")),
        "slash_count_path": int(path_str.count("/")),
        "query_param_count": int(query_param_count),
        "digit_ratio_url": float(round(url_digits / max(1, len(url)), 6)),
        "special_char_count_url": int(special_count),
        "url_shannon_entropy": float(round(shannon_entropy(url), 6)),
        "tld_length": int(tld_len),
        "domain_digit_ratio": float(round(dom_digits / max(1, len(hostname)), 6)),
        "domain_shannon_entropy": float(round(shannon_entropy(hostname), 6)),
    }
