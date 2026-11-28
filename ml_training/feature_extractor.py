"""
feature_extractor.py -- Shared UCI 11-feature URL schema, validation, and extraction.

Implements Option B: a dedicated URL-only feature pipeline trained and served
exclusively on the 11 UCI Phishing Websites features that can be deterministically
and reliably extracted from an HTTP/HTTPS URL string without external APIs or live
HTML scraping.

Encodings strictly match the UCI dataset:
  -1 = Phishing indicator
   0 = Suspicious (used only for URL_Length and having_Sub_Domain where 0 exists in UCI)
   1 = Legitimate
"""

from __future__ import annotations

import ipaddress
import re
from urllib.parse import urlparse

import numpy as np

from data_loader import FEATURE_NAMES

# Exact 11 URL-extractable UCI features in training column order.
URL_FEATURE_NAMES = [
    "having_IP_Address",
    "URL_Length",
    "Shortining_Service",
    "having_At_Symbol",
    "double_slash_redirecting",
    "Prefix_Suffix",
    "having_Sub_Domain",
    "SSLfinal_State",
    "port",
    "HTTPS_token",
    "Abnormal_URL",
]

UNAVAILABLE_UCI_FEATURES = [f for f in FEATURE_NAMES if f not in URL_FEATURE_NAMES]

SHORTENER_DOMAINS = {
    "bit.ly", "tinyurl.com", "goo.gl", "t.co", "ow.ly", "is.gd",
    "buff.ly", "adf.ly", "cutt.ly", "rb.gy", "tiny.cc", "shorte.st",
    "bit.do", "tr.im", "shorturl.at", "v.gd", "cli.gs", "su.pr",
}

FEATURE_DESCRIPTIONS = {
    "having_IP_Address": "URL hostname is an IPv4/IPv6/hex IP (-1) vs domain name (1)",
    "URL_Length": "URL length (<54 -> 1, 54..75 -> 0, >75 -> -1)",
    "Shortining_Service": "Hostname matches known URL shortening service (-1) vs direct domain (1)",
    "having_At_Symbol": "URL contains '@' symbol (-1) vs absent (1)",
    "double_slash_redirecting": "URL path contains '//' redirect after scheme (-1) vs absent (1)",
    "Prefix_Suffix": "Hostname contains '-' separator (-1) vs absent (1)",
    "having_Sub_Domain": "Domain dot count excluding www. (<=1 -> 1, 2 -> 0, >=3 -> -1)",
    "SSLfinal_State": "URL scheme is http (-1) vs https (1)",
    "port": "Explicit non-standard port (-1) vs standard/default port (1)",
    "HTTPS_token": "Hostname contains 'http'/'https' token (-1) vs absent (1)",
    "Abnormal_URL": "URL contains IP/userinfo anomaly (-1) vs structurally normal (1)",
}

# Exact valid UCI values per URL feature (no unseen 0 values on binary features)
ALLOWED_VALUES_BY_FEATURE = {
    "having_IP_Address": {-1, 1},
    "URL_Length": {-1, 0, 1},
    "Shortining_Service": {-1, 1},
    "having_At_Symbol": {-1, 1},
    "double_slash_redirecting": {-1, 1},
    "Prefix_Suffix": {-1, 1},
    "having_Sub_Domain": {-1, 0, 1},
    "SSLfinal_State": {-1, 0, 1},
    "port": {-1, 1},
    "HTTPS_token": {-1, 1},
    "Abnormal_URL": {-1, 1},
}

_VALID_VALUES = {-1, 0, 1}
_HOST_LABEL_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$", re.IGNORECASE)
_HEX_IP_RE = re.compile(r"^(?:0x[0-9a-f]+|\d+)$", re.IGNORECASE)


def _is_ip_host(host: str) -> bool:
    """Return True if host is an IPv4, IPv6, integer, or hex-encoded IP address."""
    cleaned = host.strip("[]")
    try:
        ipaddress.ip_address(cleaned)
        return True
    except ValueError:
        pass
    if _HEX_IP_RE.match(cleaned):
        return True
    parts = cleaned.split(".")
    if len(parts) == 4 and all(re.match(r"^(?:0x[0-9a-f]+|0[0-7]*|\d+)$", p, re.I) for p in parts):
        return True
    return False


def _validate_url(url: str) -> tuple[str, object]:
    """Validate and parse an HTTP/HTTPS URL, raising ValueError on invalid input."""
    if not isinstance(url, str):
        raise ValueError("URL must be a string.")
    cleaned = url.strip()
    if not cleaned:
        raise ValueError("URL cannot be empty.")
    if any(ch.isspace() for ch in cleaned):
        raise ValueError("URL must not contain whitespace.")

    parsed = urlparse(cleaned)
    scheme = parsed.scheme.lower()
    if scheme not in {"http", "https"}:
        raise ValueError("URL must start with 'http://' or 'https://'.")

    hostname = parsed.hostname
    if not hostname:
        raise ValueError("URL must include a valid domain or IP address.")

    if not _is_ip_host(hostname):
        if hostname != "localhost" and "." not in hostname:
            raise ValueError("URL hostname must be a valid domain name or IP address.")
        labels = hostname.rstrip(".").split(".")
        if any(not _HOST_LABEL_RE.match(lbl) for lbl in labels):
            raise ValueError("URL hostname contains invalid characters.")

    return cleaned, parsed


def extract_features_from_url(url: str) -> dict:
    """
    Extract the 11 URL-derivable UCI features from an HTTP/HTTPS URL string.

    Every extracted feature strictly matches the encoding and valid value domain
    observed in the UCI training dataset (no missing-value 0 placeholders).
    """
    cleaned_url, parsed = _validate_url(url)
    hostname = (parsed.hostname or "").lower()
    scheme = parsed.scheme.lower()

    has_ip = _is_ip_host(hostname)
    url_len = len(cleaned_url)
    if url_len < 54:
        url_len_val = 1
    elif url_len <= 75:
        url_len_val = 0
    else:
        url_len_val = -1

    bare_host = hostname[4:] if hostname.startswith("www.") else hostname
    is_shortener = bare_host in SHORTENER_DOMAINS or hostname in SHORTENER_DOMAINS
    has_at = "@" in cleaned_url
    proto_offset = 7 if scheme == "https" else 6
    has_dbl_slash = cleaned_url.rfind("//") > proto_offset
    has_hyphen_domain = "-" in hostname

    if has_ip:
        subdomain_val = -1
    else:
        dot_count = bare_host.count(".")
        if dot_count <= 1:
            subdomain_val = 1
        elif dot_count == 2:
            subdomain_val = 0
        else:
            subdomain_val = -1

    ssl_val = 1 if scheme == "https" else -1

    try:
        port_num = parsed.port
    except ValueError as exc:
        raise ValueError("URL contains an invalid port number.") from exc

    if port_num is None:
        port_val = 1
    elif (scheme == "http" and port_num == 80) or (scheme == "https" and port_num == 443):
        port_val = 1
    else:
        port_val = -1

    has_https_token = "https" in hostname or "http" in hostname
    abnormal_val = -1 if (has_ip or parsed.username is not None or parsed.password is not None) else 1

    extracted_map = {
        "having_IP_Address": -1 if has_ip else 1,
        "URL_Length": url_len_val,
        "Shortining_Service": -1 if is_shortener else 1,
        "having_At_Symbol": -1 if has_at else 1,
        "double_slash_redirecting": -1 if has_dbl_slash else 1,
        "Prefix_Suffix": -1 if has_hyphen_domain else 1,
        "having_Sub_Domain": subdomain_val,
        "SSLfinal_State": ssl_val,
        "port": port_val,
        "HTTPS_token": -1 if has_https_token else 1,
        "Abnormal_URL": abnormal_val,
    }

    ordered_features: dict[str, int] = {}
    feature_details: list[dict] = []
    for feat in URL_FEATURE_NAMES:
        val = int(extracted_map[feat])
        ordered_features[feat] = val
        feature_details.append({
            "feature": feat,
            "value": val,
            "source": "url",
            "note": FEATURE_DESCRIPTIONS[feat],
        })

    vector = build_feature_matrix(ordered_features, feature_names=URL_FEATURE_NAMES)
    return {
        "url": cleaned_url,
        "features": ordered_features,
        "feature_details": feature_details,
        "feature_vector": vector,
        "extracted_count": len(URL_FEATURE_NAMES),
        "unavailable_count": 0,
        "excluded_uci_features": UNAVAILABLE_UCI_FEATURES,
    }


def build_feature_matrix(
    feature_dict: dict,
    feature_names: list[str] | None = None,
) -> np.ndarray:
    """
    Validate a mapping of UCI features and return a (1, n_features) float64 numpy array
    in the exact column order expected by the trained models.
    """
    target_features = feature_names or URL_FEATURE_NAMES
    if not isinstance(feature_dict, dict):
        raise ValueError("Feature payload must be a JSON object.")

    missing = [f for f in target_features if f not in feature_dict]
    if missing:
        raise ValueError(
            f"Missing required features ({len(missing)} of {len(target_features)}): "
            f"{', '.join(missing[:5])}"
        )

    ordered_vals: list[float] = []
    for feat in target_features:
        raw_val = feature_dict[feat]
        try:
            num_val = float(raw_val)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Feature '{feat}' must be numeric (-1, 0, or 1).") from exc

        allowed = ALLOWED_VALUES_BY_FEATURE.get(feat, _VALID_VALUES)
        if num_val not in allowed:
            allowed_sorted = sorted(allowed)
            raise ValueError(
                f"Feature '{feat}' has invalid value {raw_val}; expected one of {allowed_sorted}."
            )
        ordered_vals.append(num_val)

    X = np.array([ordered_vals], dtype=float)
    if X.shape != (1, len(target_features)):
        raise ValueError(
            f"Invalid feature matrix shape {X.shape}; expected (1, {len(target_features)})."
        )
    return X
