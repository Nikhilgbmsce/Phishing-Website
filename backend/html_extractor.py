"""html_extractor.py -- Evidence-based HTML structure & phishing indicator extractor.

Parses sanitized HTML documents safely using BeautifulSoup ('html.parser') without
executing JavaScript. Extracts six structured feature groups (Forms, Iframes,
Hyperlinks, Scripts, Page Information, and Security Indicators), providing factual
values and plain-language explanations for every indicator.

Important:
- Extracted HTML indicators are NOT passed into the 11-feature UCI Random Forest model.
- Single indicators (e.g., having a login form, external scripts, or iframes) are NEVER
  treated as proof of phishing on their own; observed facts are cleanly separated from
  interpretive guidance.
"""

from __future__ import annotations

import ipaddress
import re
from typing import Any
from urllib.parse import urljoin, urlparse

from bs4 import BeautifulSoup

# Common multi-part country-code suffixes for accurate same-site comparisons.
_MULTI_PART_TLDS = {
    "co.uk", "org.uk", "ac.uk", "gov.uk",
    "co.in", "org.in", "ac.in", "gov.in", "net.in",
    "com.au", "net.au", "org.au", "edu.au",
    "co.jp", "ne.jp", "or.jp",
    "com.br", "com.mx", "co.nz", "co.za",
}

_URL_SHORTENERS = {
    "bit.ly", "tinyurl.com", "goo.gl", "t.co", "ow.ly", "is.gd",
    "buff.ly", "adf.ly", "cutt.ly", "rb.gy", "tiny.cc", "shorturl.at",
}

_ZERO_DIM_RE = re.compile(r"^\s*(?:0(?:\.0+)?|1)(?:px|%)?\s*$", re.IGNORECASE)
_HIDDEN_STYLE_RE = re.compile(
    r"(?:display\s*:\s*none|visibility\s*:\s*hidden|opacity\s*:\s*0(?:\.0+)?(?:\s*;|$))",
    re.IGNORECASE,
)
_META_REFRESH_URL_RE = re.compile(r"^\s*(\d*)\s*;\s*url\s*=\s*['\"]?([^'\"\s>]+)", re.IGNORECASE)


class HTMLExtractionError(ValueError):
    """Raised when retrieved response text cannot be parsed as HTML structure."""


def _registrable_domain(hostname: str) -> str:
    """Return an approximate registrable base domain (e.g., 'sub.example.com' -> 'example.com')."""
    host = (hostname or "").lower().strip().rstrip(".")
    if not host:
        return ""
    try:
        ipaddress.ip_address(host.strip("[]"))
        return host
    except ValueError:
        pass
    if host.startswith("www."):
        host = host[4:]
    parts = host.split(".")
    if len(parts) <= 2:
        return host
    last_two = ".".join(parts[-2:])
    if last_two in _MULTI_PART_TLDS and len(parts) >= 3:
        return ".".join(parts[-3:])
    return last_two


def _is_same_site(target_host: str, base_host: str) -> bool:
    """True when target_host shares the same registrable domain as base_host."""
    t_dom = _registrable_domain(target_host)
    b_dom = _registrable_domain(base_host)
    if not t_dom or not b_dom:
        return False
    return t_dom == b_dom


def _is_ip_literal(host: str) -> bool:
    cleaned = (host or "").strip().strip("[]")
    if not cleaned:
        return False
    try:
        ipaddress.ip_address(cleaned)
        return True
    except ValueError:
        return False


def _truncate(text: str | None, limit: int = 200) -> str | None:
    if text is None:
        return None
    cleaned = " ".join(text.split()).strip()
    if not cleaned:
        return None
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[: limit - 3] + "..."


def _classify_url_reference(raw_ref: str | None, base_url: str, base_host: str) -> dict[str, Any]:
    """Classify an HTML URL attribute (href/src/action) relative to the inspected page."""
    ref = (raw_ref or "").strip()
    if not ref or ref == "#" or ref.startswith("#"):
        return {
            "raw": ref,
            "kind": "empty",
            "is_external": False,
            "is_suspicious": False,
            "resolved_url": None,
            "host": None,
            "reason": None,
        }

    lower_ref = ref.lower()
    if lower_ref.startswith(("javascript:", "vbscript:", "data:")):
        return {
            "raw": ref,
            "kind": "script_or_data_uri",
            "is_external": False,
            "is_suspicious": True,
            "resolved_url": ref[:120],
            "host": None,
            "reason": f"Uses {lower_ref.split(':', 1)[0]}: pseudo-URI scheme.",
        }
    if lower_ref.startswith("mailto:"):
        return {
            "raw": ref,
            "kind": "mailto",
            "is_external": True,
            "is_suspicious": True,
            "resolved_url": ref[:120],
            "host": None,
            "reason": "Submits or links directly via mailto: email handler.",
        }
    if lower_ref == "about:blank":
        return {
            "raw": ref,
            "kind": "about_blank",
            "is_external": False,
            "is_suspicious": True,
            "resolved_url": "about:blank",
            "host": None,
            "reason": "Points to about:blank.",
        }

    try:
        resolved = urljoin(base_url, ref)
        parsed = urlparse(resolved)
    except Exception:
        return {
            "raw": ref,
            "kind": "malformed",
            "is_external": False,
            "is_suspicious": True,
            "resolved_url": None,
            "host": None,
            "reason": "Malformed target reference.",
        }

    scheme = (parsed.scheme or "").lower()
    host = (parsed.hostname or "").lower()
    if scheme not in {"http", "https"} or not host:
        return {
            "raw": ref,
            "kind": "other_scheme",
            "is_external": False,
            "is_suspicious": False,
            "resolved_url": resolved[:200],
            "host": host or None,
            "reason": None,
        }

    external = not _is_same_site(host, base_host)
    suspicious_reasons: list[str] = []
    if _is_ip_literal(host):
        suspicious_reasons.append("uses raw IP address host")
    if parsed.username is not None or "@" in ref.split("?", 1)[0]:
        suspicious_reasons.append("contains '@' userinfo delimiter")
    bare_host = host[4:] if host.startswith("www.") else host
    if bare_host in _URL_SHORTENERS or host in _URL_SHORTENERS:
        suspicious_reasons.append(f"routes through URL shortener ({host})")

    return {
        "raw": ref,
        "kind": "external" if external else "internal",
        "is_external": external,
        "is_suspicious": len(suspicious_reasons) > 0,
        "resolved_url": resolved[:200],
        "host": host,
        "scheme": scheme,
        "reason": "; ".join(suspicious_reasons) if suspicious_reasons else None,
    }


def _has_hidden_style(tag: Any) -> bool:
    if tag.has_attr("hidden"):
        return True
    style = tag.get("style")
    if isinstance(style, str) and _HIDDEN_STYLE_RE.search(style):
        return True
    return False


def extract_html_features(
    html_text: str,
    final_url: str,
    redirect_chain: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """
    Parse HTML safely via BeautifulSoup and extract structured webpage features,
    per-feature explanations, and non-binding HTML security indicators.
    """
    if not isinstance(html_text, str):
        raise HTMLExtractionError("HTML content must be decoded text.")

    try:
        soup = BeautifulSoup(html_text, "html.parser")
    except Exception as exc:
        raise HTMLExtractionError(f"Failed to parse HTML document: {exc}") from exc

    parsed_base = urlparse(final_url)
    base_host = (parsed_base.hostname or "").lower()
    base_scheme = (parsed_base.scheme or "http").lower()

    # ── E. Page Information ───────────────────────────────────────────────────
    title_tag = soup.find("title")
    page_title = _truncate(title_tag.get_text(" ", strip=True) if title_tag else None, 180)

    meta_description = None
    meta_refresh_count = 0
    meta_refresh_external = False
    meta_refresh_fast = False
    for meta in soup.find_all("meta"):
        name_attr = str(meta.get("name") or "").strip().lower()
        if name_attr == "description" and meta_description is None:
            meta_description = _truncate(meta.get("content"), 240)

        http_equiv = str(meta.get("http-equiv") or "").strip().lower()
        if http_equiv == "refresh":
            meta_refresh_count += 1
            content = str(meta.get("content") or "")
            match = _META_REFRESH_URL_RE.match(content)
            if match:
                delay_str, target_ref = match.groups()
                if delay_str.isdigit() and int(delay_str) <= 5:
                    meta_refresh_fast = True
                ref_info = _classify_url_reference(target_ref, final_url, base_host)
                if ref_info["is_external"]:
                    meta_refresh_external = True

    images = soup.find_all("img")
    image_count = len(images)

    button_tags = soup.find_all("button")
    input_buttons = [
        inp
        for inp in soup.find_all("input")
        if str(inp.get("type") or "").strip().lower() in {"submit", "button", "reset"}
    ]
    button_count = len(button_tags) + len(input_buttons)

    # ── A. Form Analysis ──────────────────────────────────────────────────────
    forms = soup.find_all("form")
    all_inputs = soup.find_all("input")

    password_fields = 0
    email_fields = 0
    text_fields = 0
    hidden_fields = 0
    for inp in all_inputs:
        t = str(inp.get("type") or "text").strip().lower()
        if t == "password":
            password_fields += 1
        elif t == "email":
            email_fields += 1
        elif t == "text":
            text_fields += 1
        elif t == "hidden":
            hidden_fields += 1

    external_form_actions = 0
    empty_form_actions = 0
    suspicious_form_actions = 0
    forms_with_password = 0
    form_details: list[dict[str, Any]] = []

    for idx, form in enumerate(forms, start=1):
        action_raw = form.get("action")
        ref_info = _classify_url_reference(action_raw, final_url, base_host)
        f_inputs = form.find_all("input")
        f_pwd = sum(1 for i in f_inputs if str(i.get("type") or "").strip().lower() == "password")
        f_hidden = sum(1 for i in f_inputs if str(i.get("type") or "").strip().lower() == "hidden")
        if f_pwd > 0:
            forms_with_password += 1

        is_empty = ref_info["kind"] == "empty"
        is_external = bool(ref_info["is_external"])
        downgrade_to_http = bool(
            base_scheme == "https"
            and ref_info.get("scheme") == "http"
            and f_pwd > 0
        )
        is_suspicious = bool(ref_info["is_suspicious"] or is_external or downgrade_to_http)

        if is_empty:
            empty_form_actions += 1
        if is_external:
            external_form_actions += 1
        if is_suspicious:
            suspicious_form_actions += 1

        if idx <= 10:
            form_details.append({
                "index": idx,
                "method": str(form.get("method") or "GET").upper(),
                "action_host": ref_info.get("host"),
                "action_kind": ref_info["kind"],
                "is_external": is_external,
                "is_empty_action": is_empty,
                "is_suspicious": is_suspicious,
                "password_fields": f_pwd,
                "hidden_fields": f_hidden,
            })

    # ── B. Iframe Analysis ────────────────────────────────────────────────────
    iframes = soup.find_all("iframe")
    total_iframes = len(iframes)
    external_iframes = 0
    suspicious_iframes = 0
    for frame in iframes:
        src = frame.get("src")
        ref_info = _classify_url_reference(src, final_url, base_host)
        if ref_info["is_external"]:
            external_iframes += 1
        width = str(frame.get("width") or "")
        height = str(frame.get("height") or "")
        tiny_dim = bool(_ZERO_DIM_RE.match(width) or _ZERO_DIM_RE.match(height))
        unusual = (
            _has_hidden_style(frame)
            or tiny_dim
            or ref_info["kind"] in {"script_or_data_uri", "about_blank"}
        )
        if unusual:
            suspicious_iframes += 1

    # ── C. Hyperlink Analysis ─────────────────────────────────────────────────
    anchors = soup.find_all("a")
    total_links = len(anchors)
    internal_links = 0
    external_links = 0
    empty_links = 0
    suspicious_links = 0
    unrelated_domain_links = 0
    external_link_domains: set[str] = set()

    for a_tag in anchors:
        href = a_tag.get("href")
        ref_info = _classify_url_reference(href, final_url, base_host)
        if ref_info["kind"] == "empty":
            empty_links += 1
        elif ref_info["is_external"]:
            external_links += 1
            unrelated_domain_links += 1
            if ref_info.get("host"):
                external_link_domains.add(_registrable_domain(ref_info["host"]))
        elif ref_info["kind"] == "internal":
            internal_links += 1

        if ref_info["is_suspicious"]:
            suspicious_links += 1

    # ── D. Script Analysis ────────────────────────────────────────────────────
    scripts = soup.find_all("script")
    total_scripts = len(scripts)
    external_scripts = 0
    inline_scripts = 0
    unrelated_domain_scripts = 0
    external_script_domains: set[str] = set()

    for scr in scripts:
        src = scr.get("src")
        if src is None or not str(src).strip():
            inline_scripts += 1
            continue
        external_scripts += 1
        ref_info = _classify_url_reference(src, final_url, base_host)
        if ref_info["is_external"]:
            unrelated_domain_scripts += 1
            if ref_info.get("host"):
                external_script_domains.add(_registrable_domain(ref_info["host"]))

    # ── E (cont.): External resources & hidden elements ───────────────────────
    external_resource_count = external_scripts + external_iframes
    for img in images:
        if _classify_url_reference(img.get("src"), final_url, base_host)["is_external"]:
            external_resource_count += 1
    for link_tag in soup.find_all("link"):
        if _classify_url_reference(link_tag.get("href"), final_url, base_host)["is_external"]:
            external_resource_count += 1
    for media in soup.find_all(["video", "audio", "source", "embed"]):
        if _classify_url_reference(media.get("src"), final_url, base_host)["is_external"]:
            external_resource_count += 1

    # Detectable hidden elements (hidden attribute, hidden inputs, CSS display:none/visibility:hidden/opacity:0)
    hidden_elements = 0
    for tag in soup.find_all(True):
        if tag.name == "input" and str(tag.get("type") or "").strip().lower() == "hidden":
            hidden_elements += 1
        elif _has_hidden_style(tag):
            hidden_elements += 1

    # ── F. Security Indicator Flags ───────────────────────────────────────────
    redirects_list = redirect_chain or []
    redirect_count = len(redirects_list)
    cross_domain_redirect = any(
        not _is_same_site(
            str(urlparse(r.get("to_url", "")).hostname or ""),
            str(urlparse(r.get("from_url", "")).hostname or ""),
        )
        for r in redirects_list
        if r.get("to_url") and r.get("from_url")
    )

    has_meta_refresh_redirect = meta_refresh_count > 0
    has_password_form = password_fields > 0
    has_suspicious_external_form = external_form_actions > 0 or suspicious_form_actions > 0
    has_excessive_external_resources = external_resource_count >= 15 or unrelated_domain_scripts >= 6

    indicators: list[dict[str, Any]] = []

    if has_password_form:
        indicators.append({
            "id": "password_form",
            "label": "Password field detected",
            "category": "Forms",
            "detected": True,
            "severity": "warning" if has_suspicious_external_form else "caution",
            "observed_fact": (
                f"Detected {password_fields} password input field(s) across "
                f"{forms_with_password} form(s)."
            ),
            "interpretation": (
                "Password fields appear on both legitimate login pages and credential-harvesting "
                "phishing pages; evaluate alongside form destination, domain trust, and URL signals."
            ),
        })

    if external_form_actions > 0:
        indicators.append({
            "id": "external_form_submission",
            "label": "Form submits to an external domain",
            "category": "Forms",
            "detected": True,
            "severity": "warning",
            "observed_fact": (
                f"{external_form_actions} of {len(forms)} form(s) submit data to a domain "
                "different from the inspected page host."
            ),
            "interpretation": (
                "Submitting credentials or form data to an unrelated third-party domain can "
                "indicate credential exfiltration unless it is an intentional SSO or payment flow."
            ),
        })
    elif suspicious_form_actions > 0:
        indicators.append({
            "id": "suspicious_form_submission",
            "label": "Suspicious form action detected",
            "category": "Forms",
            "detected": True,
            "severity": "warning",
            "observed_fact": (
                f"{suspicious_form_actions} form(s) use a suspicious action destination "
                "(such as javascript:, mailto:, IP host, or insecure HTTP)."
            ),
            "interpretation": (
                "Unusual form submission targets may obscure where entered data is transmitted."
            ),
        })

    if external_scripts >= 4 or unrelated_domain_scripts >= 3:
        indicators.append({
            "id": "multiple_external_scripts",
            "label": "Multiple external scripts detected",
            "category": "Scripts",
            "detected": True,
            "severity": "caution" if has_excessive_external_resources else "info",
            "observed_fact": (
                f"Found {external_scripts} external <script> tag(s), including "
                f"{unrelated_domain_scripts} loaded from {len(external_script_domains)} other domain(s)."
            ),
            "interpretation": (
                "Modern websites routinely load CDN libraries and analytics scripts; however, "
                "heavy reliance on unrelated external scripts increases third-party surface area."
            ),
        })

    if total_iframes > 0:
        indicators.append({
            "id": "iframes_present",
            "label": (
                "Suspicious or hidden iframe attributes detected"
                if suspicious_iframes > 0
                else "Embedded iframe elements present"
            ),
            "category": "Iframes",
            "detected": True,
            "severity": "warning" if suspicious_iframes > 0 else "info",
            "observed_fact": (
                f"Detected {total_iframes} iframe(s): {external_iframes} pointing to external "
                f"domains and {suspicious_iframes} with hidden/zero-size or unusual attributes."
            ),
            "interpretation": (
                "Hidden or zero-pixel iframes are often used to load covert content or "
                "clickjacking overlays, while visible third-party iframes are common for embeds."
            ),
        })

    if has_meta_refresh_redirect or cross_domain_redirect:
        indicators.append({
            "id": "suspicious_redirect",
            "label": "Redirect behavior detected",
            "category": "Redirects",
            "detected": True,
            "severity": "warning" if (meta_refresh_external or meta_refresh_fast or cross_domain_redirect) else "info",
            "observed_fact": (
                f"Observed {redirect_count} HTTP redirect(s)"
                + (f" and {meta_refresh_count} HTML <meta refresh> directive(s)." if meta_refresh_count else ".")
            ),
            "interpretation": (
                "Cross-domain HTTP redirects or rapid <meta refresh> jumps can cloak final "
                "phishing landing pages, though legitimate sites also redirect across canonical hosts."
            ),
        })

    if has_excessive_external_resources:
        indicators.append({
            "id": "excessive_external_resources",
            "label": "High volume of external page resources",
            "category": "Resources",
            "detected": True,
            "severity": "caution",
            "observed_fact": (
                f"Referenced {external_resource_count} external resource(s) (scripts, images, "
                "stylesheets, media, or iframes) hosted off-site."
            ),
            "interpretation": (
                "Cloned phishing pages sometimes hotlink assets directly from the spoofed brand's "
                "servers, though legitimate sites using CDNs also score high on external assets."
            ),
        })

    if empty_links > 5 or suspicious_links > 0:
        indicators.append({
            "id": "link_anomalies",
            "label": "Suspicious or empty hyperlink targets",
            "category": "Hyperlinks",
            "detected": True,
            "severity": "warning" if suspicious_links > 0 else "info",
            "observed_fact": (
                f"Out of {total_links} hyperlink(s), {empty_links} are empty/'#' anchors and "
                f"{suspicious_links} contain suspicious URIs (e.g. javascript:, shortener, or IP host)."
            ),
            "interpretation": (
                "Template-cloned phishing pages frequently leave navigation links as '#' or blank "
                "while directing login buttons elsewhere."
            ),
        })

    if not indicators:
        indicators.append({
            "id": "no_elevated_html_indicators",
            "label": "No elevated HTML risk indicators observed",
            "category": "Summary",
            "detected": False,
            "severity": "info",
            "observed_fact": (
                "Inspected DOM contains no external credential form posts, suspicious iframes, "
                "or meta refresh redirects."
            ),
            "interpretation": (
                "Absence of suspicious HTML signals does not guarantee safety on its own; "
                "always review the ML URL prediction and domain authenticity."
            ),
        })

    # ── Structured Feature Values & Explanations ──────────────────────────────
    html_features: dict[str, Any] = {
        "forms": {
            "total_forms": len(forms),
            "password_fields": password_fields,
            "email_fields": email_fields,
            "text_fields": text_fields,
            "hidden_fields": hidden_fields,
            "external_form_actions": external_form_actions,
            "empty_form_actions": empty_form_actions,
            "suspicious_form_actions": suspicious_form_actions,
            "forms_with_password": forms_with_password,
            "form_details": form_details,
        },
        "iframes": {
            "total_iframes": total_iframes,
            "external_iframes": external_iframes,
            "suspicious_iframes": suspicious_iframes,
        },
        "hyperlinks": {
            "total_links": total_links,
            "internal_links": internal_links,
            "external_links": external_links,
            "empty_links": empty_links,
            "suspicious_links": suspicious_links,
            "unrelated_domain_links": unrelated_domain_links,
            "unique_external_domains": len(external_link_domains),
        },
        "scripts": {
            "total_scripts": total_scripts,
            "external_scripts": external_scripts,
            "inline_scripts": inline_scripts,
            "unrelated_domain_scripts": unrelated_domain_scripts,
            "unique_external_script_domains": len(external_script_domains),
        },
        "page_info": {
            "page_title": page_title,
            "meta_description": meta_description,
            "image_count": image_count,
            "button_count": button_count,
            "external_resources": external_resource_count,
            "hidden_elements": hidden_elements,
        },
        "security_flags": {
            "meta_refresh_redirect": has_meta_refresh_redirect,
            "meta_refresh_count": meta_refresh_count,
            "has_password_form": has_password_form,
            "suspicious_external_form_submission": has_suspicious_external_form,
            "excessive_external_resources": has_excessive_external_resources,
            "cross_domain_redirect": cross_domain_redirect,
        },
    }

    feature_explanations: list[dict[str, Any]] = [
        {
            "key": "total_forms",
            "category": "Forms",
            "label": "HTML Forms",
            "value": len(forms),
            "explanation": f"Found {len(forms)} <form> element(s) in the parsed HTML body.",
        },
        {
            "key": "password_fields",
            "category": "Forms",
            "label": "Password Fields",
            "value": password_fields,
            "explanation": (
                f"{password_fields} password input field(s) found. "
                "Evaluated together with form action destination rather than flagged alone."
            ),
        },
        {
            "key": "email_fields",
            "category": "Forms",
            "label": "Email Fields",
            "value": email_fields,
            "explanation": f"Detected {email_fields} <input type='email'> field(s).",
        },
        {
            "key": "text_fields",
            "category": "Forms",
            "label": "Text Fields",
            "value": text_fields,
            "explanation": f"Detected {text_fields} text input field(s) (type='text' or default).",
        },
        {
            "key": "hidden_fields",
            "category": "Forms",
            "label": "Hidden Form Inputs",
            "value": hidden_fields,
            "explanation": f"Detected {hidden_fields} <input type='hidden'> field(s) (common for CSRF tokens or tracking parameters).",
        },
        {
            "key": "external_form_actions",
            "category": "Forms",
            "label": "External Form Submissions",
            "value": external_form_actions,
            "explanation": f"{external_form_actions} form(s) post data to an external domain outside '{_registrable_domain(base_host) or base_host}'.",
        },
        {
            "key": "empty_form_actions",
            "category": "Forms",
            "label": "Empty / Missing Form Actions",
            "value": empty_form_actions,
            "explanation": f"{empty_form_actions} form(s) have missing, blank, or '#' action attributes.",
        },
        {
            "key": "suspicious_form_actions",
            "category": "Forms",
            "label": "Suspicious Form Destinations",
            "value": suspicious_form_actions,
            "explanation": f"{suspicious_form_actions} form(s) target external domains, insecure HTTP from HTTPS, or pseudo-URI actions.",
        },
        {
            "key": "total_iframes",
            "category": "Iframes",
            "label": "Total Iframes",
            "value": total_iframes,
            "explanation": f"Detected {total_iframes} embedded <iframe> tag(s).",
        },
        {
            "key": "external_iframes",
            "category": "Iframes",
            "label": "External Iframes",
            "value": external_iframes,
            "explanation": f"{external_iframes} iframe(s) load content from external domains.",
        },
        {
            "key": "suspicious_iframes",
            "category": "Iframes",
            "label": "Unusual / Hidden Iframes",
            "value": suspicious_iframes,
            "explanation": f"{suspicious_iframes} iframe(s) have zero/tiny dimensions, hidden CSS, or blank/script sources.",
        },
        {
            "key": "total_links",
            "category": "Hyperlinks",
            "label": "Total Hyperlinks",
            "value": total_links,
            "explanation": f"Found {total_links} anchor (<a>) element(s) on the page.",
        },
        {
            "key": "internal_links",
            "category": "Hyperlinks",
            "label": "Internal Links",
            "value": internal_links,
            "explanation": f"{internal_links} link(s) point within the same domain/site.",
        },
        {
            "key": "external_links",
            "category": "Hyperlinks",
            "label": "External Links",
            "value": external_links,
            "explanation": f"{external_links} link(s) point to external domains ({len(external_link_domains)} distinct domain(s)).",
        },
        {
            "key": "empty_links",
            "category": "Hyperlinks",
            "label": "Empty / Placeholder Links",
            "value": empty_links,
            "explanation": f"{empty_links} anchor(s) have blank, missing, or '#' fragment destinations.",
        },
        {
            "key": "suspicious_links",
            "category": "Hyperlinks",
            "label": "Suspicious Link Targets",
            "value": suspicious_links,
            "explanation": f"{suspicious_links} link(s) use javascript:/data:, IP hosts, '@' delimiters, or link shorteners.",
        },
        {
            "key": "total_scripts",
            "category": "Scripts",
            "label": "Total Scripts",
            "value": total_scripts,
            "explanation": f"Found {total_scripts} <script> element(s) ({external_scripts} external, {inline_scripts} inline; not executed).",
        },
        {
            "key": "external_scripts",
            "category": "Scripts",
            "label": "External Scripts",
            "value": external_scripts,
            "explanation": f"{external_scripts} script(s) loaded via src attribute ({unrelated_domain_scripts} from unrelated domains).",
        },
        {
            "key": "inline_scripts",
            "category": "Scripts",
            "label": "Inline Scripts",
            "value": inline_scripts,
            "explanation": f"{inline_scripts} inline <script> block(s) detected in HTML source (never executed on server).",
        },
        {
            "key": "page_title",
            "category": "Page Info",
            "label": "Page Title",
            "value": page_title or "None",
            "explanation": f"Document <title> is '{page_title}'." if page_title else "No <title> element found in HTML.",
        },
        {
            "key": "meta_description",
            "category": "Page Info",
            "label": "Meta Description",
            "value": meta_description or "None",
            "explanation": "Extracted from <meta name='description'>." if meta_description else "No meta description tag found.",
        },
        {
            "key": "image_count",
            "category": "Page Info",
            "label": "Images",
            "value": image_count,
            "explanation": f"Found {image_count} <img> element(s).",
        },
        {
            "key": "button_count",
            "category": "Page Info",
            "label": "Buttons",
            "value": button_count,
            "explanation": f"Found {button_count} <button> or button-type input control(s).",
        },
        {
            "key": "external_resources",
            "category": "Page Info",
            "label": "External Resource References",
            "value": external_resource_count,
            "explanation": f"{external_resource_count} scripts, images, stylesheets, media, or iframes reference external hosts.",
        },
        {
            "key": "hidden_elements",
            "category": "Page Info",
            "label": "Hidden HTML Elements",
            "value": hidden_elements,
            "explanation": f"Detected {hidden_elements} hidden input or CSS-hidden element(s) (hidden, display:none, visibility:hidden, opacity:0).",
        },
        {
            "key": "meta_refresh_redirect",
            "category": "Security",
            "label": "Meta Refresh Redirect",
            "value": has_meta_refresh_redirect,
            "explanation": (
                f"Detected {meta_refresh_count} <meta http-equiv='refresh'> tag(s)."
                if has_meta_refresh_redirect
                else "No HTML meta refresh redirect tags detected."
            ),
        },
    ]

    warning_count = sum(1 for item in indicators if item.get("detected") and item.get("severity") == "warning")
    caution_count = sum(1 for item in indicators if item.get("detected") and item.get("severity") == "caution")
    info_count = sum(1 for item in indicators if item.get("detected") and item.get("severity") == "info")

    return {
        "page_title": page_title,
        "meta_description": meta_description,
        "html_features": html_features,
        "feature_explanations": feature_explanations,
        "security_indicators": indicators,
        "indicator_summary": {
            "detected_count": sum(1 for item in indicators if item.get("detected")),
            "warning_count": warning_count,
            "caution_count": caution_count,
            "info_count": info_count,
        },
    }
