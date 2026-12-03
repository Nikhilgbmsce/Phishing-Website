"""offline_extractor.py -- Offline 55-feature extractor for PhishGuard AI combined dataset.

Reads archived local HTML files directly from disk with zero network requests and zero
JavaScript execution. Reuses `combined_ml.preprocessing.url_utils` (URL/domain features)
and `backend/html_extractor.py` (BeautifulSoup structural DOM analysis), preserving NaN
for HTML/content features whenever `html_available == 0`.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import html as html_lib
import os
import re
import sys
from typing import Any
import zipfile

import numpy as np
import pandas as pd

from combined_ml.adapters.compphish_adapter import save_table
from combined_ml.preprocessing.url_utils import (
    URL_DOMAIN_FEATURE_NAMES,
    extract_url_and_domain_features,
)

_HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(_HERE))
_BACKEND_DIR = os.path.join(PROJECT_ROOT, "backend")
if _BACKEND_DIR not in sys.path:
    sys.path.insert(0, _BACKEND_DIR)

from html_extractor import HTMLExtractionError, extract_html_features  # noqa: E402

HTML_FEATURE_NAMES: list[str] = [
    "html_available",
    "total_forms",
    "password_fields",
    "email_fields",
    "hidden_fields",
    "external_form_actions",
    "empty_form_actions",
    "suspicious_form_actions",
    "total_iframes",
    "external_iframes",
    "suspicious_iframes",
    "total_links",
    "external_links",
    "empty_links",
    "external_link_ratio",
    "empty_link_ratio",
    "total_scripts",
    "external_scripts",
    "inline_scripts",
    "unrelated_domain_scripts",
    "hidden_elements",
    "external_resources",
    "meta_refresh_redirect",
]

CONTENT_FEATURE_NAMES: list[str] = [
    "has_page_title",
    "title_length",
    "domain_token_in_title",
    "suspicious_keywords_title",
    "suspicious_keywords_body",
    "has_meta_description",
    "visible_text_length",
    "button_count",
    "image_count",
]

# Exact 55-feature order specified in COMBINED_FEATURE_SCHEMA.md Section 3
COMBINED_CORE_FEATURES: list[str] = (
    URL_DOMAIN_FEATURE_NAMES[:20]
    + HTML_FEATURE_NAMES
    + URL_DOMAIN_FEATURE_NAMES[20:]
    + CONTENT_FEATURE_NAMES
)

METADATA_COLUMNS: list[str] = [
    "sample_id",
    "url",
    "domain",
    "registrable_domain",
    "collection_timestamp",
    "source_dataset",
    "label",
    "label_provenance",
    "html_status",
    "html_bytes",
    "html_sha256",
]

_SUSPICIOUS_KEYWORDS = (
    "login",
    "signin",
    "verify",
    "update",
    "secure",
    "account",
    "password",
    "confirm",
    "suspend",
    "wallet",
    "billing",
)
_KEYWORD_PATTERNS = [re.compile(rf"\b{kw}\b", re.IGNORECASE) for kw in _SUSPICIOUS_KEYWORDS]


def _count_keywords(text: str | None) -> int:
    if not text:
        return 0
    return int(sum(len(pat.findall(text)) for pat in _KEYWORD_PATTERNS))


def _primary_domain_token(reg_domain: str | None) -> str:
    if not reg_domain:
        return ""
    part = reg_domain.split(".", 1)[0].strip().lower()
    return part if len(part) >= 3 else ""


def _empty_html_content_features() -> dict[str, Any]:
    """Return missing-HTML feature values: html_available=0 and NaN for all DOM/content metrics."""
    out: dict[str, Any] = {"html_available": 0}
    for feat in HTML_FEATURE_NAMES[1:] + CONTENT_FEATURE_NAMES:
        out[feat] = np.nan
    return out


def extract_content_features_from_html(
    html_text: str,
    page_title: str | None,
    meta_description: str | None,
    page_info: dict[str, Any],
    reg_domain: str | None,
) -> dict[str, Any]:
    """Extract the 9 static website content features cleanly without re-parsing a second DOM tree."""
    cleaned_html = re.sub(r"<!--.*?-->", " ", html_text, flags=re.S)
    cleaned_html = re.sub(r"<(script|style|noscript)\b[^>]*>.*?</\1>", " ", cleaned_html, flags=re.I | re.S)
    stripped = re.sub(r"<[^>]+>", " ", cleaned_html)
    visible_text = " ".join(html_lib.unescape(stripped).split())

    title_str = page_title or ""
    domain_tok = _primary_domain_token(reg_domain)
    domain_in_title = int(bool(domain_tok and domain_tok in title_str.lower()))

    return {
        "has_page_title": int(bool(page_title)),
        "title_length": int(len(title_str)),
        "domain_token_in_title": domain_in_title,
        "suspicious_keywords_title": _count_keywords(title_str),
        "suspicious_keywords_body": _count_keywords(visible_text[:200000]),
        "has_meta_description": int(bool(meta_description)),
        "visible_text_length": int(len(visible_text)),
        "button_count": int(page_info.get("button_count", 0)),
        "image_count": int(page_info.get("image_count", 0)),
    }


_PROCESS_ZIP_CACHE: dict[str, zipfile.ZipFile] = {}


def _read_archived_html_bytes(html_ref: str, max_html_bytes: int) -> tuple[bytes | None, str | None]:
    """Read HTML bytes from disk file or cached zip:// archive reference within size limit."""
    if html_ref.startswith("zip://") and "::" in html_ref:
        zip_path, member = html_ref[6:].split("::", 1)
        if not os.path.isfile(zip_path):
            return None, "Missing HTML zip archive"
        zf = _PROCESS_ZIP_CACHE.get(zip_path)
        if zf is None:
            zf = zipfile.ZipFile(zip_path, "r")
            _PROCESS_ZIP_CACHE[zip_path] = zf
        info = zf.getinfo(member)
        if info.file_size == 0 or info.file_size > max_html_bytes:
            return None, f"Skipped HTML outside safe size bounds ({info.file_size} bytes)"
        with zf.open(info, "r") as zfh:
            return zfh.read(), None

    if not os.path.isfile(html_ref):
        return None, "Missing HTML file on disk"
    file_size = os.path.getsize(html_ref)
    if file_size == 0 or file_size > max_html_bytes:
        return None, f"Skipped HTML outside safe size bounds ({file_size} bytes)"
    with open(html_ref, "rb") as fh:
        return fh.read(), None


def extract_row_features(
    row: dict[str, Any],
    *,
    max_html_bytes: int = 5 * 1024 * 1024,
) -> tuple[dict[str, Any], str | None]:
    """
    Extract all 55 combined features for a single validated manifest row.
    Returns (feature_dict, extraction_error_or_None).
    """
    url = str(row["url"])
    url_feats = extract_url_and_domain_features(url)

    html_avail = int(row.get("html_available") or 0)
    html_path = row.get("html_path")
    if html_avail != 1 or not html_path:
        merged = {**url_feats, **_empty_html_content_features()}
        return merged, None

    try:
        raw_bytes, size_err = _read_archived_html_bytes(str(html_path), max_html_bytes)
        if size_err is not None or raw_bytes is None:
            merged = {**url_feats, **_empty_html_content_features()}
            return merged, size_err

        html_text = raw_bytes.decode("utf-8", errors="replace")

        parsed = extract_html_features(html_text, final_url=url, redirect_chain=None)
        hf = parsed["html_features"]
        forms = hf["forms"]
        iframes = hf["iframes"]
        links = hf["hyperlinks"]
        scripts = hf["scripts"]
        page_info = hf["page_info"]
        sec_flags = hf["security_flags"]

        total_links = int(links["total_links"])
        ext_links = int(links["external_links"])
        emp_links = int(links["empty_links"])

        html_feats = {
            "html_available": 1,
            "total_forms": float(forms["total_forms"]),
            "password_fields": float(forms["password_fields"]),
            "email_fields": float(forms["email_fields"]),
            "hidden_fields": float(forms["hidden_fields"]),
            "external_form_actions": float(forms["external_form_actions"]),
            "empty_form_actions": float(forms["empty_form_actions"]),
            "suspicious_form_actions": float(forms["suspicious_form_actions"]),
            "total_iframes": float(iframes["total_iframes"]),
            "external_iframes": float(iframes["external_iframes"]),
            "suspicious_iframes": float(iframes["suspicious_iframes"]),
            "total_links": float(total_links),
            "external_links": float(ext_links),
            "empty_links": float(emp_links),
            "external_link_ratio": float(round(ext_links / total_links, 6)) if total_links > 0 else 0.0,
            "empty_link_ratio": float(round(emp_links / total_links, 6)) if total_links > 0 else 0.0,
            "total_scripts": float(scripts["total_scripts"]),
            "external_scripts": float(scripts["external_scripts"]),
            "inline_scripts": float(scripts["inline_scripts"]),
            "unrelated_domain_scripts": float(scripts["unrelated_domain_scripts"]),
            "hidden_elements": float(page_info["hidden_elements"]),
            "external_resources": float(page_info["external_resources"]),
            "meta_refresh_redirect": float(int(bool(sec_flags["meta_refresh_redirect"]))),
        }
        content_feats = extract_content_features_from_html(
            html_text=html_text,
            page_title=parsed["page_title"],
            meta_description=parsed["meta_description"],
            page_info=page_info,
            reg_domain=row.get("registrable_domain"),
        )
        merged = {**url_feats, **html_feats, **{k: float(v) for k, v in content_feats.items()}}
        return merged, None
    except (HTMLExtractionError, OSError, UnicodeError, Exception) as exc:
        merged = {**url_feats, **_empty_html_content_features()}
        return merged, str(exc)


def validate_combined_schema(df: pd.DataFrame) -> None:
    """Validate that metadata columns + 55 COMBINED_CORE_FEATURES exist in exact order with valid types."""
    expected = METADATA_COLUMNS + COMBINED_CORE_FEATURES
    missing = [col for col in expected if col not in df.columns]
    if missing:
        raise ValueError(f"Combined dataset missing expected schema columns: {missing}")

    bad_labels = set(df["label"].dropna().unique()) - {0, 1}
    if bad_labels:
        raise ValueError(f"Invalid internal label values {bad_labels}; expected {{0, 1}}.")

    for feat in URL_DOMAIN_FEATURE_NAMES + ["html_available"]:
        if df[feat].isna().any():
            raise ValueError(f"Mandatory non-null feature '{feat}' contains NaN values.")


def _extract_worker(args: tuple[dict[str, Any], int]) -> tuple[dict[str, Any], dict[str, Any] | None, str | None]:
    row, max_html_bytes = args
    try:
        feats, err = extract_row_features(row, max_html_bytes=max_html_bytes)
        return row, feats, err
    except Exception as exc:
        return row, None, str(exc)


def run_offline_feature_extraction(
    clean_df: pd.DataFrame,
    processed_dir: str,
    *,
    max_html_bytes: int = 5 * 1024 * 1024,
    progress_every: int = 1000,
    output_basename: str = "combined_features_v1",
) -> dict[str, Any]:
    """Run deterministic offline extraction over all clean_df rows and export processed Parquet/CSV."""
    records: list[dict[str, Any]] = []
    html_parse_failures = 0
    url_extraction_failures = 0
    parsed_html_success = 0

    rows_list = clean_df.to_dict(orient="records")
    total = len(rows_list)

    if total >= 500:
        workers = min(10, os.cpu_count() or 4)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            iterator = pool.map(_extract_worker, [(r, max_html_bytes) for r in rows_list], chunksize=128)
            for idx, (row, feats, err) in enumerate(iterator, start=1):
                if feats is None:
                    url_extraction_failures += 1
                    continue
                actual_status = row["html_status"]
                if err is not None:
                    html_parse_failures += 1
                    actual_status = "invalid"
                elif feats["html_available"] == 1:
                    parsed_html_success += 1

                out_row = {col: row.get(col) for col in METADATA_COLUMNS}
                out_row["html_status"] = actual_status
                for feat in COMBINED_CORE_FEATURES:
                    out_row[feat] = feats[feat]
                records.append(out_row)

                if progress_every > 0 and idx % progress_every == 0:
                    print(f"[EXTRACT] Processed {idx:,}/{total:,} records (HTML ok={parsed_html_success:,}, err={html_parse_failures:,})")
    else:
        for idx, row in enumerate(rows_list, start=1):
            try:
                feats, err = extract_row_features(row, max_html_bytes=max_html_bytes)
            except Exception:
                url_extraction_failures += 1
                continue

            actual_status = row["html_status"]
            if err is not None:
                html_parse_failures += 1
                actual_status = "invalid"
            elif feats["html_available"] == 1:
                parsed_html_success += 1

            out_row = {col: row.get(col) for col in METADATA_COLUMNS}
            out_row["html_status"] = actual_status
            for feat in COMBINED_CORE_FEATURES:
                out_row[feat] = feats[feat]
            records.append(out_row)

            if progress_every > 0 and idx % progress_every == 0:
                print(f"[EXTRACT] Processed {idx:,}/{total:,} records (HTML ok={parsed_html_success:,}, err={html_parse_failures:,})")

    combined_df = pd.DataFrame(records, columns=METADATA_COLUMNS + COMBINED_CORE_FEATURES)
    validate_combined_schema(combined_df)

    saved = save_table(
        combined_df,
        os.path.join(processed_dir, f"{output_basename}.parquet"),
        os.path.join(processed_dir, f"{output_basename}.csv"),
    )

    return {
        "combined_df": combined_df,
        "saved_paths": saved,
        "extracted_rows": int(len(combined_df)),
        "parsed_html_success": parsed_html_success,
        "html_parse_failures": html_parse_failures,
        "url_extraction_failures": url_extraction_failures,
        "feature_count": len(COMBINED_CORE_FEATURES),
    }
