"""compphish_adapter.py -- Adapter ingesting CompPhish (DOI 10.17632/fmbs4kp9wz) into normalized manifest.

Maps original CompPhish labels (1 = Phishing, 0 = Legitimate) to PhishGuard AI's internal
label convention (0 = Phishing, 1 = Legitimate), pairs URLs with archived local HTML files,
normalizes URLs canonically, and exports Parquet + CSV manifests without touching live URLs.
"""

from __future__ import annotations

import hashlib
import os
import re
from typing import Any
import zipfile

import pandas as pd

from combined_ml.preprocessing.url_utils import normalize_canonical_url

COMPPHISH_COLLECTION_WINDOW = "2024-09-01/2025-08-31"
COMPPHISH_SOURCE_ID = "compphish_v4"

_HTML_EXTS = {".txt", ".html", ".htm"}
_STEM_NUM_RE = re.compile(r"(\d+)$")


def save_table(df: pd.DataFrame, parquet_path: str, csv_path: str | None = None) -> dict[str, str]:
    """Save DataFrame as Parquet (when pyarrow/fastparquet is available) and optional CSV."""
    saved: dict[str, str] = {}
    os.makedirs(os.path.dirname(parquet_path), exist_ok=True)
    try:
        df.to_parquet(parquet_path, index=False)
        saved["parquet"] = parquet_path
    except Exception:
        pass
    if csv_path is not None:
        os.makedirs(os.path.dirname(csv_path), exist_ok=True)
        df.to_csv(csv_path, index=False, encoding="utf-8")
        saved["csv"] = csv_path
    return saved


def _index_html_files(html_root: str, html_zip_path: str | None = None) -> tuple[dict[str, list[str]], dict[str, int]]:
    """Index archived HTML files either directly inside All_HTML.zip (fast, avoids NTFS/OneDrive overhead) or on disk."""
    by_key: dict[str, list[str]] = {}
    zip_sizes: dict[str, int] = {}

    if html_zip_path and os.path.isfile(html_zip_path):
        with zipfile.ZipFile(html_zip_path, "r") as zf:
            for info in zf.infolist():
                if info.is_dir():
                    continue
                ext = os.path.splitext(info.filename)[1].lower()
                if ext not in _HTML_EXTS:
                    continue
                virtual_ref = f"zip://{os.path.abspath(html_zip_path)}::{info.filename}"
                zip_sizes[virtual_ref] = int(info.file_size)
                base_name = os.path.basename(info.filename)
                stem = os.path.splitext(base_name)[0].strip().lower()
                by_key.setdefault(stem, []).append(virtual_ref)
                m = _STEM_NUM_RE.search(stem)
                if m:
                    num_key = str(int(m.group(1)))
                    if num_key != stem:
                        by_key.setdefault(num_key, []).append(virtual_ref)
        return by_key, zip_sizes

    if not html_root or not os.path.isdir(html_root):
        return by_key, zip_sizes

    abs_root = os.path.abspath(html_root)
    for dirpath, _, filenames in os.walk(abs_root):
        for fname in sorted(filenames):
            ext = os.path.splitext(fname)[1].lower()
            if ext not in _HTML_EXTS:
                continue
            full_path = os.path.join(dirpath, fname)
            stem = os.path.splitext(fname)[0].strip().lower()
            by_key.setdefault(stem, []).append(full_path)
            m = _STEM_NUM_RE.search(stem)
            if m:
                num_key = str(int(m.group(1)))
                if num_key != stem:
                    by_key.setdefault(num_key, []).append(full_path)
    return by_key, zip_sizes


def _pick_html_file(serial_str: str, label: int | None, index: dict[str, list[str]]) -> str | None:
    """Resolve matching HTML path for serial_str, disambiguating phishing/legit folders if needed."""
    candidates = index.get(serial_str.lower(), [])
    if not candidates and serial_str.isdigit():
        candidates = index.get(str(int(serial_str)), [])
    if not candidates:
        return None
    if len(candidates) == 1:
        return candidates[0]

    # Disambiguate if both phishing/ and legitimate/ folders contain matching serials
    if label == 0:
        phish_hits = [p for p in candidates if "phish" in p.lower()]
        if phish_hits:
            return phish_hits[0]
    elif label == 1:
        legit_hits = [p for p in candidates if "legit" in p.lower() or "benign" in p.lower()]
        if legit_hits:
            return legit_hits[0]
    return candidates[0]


def map_compphish_label(raw_label: Any) -> int:
    """
    Convert CompPhish label (1 = Phishing, 0 = Legitimate) to PhishGuard internal
    label (0 = Phishing, 1 = Legitimate).
    """
    if pd.isna(raw_label):
        raise ValueError("Missing CompPhish label.")
    if isinstance(raw_label, str):
        low = raw_label.strip().lower()
        if low in {"phishing", "1", "1.0"}:
            return 0
        if low in {"legitimate", "legit", "benign", "0", "0.0"}:
            return 1
        raise ValueError(f"Unrecognized CompPhish string label: {raw_label!r}")

    val = int(float(raw_label))
    if val == 1:
        return 0  # Phishing
    if val == 0:
        return 1  # Legitimate
    raise ValueError(f"Unexpected numeric CompPhish label {raw_label!r}; expected 0 or 1.")


def _resolve_columns(df: pd.DataFrame) -> tuple[str | None, str, str]:
    """Identify serial, url, and label columns case-insensitively."""
    norm_map = {str(col).strip().lower(): str(col) for col in df.columns}
    serial_col = (
        norm_map.get("serial_no")
        or norm_map.get("serial_number")
        or norm_map.get("serial")
        or norm_map.get("id")
    )
    url_col = norm_map.get("url") or norm_map.get("urls")
    label_col = norm_map.get("label") or norm_map.get("class") or norm_map.get("result")
    if not url_col or not label_col:
        raise ValueError(f"CompPhish mapping file missing required URL/label columns. Found: {list(df.columns)}")
    return serial_col, url_col, label_col


def load_compphish_mapping_df(mapping_path: str, fallback_features_xlsx: str | None = None) -> tuple[pd.DataFrame, str]:
    """Load Mapping_File.xlsx (or fallback All_Features_threshold90.xlsx URL/label columns if mapping corrupt)."""
    if os.path.exists(mapping_path):
        ext = os.path.splitext(mapping_path)[1].lower()
        if ext == ".csv":
            return pd.read_csv(mapping_path), os.path.basename(mapping_path)
        return pd.read_excel(mapping_path), os.path.basename(mapping_path)

    if fallback_features_xlsx and os.path.exists(fallback_features_xlsx):
        return pd.read_excel(fallback_features_xlsx, usecols=["serial_number", "url", "label"]), os.path.basename(fallback_features_xlsx)

    raise FileNotFoundError(f"CompPhish mapping file not found: {mapping_path}")


def build_compphish_manifest(
    raw_dir: str,
    manifest_dir: str,
    *,
    mapping_filename: str = "Mapping_File.xlsx",
    html_dirname: str = "All_HTML",
) -> dict[str, Any]:
    """Build normalized CompPhish manifest pairing URLs, labels, and local HTML files."""
    mapping_path = os.path.join(raw_dir, mapping_filename)
    fallback_path = os.path.join(raw_dir, "All_Features_threshold90.xlsx")
    raw_df, used_file = load_compphish_mapping_df(mapping_path, fallback_path)

    serial_col, url_col, label_col = _resolve_columns(raw_df)
    html_root = os.path.join(raw_dir, html_dirname)
    html_zip_path = os.path.join(raw_dir, f"{html_dirname}.zip")
    html_index, _ = _index_html_files(html_root, html_zip_path=html_zip_path)

    records: list[dict[str, Any]] = []
    invalid_label_count = 0
    invalid_url_count = 0
    paired_html_count = 0

    for row_idx, row in raw_df.iterrows():
        raw_serial = row[serial_col] if serial_col else row_idx + 1
        try:
            serial_str = str(int(float(raw_serial))) if pd.notna(raw_serial) and str(raw_serial).replace(".", "", 1).isdigit() else str(raw_serial).strip()
        except Exception:
            serial_str = str(raw_serial).strip()

        raw_url = "" if pd.isna(row[url_col]) else str(row[url_col]).strip()
        raw_lbl = row[label_col]

        try:
            internal_label = map_compphish_label(raw_lbl)
            source_label = int(float(raw_lbl)) if not isinstance(raw_lbl, str) or raw_lbl.strip().isdigit() else (1 if internal_label == 0 else 0)
        except ValueError:
            invalid_label_count += 1
            internal_label = -1
            source_label = -1

        url_valid = True
        url_error = None
        normalized_url = None
        domain = None
        reg_domain = None
        try:
            norm = normalize_canonical_url(raw_url)
            normalized_url = norm["normalized_url"]
            domain = norm["domain"]
            reg_domain = norm["registrable_domain"]
        except ValueError as exc:
            url_valid = False
            url_error = str(exc)
            invalid_url_count += 1

        html_path = _pick_html_file(serial_str, internal_label if internal_label in {0, 1} else None, html_index)
        if html_path:
            paired_html_count += 1

        id_seed = f"{COMPPHISH_SOURCE_ID}|{serial_str}|{normalized_url or raw_url}"
        sample_id = hashlib.sha256(id_seed.encode("utf-8", errors="replace")).hexdigest()[:16]

        provenance = (
            "compphish_v4:phishtank_openphish(orig=1->0)"
            if internal_label == 0
            else (
                "compphish_v4:dataforseo_top1000(orig=0->1)"
                if internal_label == 1
                else f"compphish_v4:invalid_label({raw_lbl!r})"
            )
        )

        records.append({
            "sample_id": sample_id,
            "source_serial": serial_str,
            "raw_url": raw_url,
            "url": normalized_url,
            "domain": domain,
            "registrable_domain": reg_domain,
            "url_valid": url_valid,
            "url_error": url_error,
            "collection_timestamp": COMPPHISH_COLLECTION_WINDOW,
            "source_dataset": COMPPHISH_SOURCE_ID,
            "source_label": source_label,
            "label": internal_label,
            "label_provenance": provenance,
            "html_path": html_path,
        })

    manifest_df = pd.DataFrame(records)
    parquet_out = os.path.join(manifest_dir, "compphish_manifest.parquet")
    csv_out = os.path.join(manifest_dir, "compphish_manifest.csv")
    saved = save_table(manifest_df, parquet_out, csv_out)

    return {
        "source_file": used_file,
        "manifest_df": manifest_df,
        "saved_paths": saved,
        "total_discovered": int(len(manifest_df)),
        "phishing_count": int((manifest_df["label"] == 0).sum()) if not manifest_df.empty else 0,
        "legitimate_count": int((manifest_df["label"] == 1).sum()) if not manifest_df.empty else 0,
        "invalid_label_count": invalid_label_count,
        "invalid_url_count": invalid_url_count,
        "paired_html_count": paired_html_count,
        "indexed_html_files": sum(len(v) for v in html_index.values()),
    }
