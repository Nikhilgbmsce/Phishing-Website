"""ariyadasa_adapter.py -- Adapter ingesting Ariyadasa Phishing Websites Dataset (DOI 10.17632/n96ncsr5g4.1).

Safely parses `index.sql` as plain text (without executing SQL), maps original labels
(1 = Phishing, 0 = Legitimate) to PhishGuard internal convention (0 = Phishing, 1 = Legitimate),
preserves per-sample `created_date` timestamps without fabrication, normalizes URLs consistently,
and indexes HTML files directly inside `dataset_part_*.zip` archives (or extracted directories).
"""

from __future__ import annotations

from datetime import datetime
import hashlib
import os
import re
from typing import Any
import zipfile

import pandas as pd

from combined_ml.adapters.compphish_adapter import save_table
from combined_ml.preprocessing.url_utils import normalize_canonical_url

ARIYADASA_SOURCE_ID = "ariyadasa_2021"
_HTML_EXTS = {".html", ".htm", ".txt"}


def _parse_sql_tuples_from_text(sql_text: str) -> list[tuple[str, str, str, str, str]]:
    """
    Parse MySQL VALUES (...) tuples from an INSERT dump safely without executing SQL.
    Handles escaped quotes (\\' and '') and commas inside single-quoted string literals.
    """
    rows: list[tuple[str, str, str, str, str]] = []
    # Scan only inside INSERT INTO `index` ... VALUES ... blocks
    for stmt in sql_text.split(";\n"):
        if "INSERT INTO" not in stmt or "VALUES" not in stmt:
            continue
        values_part = stmt.split("VALUES", 1)[1]
        i = 0
        n = len(values_part)
        while i < n:
            if values_part[i] != "(":
                i += 1
                continue
            i += 1  # skip '('
            fields: list[str] = []
            while i < n:
                # skip whitespace before value
                while i < n and values_part[i] in " \t\r\n":
                    i += 1
                if i < n and values_part[i] == "'":
                    i += 1
                    buf: list[str] = []
                    while i < n:
                        ch = values_part[i]
                        if ch == "\\" and i + 1 < n:
                            nxt = values_part[i + 1]
                            buf.append(nxt)
                            i += 2
                        elif ch == "'":
                            if i + 1 < n and values_part[i + 1] == "'":
                                buf.append("'")
                                i += 2
                            else:
                                i += 1
                                break
                        else:
                            buf.append(ch)
                            i += 1
                    fields.append("".join(buf))
                    while i < n and values_part[i] in " \t\r\n":
                        i += 1
                else:
                    buf = []
                    while i < n and values_part[i] not in ",)":
                        buf.append(values_part[i])
                        i += 1
                    fields.append("".join(buf).strip())

                if i < n and values_part[i] == ",":
                    i += 1
                    continue
                if i < n and values_part[i] == ")":
                    i += 1
                    break

            if len(fields) == 5:
                rows.append((fields[0], fields[1], fields[2], fields[3], fields[4]))
    return rows


def map_ariyadasa_label(raw_result: Any) -> int:
    """
    Convert Ariyadasa `result` (1 = Phishing, 0 = Legitimate) to PhishGuard AI's
    internal convention (0 = Phishing, 1 = Legitimate).
    """
    if raw_result is None or (isinstance(raw_result, float) and pd.isna(raw_result)):
        raise ValueError("Missing Ariyadasa result label.")
    val = int(float(str(raw_result).strip()))
    if val == 1:
        return 0  # Phishing
    if val == 0:
        return 1  # Legitimate
    raise ValueError(f"Unexpected Ariyadasa label {raw_result!r}; expected 0 or 1.")


def parse_ariyadasa_timestamp(raw_ts: Any) -> str | None:
    """Normalize Ariyadasa `created_date` into ISO-8601 UTC format, returning None if invalid."""
    if raw_ts is None:
        return None
    s = str(raw_ts).strip()
    if not s or s.upper() == "NULL" or s.startswith("0000-00-00"):
        return None
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d"):
        try:
            dt = datetime.strptime(s, fmt)
            return dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        except ValueError:
            continue
    return None


def _index_ariyadasa_html(raw_dir: str) -> tuple[dict[str, list[str]], int]:
    """
    Index all Ariyadasa HTML files across `dataset_part_*.zip` archives (or extracted folders).
    Maps lowercase filename (e.g. '1635698138155948.html') and stem -> virtual zip:// or disk ref.
    """
    index: dict[str, list[str]] = {}
    zip_count = 0

    for fname in sorted(os.listdir(raw_dir)):
        if fname.lower().endswith(".zip"):
            zip_path = os.path.abspath(os.path.join(raw_dir, fname))
            zip_count += 1
            try:
                with zipfile.ZipFile(zip_path, "r") as zf:
                    for info in zf.infolist():
                        if info.is_dir():
                            continue
                        base = os.path.basename(info.filename).strip().lower()
                        ext = os.path.splitext(base)[1]
                        if ext not in _HTML_EXTS:
                            continue
                        ref = f"zip://{zip_path}::{info.filename}"
                        index.setdefault(base, []).append(ref)
                        stem = os.path.splitext(base)[0]
                        if stem and stem != base:
                            index.setdefault(stem, []).append(ref)
            except zipfile.BadZipFile:
                continue

    # Fallback: also walk any extracted HTML folder if present
    for entry in sorted(os.listdir(raw_dir)):
        sub = os.path.join(raw_dir, entry)
        if os.path.isdir(sub):
            for dirpath, _, filenames in os.walk(os.path.abspath(sub)):
                for fn in filenames:
                    low = fn.strip().lower()
                    if os.path.splitext(low)[1] not in _HTML_EXTS:
                        continue
                    full_path = os.path.join(dirpath, fn)
                    index.setdefault(low, []).append(full_path)
                    stem = os.path.splitext(low)[0]
                    if stem and stem != low:
                        index.setdefault(stem, []).append(full_path)

    return index, zip_count


def _pick_ariyadasa_html(website_name: str, label: int | None, index: dict[str, list[str]]) -> str | None:
    key = website_name.strip().lower()
    if not key:
        return None
    candidates = index.get(key) or index.get(os.path.splitext(key)[0], [])
    if not candidates:
        return None
    if len(candidates) == 1:
        return candidates[0]
    if label == 0:
        hits = [p for p in candidates if "phish" in p.lower()]
        if hits:
            return hits[0]
    elif label == 1:
        hits = [p for p in candidates if "legit" in p.lower() or "not-phish" in p.lower() or "benign" in p.lower()]
        if hits:
            return hits[0]
    return candidates[0]


def build_ariyadasa_manifest(
    raw_dir: str,
    manifest_dir: str,
    *,
    sql_filename: str = "index.sql",
) -> dict[str, Any]:
    """Parse Ariyadasa `index.sql`, pair HTML refs, normalize labels/URLs/timestamps, and save manifest."""
    sql_path = os.path.join(raw_dir, sql_filename)
    if not os.path.isfile(sql_path):
        raise FileNotFoundError(f"Ariyadasa SQL index file not found: {sql_path}")

    with open(sql_path, "r", encoding="utf-8", errors="replace") as fh:
        sql_text = fh.read()

    parsed_rows = _parse_sql_tuples_from_text(sql_text)
    html_index, zip_count = _index_ariyadasa_html(raw_dir)

    records: list[dict[str, Any]] = []
    invalid_label_count = 0
    invalid_url_count = 0
    paired_html_count = 0
    valid_timestamp_count = 0

    for raw_rec_id, raw_url, raw_website, raw_result, raw_created in parsed_rows:
        rec_id_str = str(raw_rec_id).strip()
        raw_url_str = str(raw_url).strip()
        website_str = str(raw_website).strip()

        try:
            internal_label = map_ariyadasa_label(raw_result)
            source_label = int(float(str(raw_result).strip()))
        except ValueError:
            invalid_label_count += 1
            internal_label = -1
            source_label = -1

        iso_ts = parse_ariyadasa_timestamp(raw_created)
        if iso_ts is not None:
            valid_timestamp_count += 1

        url_valid = True
        url_error = None
        normalized_url = None
        domain = None
        reg_domain = None
        try:
            norm = normalize_canonical_url(raw_url_str)
            normalized_url = norm["normalized_url"]
            domain = norm["domain"]
            reg_domain = norm["registrable_domain"]
        except ValueError as exc:
            url_valid = False
            url_error = str(exc)
            invalid_url_count += 1

        html_path = _pick_ariyadasa_html(
            website_str,
            internal_label if internal_label in {0, 1} else None,
            html_index,
        )
        if html_path:
            paired_html_count += 1

        id_seed = f"{ARIYADASA_SOURCE_ID}|{rec_id_str}|{normalized_url or raw_url_str}"
        sample_id = hashlib.sha256(id_seed.encode("utf-8", errors="replace")).hexdigest()[:16]

        provenance = (
            "ariyadasa_2021:phishtank_openphish_phishrepo(orig=1->0)"
            if internal_label == 0
            else (
                "ariyadasa_2021:google_ebbu2017(orig=0->1)"
                if internal_label == 1
                else f"ariyadasa_2021:invalid_label({raw_result!r})"
            )
        )

        records.append({
            "sample_id": sample_id,
            "source_serial": rec_id_str,
            "raw_url": raw_url_str,
            "url": normalized_url,
            "domain": domain,
            "registrable_domain": reg_domain,
            "url_valid": url_valid,
            "url_error": url_error,
            "collection_timestamp": iso_ts,
            "source_dataset": ARIYADASA_SOURCE_ID,
            "source_label": source_label,
            "label": internal_label,
            "label_provenance": provenance,
            "html_path": html_path,
            "source_website_filename": website_str,
        })

    manifest_df = pd.DataFrame(records)
    parquet_out = os.path.join(manifest_dir, "ariyadasa_manifest.parquet")
    csv_out = os.path.join(manifest_dir, "ariyadasa_manifest.csv")
    saved = save_table(manifest_df, parquet_out, csv_out)

    # Unique HTML entries indexed (exclude duplicate basename+stem alias)
    unique_html_files = len({
        p for paths in html_index.values() for p in paths
    })

    return {
        "source_file": sql_filename,
        "manifest_df": manifest_df,
        "saved_paths": saved,
        "total_discovered": int(len(manifest_df)),
        "phishing_count": int((manifest_df["label"] == 0).sum()) if not manifest_df.empty else 0,
        "legitimate_count": int((manifest_df["label"] == 1).sum()) if not manifest_df.empty else 0,
        "invalid_label_count": invalid_label_count,
        "invalid_url_count": invalid_url_count,
        "paired_html_count": paired_html_count,
        "valid_timestamp_count": valid_timestamp_count,
        "zip_archives_indexed": zip_count,
        "indexed_html_files": unique_html_files,
    }
