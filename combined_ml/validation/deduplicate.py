"""deduplicate.py -- Strict validation, HTML hashing, conflict quarantine, and domain capping."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
import threading
from typing import Any
import zipfile

import pandas as pd

from combined_ml.adapters.compphish_adapter import save_table

DEFAULT_MAX_HTML_BYTES = 5 * 1024 * 1024  # 5 MB safety limit
DEFAULT_MAX_PER_DOMAIN = 25
_THREAD_ZIPS = threading.local()


def _get_thread_zip(zip_path: str) -> zipfile.ZipFile:
    cache = getattr(_THREAD_ZIPS, "zips", None)
    if cache is None:
        cache = {}
        _THREAD_ZIPS.zips = cache
    zf = cache.get(zip_path)
    if zf is None:
        zf = zipfile.ZipFile(zip_path, "r")
        cache[zip_path] = zf
    return zf


def _parse_zip_ref(html_path: str) -> tuple[str, str] | None:
    if isinstance(html_path, str) and html_path.startswith("zip://") and "::" in html_path:
        body = html_path[6:]
        zip_path, member = body.split("::", 1)
        return zip_path, member
    return None

_BINARY_SIGNATURES = (
    b"%PDF-",
    b"MZ",
    b"\x7fELF",
    b"PK\x03\x04",
    b"\x89PNG\r\n",
    b"\xff\xd8\xff",
    b"GIF87a",
    b"GIF89a",
)


def inspect_archived_html_file(
    html_path: str | None,
    *,
    max_bytes: int = DEFAULT_MAX_HTML_BYTES,
) -> dict[str, Any]:
    """
    Safely inspect a local archived HTML file (or zip:// archive member) without executing
    any scripts or visiting networks.
    Returns: { html_status, html_bytes, html_sha256, html_available, note }
    """
    zip_ref = _parse_zip_ref(html_path) if html_path else None
    if zip_ref is not None:
        zip_path, member = zip_ref
        if not os.path.isfile(zip_path):
            return {
                "html_status": "missing",
                "html_bytes": 0,
                "html_sha256": None,
                "html_available": 0,
                "note": "Archived HTML zip container missing on disk.",
            }
        try:
            zf = _get_thread_zip(zip_path)
            info = zf.getinfo(member)
            size = int(info.file_size)
            if size == 0:
                return {
                    "html_status": "empty",
                    "html_bytes": 0,
                    "html_sha256": None,
                    "html_available": 0,
                    "note": "Archived HTML file is 0 bytes.",
                }
            if size > max_bytes:
                return {
                    "html_status": "oversized",
                    "html_bytes": size,
                    "html_sha256": None,
                    "html_available": 0,
                    "note": f"Archived HTML ({size:,} bytes) exceeds {max_bytes:,}-byte limit.",
                }
            with zf.open(info, "r") as zfh:
                raw = zfh.read()
        except (KeyError, OSError, zipfile.BadZipFile) as exc:
            return {
                "html_status": "invalid",
                "html_bytes": 0,
                "html_sha256": None,
                "html_available": 0,
                "note": f"Unable to read zip HTML entry: {exc}",
            }
    else:
        if not html_path or not isinstance(html_path, str) or not os.path.isfile(html_path):
            return {
                "html_status": "missing",
                "html_bytes": 0,
                "html_sha256": None,
                "html_available": 0,
                "note": "Archived HTML file missing on disk.",
            }

        try:
            size = os.path.getsize(html_path)
        except OSError as exc:
            return {
                "html_status": "invalid",
                "html_bytes": 0,
                "html_sha256": None,
                "html_available": 0,
                "note": f"Unable to stat HTML file: {exc}",
            }

        if size == 0:
            return {
                "html_status": "empty",
                "html_bytes": 0,
                "html_sha256": None,
                "html_available": 0,
                "note": "Archived HTML file is 0 bytes.",
            }

        if size > max_bytes:
            return {
                "html_status": "oversized",
                "html_bytes": int(size),
                "html_sha256": None,
                "html_available": 0,
                "note": f"Archived HTML ({size:,} bytes) exceeds {max_bytes:,}-byte limit.",
            }

        try:
            with open(html_path, "rb") as fh:
                raw = fh.read()
        except OSError as exc:
            return {
                "html_status": "invalid",
                "html_bytes": int(size),
                "html_sha256": None,
                "html_available": 0,
                "note": f"Unreadable HTML file: {exc}",
            }

    if not raw.strip():
        return {
            "html_status": "empty",
            "html_bytes": int(len(raw)),
            "html_sha256": None,
            "html_available": 0,
            "note": "Archived HTML contains only whitespace.",
        }

    head = raw[:16]
    if any(head.startswith(sig) for sig in _BINARY_SIGNATURES) or b"\x00" in raw[:4096]:
        return {
            "html_status": "invalid",
            "html_bytes": int(len(raw)),
            "html_sha256": None,
            "html_available": 0,
            "note": "Archived file appears to be binary/non-HTML.",
        }

    return {
        "html_status": "available",
        "html_bytes": int(len(raw)),
        "html_sha256": hashlib.sha256(raw).hexdigest(),
        "html_available": 1,
        "note": None,
    }


def validate_and_deduplicate_manifest(
    manifest_df: pd.DataFrame,
    manifest_dir: str,
    quarantine_dir: str,
    *,
    max_html_bytes: int = DEFAULT_MAX_HTML_BYTES,
    max_per_domain: int = DEFAULT_MAX_PER_DOMAIN,
    dedup_html_hashes: bool = True,
) -> dict[str, Any]:
    """
    Validate URLs & archived HTML, quarantine conflicting labels and invalid records,
    deduplicate canonical URLs & identical HTML hashes, and cap samples per registrable_domain.
    """
    if manifest_df.empty:
        raise ValueError("Manifest DataFrame is empty.")

    df = manifest_df.copy().reset_index(drop=True)

    # 1. Inspect disk HTML files safely (bounded thread pool speeds up NTFS/antivirus I/O)
    paths = df["html_path"].tolist()
    total_paths = len(paths)
    html_meta: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        for idx, item in enumerate(
            pool.map(lambda p: inspect_archived_html_file(p, max_bytes=max_html_bytes), paths),
            start=1,
        ):
            html_meta.append(item)
            if total_paths >= 2000 and idx % 2000 == 0:
                print(f"[DEDUP ] Inspected HTML {idx:,}/{total_paths:,} files...")
    meta_df = pd.DataFrame(html_meta)
    for col in ("html_status", "html_bytes", "html_sha256", "html_available", "note"):
        df[col] = meta_df[col]

    quarantined_frames: list[pd.DataFrame] = []

    def _quarantine(mask: pd.Series, reason: str) -> int:
        nonlocal df
        if not mask.any():
            return 0
        q_part = df.loc[mask].copy()
        q_part["quarantine_reason"] = reason
        quarantined_frames.append(q_part)
        df = df.loc[~mask].copy()
        return int(len(q_part))

    # 2. Quarantine invalid labels & invalid URLs & missing domain
    invalid_label_removed = _quarantine(~df["label"].isin([0, 1]), "invalid_label")
    invalid_url_removed = _quarantine(~df["url_valid"].astype(bool) | df["url"].isna(), "invalid_url")
    missing_domain_removed = _quarantine(
        df["registrable_domain"].isna() | (df["registrable_domain"].astype(str).str.strip() == ""),
        "missing_domain",
    )

    # 3. Quarantine conflicting labels on duplicate canonical URLs
    url_label_nunique = df.groupby("url")["label"].nunique()
    conflicting_urls = set(url_label_nunique[url_label_nunique > 1].index)
    conflicting_url_count = _quarantine(df["url"].isin(conflicting_urls), "conflicting_url_label")

    # 4. Quarantine conflicting labels on duplicate HTML SHA-256 hashes
    avail_mask = df["html_sha256"].notna()
    hash_label_nunique = df.loc[avail_mask].groupby("html_sha256")["label"].nunique()
    conflicting_hashes = set(hash_label_nunique[hash_label_nunique > 1].index)
    conflicting_html_count = _quarantine(
        df["html_sha256"].isin(conflicting_hashes),
        "conflicting_html_label",
    )

    # 5. Deduplicate identical canonical URLs (preferring valid archived HTML, deterministic order)
    df = df.sort_values(
        by=["html_available", "html_bytes", "sample_id"],
        ascending=[False, False, True],
    ).reset_index(drop=True)
    dup_url_mask = df.duplicated(subset=["url"], keep="first")
    duplicate_url_count = _quarantine(dup_url_mask, "duplicate_canonical_url")

    # 6. Deduplicate identical HTML SHA-256 hashes (where HTML is available)
    duplicate_html_hash_count = 0
    if dedup_html_hashes and not df.empty:
        has_hash = df["html_sha256"].notna()
        dup_hash_mask = has_hash & df.duplicated(subset=["html_sha256"], keep="first")
        duplicate_html_hash_count = _quarantine(dup_hash_mask, "duplicate_html_sha256")

    # 7. Apply maximum per-domain sample cap (25 per registrable_domain)
    domain_cap_removed = 0
    if max_per_domain > 0 and not df.empty:
        df = df.sort_values(
            by=["registrable_domain", "html_available", "sample_id"],
            ascending=[True, False, True],
        ).reset_index(drop=True)
        rank_in_domain = df.groupby("registrable_domain").cumcount()
        cap_mask = rank_in_domain >= max_per_domain
        domain_cap_removed = _quarantine(cap_mask, f"domain_cap_exceeded_max_{max_per_domain}")

    df = df.sort_values(by=["sample_id"]).reset_index(drop=True)

    quarantine_df = (
        pd.concat(quarantined_frames, ignore_index=True)
        if quarantined_frames
        else pd.DataFrame(columns=list(df.columns) + ["quarantine_reason"])
    )

    clean_paths = save_table(
        df,
        os.path.join(manifest_dir, "clean_manifest.parquet"),
        os.path.join(manifest_dir, "clean_manifest.csv"),
    )
    quarantine_paths = save_table(
        quarantine_df,
        os.path.join(quarantine_dir, "quarantined_samples.parquet"),
        os.path.join(quarantine_dir, "quarantined_samples.csv"),
    )

    html_status_counts_all = meta_df["html_status"].value_counts(dropna=False).to_dict()
    stats = {
        "input_samples": int(len(manifest_df)),
        "clean_samples": int(len(df)),
        "quarantined_total": int(len(quarantine_df)),
        "invalid_label_removed": invalid_label_removed,
        "invalid_url_removed": invalid_url_removed,
        "missing_domain_removed": missing_domain_removed,
        "conflicting_url_label_quarantined": conflicting_url_count,
        "conflicting_html_label_quarantined": conflicting_html_count,
        "duplicate_url_removed": duplicate_url_count,
        "duplicate_html_hash_removed": duplicate_html_hash_count,
        "domain_cap_removed": domain_cap_removed,
        "max_per_domain": max_per_domain,
        "raw_html_status_counts": {str(k): int(v) for k, v in html_status_counts_all.items()},
        "clean_html_available": int((df["html_available"] == 1).sum()) if not df.empty else 0,
        "clean_html_unavailable": int((df["html_available"] == 0).sum()) if not df.empty else 0,
    }

    return {
        "clean_df": df,
        "quarantine_df": quarantine_df,
        "clean_paths": clean_paths,
        "quarantine_paths": quarantine_paths,
        "stats": stats,
    }
