"""combine_and_dedup.py -- Combine CompPhish + Ariyadasa manifests, dedup cross-source, and quarantine conflicts.

Preserves Phase 2B artifacts untouched and outputs:
- combined_data/manifests/combined_manifest_v2.{parquet,csv}
- combined_data/manifests/combined_clean_manifest_v2.{parquet,csv}
- combined_data/quarantine/quarantined_samples_v2.{parquet,csv}
"""

from __future__ import annotations

from collections import defaultdict
import hashlib
import os
from typing import Any
import zipfile

import pandas as pd

from combined_ml.adapters.compphish_adapter import save_table
from combined_ml.validation.deduplicate import (
    _BINARY_SIGNATURES,
    DEFAULT_MAX_HTML_BYTES,
    DEFAULT_MAX_PER_DOMAIN,
    inspect_archived_html_file,
)


def _inspect_raw_bytes(raw: bytes, declared_size: int | None = None, max_bytes: int = DEFAULT_MAX_HTML_BYTES) -> dict[str, Any]:
    size = declared_size if declared_size is not None else len(raw)
    if size == 0 or not raw.strip():
        return {
            "html_status": "empty",
            "html_bytes": int(len(raw)),
            "html_sha256": None,
            "html_available": 0,
            "note": "Archived HTML file is empty.",
        }
    if size > max_bytes:
        return {
            "html_status": "oversized",
            "html_bytes": int(size),
            "html_sha256": None,
            "html_available": 0,
            "note": f"Archived HTML ({size:,} bytes) exceeds {max_bytes:,}-byte limit.",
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


def batch_inspect_archived_html(
    html_refs: list[Any],
    *,
    max_bytes: int = DEFAULT_MAX_HTML_BYTES,
    progress_every: int = 10000,
) -> list[dict[str, Any]]:
    """
    Inspect archived HTML files grouped sequentially by zip container for high throughput
    over 95,000+ entries without NTFS file-handle thrashing.
    """
    results: list[dict[str, Any] | None] = [None] * len(html_refs)
    by_zip: dict[str, list[tuple[int, str]]] = defaultdict(list)
    disk_indices: list[tuple[int, Any]] = []

    for idx, ref in enumerate(html_refs):
        if isinstance(ref, str) and ref.startswith("zip://") and "::" in ref:
            zip_path, member = ref[6:].split("::", 1)
            by_zip[zip_path].append((idx, member))
        else:
            disk_indices.append((idx, ref))

    done = 0
    total = len(html_refs)

    for zip_path, items in sorted(by_zip.items()):
        if not os.path.isfile(zip_path):
            for idx, _ in items:
                results[idx] = {
                    "html_status": "missing",
                    "html_bytes": 0,
                    "html_sha256": None,
                    "html_available": 0,
                    "note": "Archived HTML zip container missing on disk.",
                }
            done += len(items)
            continue

        with zipfile.ZipFile(zip_path, "r") as zf:
            for idx, member in items:
                try:
                    info = zf.getinfo(member)
                    size = int(info.file_size)
                    if size == 0:
                        results[idx] = {
                            "html_status": "empty",
                            "html_bytes": 0,
                            "html_sha256": None,
                            "html_available": 0,
                            "note": "Archived HTML file is 0 bytes.",
                        }
                    elif size > max_bytes:
                        results[idx] = {
                            "html_status": "oversized",
                            "html_bytes": size,
                            "html_sha256": None,
                            "html_available": 0,
                            "note": f"Archived HTML ({size:,} bytes) exceeds {max_bytes:,}-byte limit.",
                        }
                    else:
                        with zf.open(info, "r") as zfh:
                            raw = zfh.read()
                        results[idx] = _inspect_raw_bytes(raw, declared_size=size, max_bytes=max_bytes)
                except (KeyError, OSError, zipfile.BadZipFile) as exc:
                    results[idx] = {
                        "html_status": "invalid",
                        "html_bytes": 0,
                        "html_sha256": None,
                        "html_available": 0,
                        "note": f"Unable to read zip HTML entry: {exc}",
                    }
                done += 1
                if progress_every > 0 and done % progress_every == 0:
                    print(f"[DEDUP2] Inspected HTML {done:,}/{total:,} records...", flush=True)

    for idx, ref in disk_indices:
        results[idx] = inspect_archived_html_file(ref if isinstance(ref, str) else None, max_bytes=max_bytes)
        done += 1
        if progress_every > 0 and done % progress_every == 0:
            print(f"[DEDUP2] Inspected HTML {done:,}/{total:,} records...", flush=True)

    return results  # type: ignore[return-value]


def combine_and_deduplicate_v2(
    compphish_manifest: pd.DataFrame,
    ariyadasa_manifest: pd.DataFrame,
    manifest_dir: str,
    quarantine_dir: str,
    *,
    max_html_bytes: int = DEFAULT_MAX_HTML_BYTES,
    max_per_domain: int = DEFAULT_MAX_PER_DOMAIN,
) -> dict[str, Any]:
    """
    Combine CompPhish + Ariyadasa manifests, run cross-source validation & deduplication,
    quarantine conflicts, enforce max_per_domain, and save v2 artifacts.
    """
    common_cols = [
        "sample_id",
        "source_serial",
        "raw_url",
        "url",
        "domain",
        "registrable_domain",
        "url_valid",
        "url_error",
        "collection_timestamp",
        "source_dataset",
        "source_label",
        "label",
        "label_provenance",
        "html_path",
    ]
    c_df = compphish_manifest.copy()
    a_df = ariyadasa_manifest.copy()
    for df_sub in (c_df, a_df):
        for col in common_cols:
            if col not in df_sub.columns:
                df_sub[col] = None

    raw_combined = pd.concat([c_df[common_cols], a_df[common_cols]], ignore_index=True)
    combined_manifest_paths = save_table(
        raw_combined,
        os.path.join(manifest_dir, "combined_manifest_v2.parquet"),
        os.path.join(manifest_dir, "combined_manifest_v2.csv"),
    )

    df = raw_combined.copy()
    html_meta = batch_inspect_archived_html(df["html_path"].tolist(), max_bytes=max_html_bytes)
    meta_df = pd.DataFrame(html_meta)
    for col in ("html_status", "html_bytes", "html_sha256", "html_available", "note"):
        df[col] = meta_df[col]

    quarantined_frames: list[pd.DataFrame] = []
    removal_breakdown: dict[str, dict[str, int]] = {}

    def _quarantine(mask: pd.Series, reason: str) -> int:
        nonlocal df
        if not mask.any():
            removal_breakdown[reason] = {"total": 0}
            return 0
        q_part = df.loc[mask].copy()
        q_part["quarantine_reason"] = reason
        quarantined_frames.append(q_part)
        by_src = {str(k): int(v) for k, v in q_part["source_dataset"].value_counts().to_dict().items()}
        removal_breakdown[reason] = {"total": int(len(q_part)), **by_src}
        df = df.loc[~mask].copy()
        return int(len(q_part))

    # 1. Invalid labels, invalid URLs, missing domain
    _quarantine(~df["label"].isin([0, 1]), "invalid_label")
    _quarantine(~df["url_valid"].astype(bool) | df["url"].isna(), "invalid_url")
    _quarantine(df["registrable_domain"].isna() | (df["registrable_domain"].astype(str).str.strip() == ""), "missing_domain")

    # 2. Cross-source & within-source conflicting labels on identical canonical URL
    url_nunique = df.groupby("url")["label"].nunique()
    conflicting_urls = set(url_nunique[url_nunique > 1].index)
    _quarantine(df["url"].isin(conflicting_urls), "conflicting_url_label")

    # 3. Cross-source & within-source conflicting labels on identical HTML SHA-256
    avail_mask = df["html_sha256"].notna()
    hash_nunique = df.loc[avail_mask].groupby("html_sha256")["label"].nunique()
    conflicting_hashes = set(hash_nunique[hash_nunique > 1].index)
    _quarantine(df["html_sha256"].isin(conflicting_hashes), "conflicting_html_label")

    # 4. Duplicate canonical URLs (prefer rows with available HTML, then latest/deterministic ID)
    df = df.sort_values(
        by=["html_available", "html_bytes", "sample_id"],
        ascending=[False, False, True],
    ).reset_index(drop=True)
    _quarantine(df.duplicated(subset=["url"], keep="first"), "duplicate_canonical_url")

    # 5. Duplicate HTML SHA-256 hashes (where HTML is available)
    has_hash = df["html_sha256"].notna()
    _quarantine(has_hash & df.duplicated(subset=["html_sha256"], keep="first"), "duplicate_html_sha256")

    # 6. Per-domain sample cap (max_per_domain=25)
    # Sort deterministically balancing by source when keeping up to cap so neither source gets starved accidentally
    if max_per_domain > 0 and not df.empty:
        df = df.sort_values(
            by=["registrable_domain", "html_available", "sample_id"],
            ascending=[True, False, True],
        ).reset_index(drop=True)
        rank_in_dom = df.groupby("registrable_domain").cumcount()
        _quarantine(rank_in_dom >= max_per_domain, f"domain_cap_exceeded_max_{max_per_domain}")

    df = df.sort_values(by=["sample_id"]).reset_index(drop=True)

    quarantine_df = (
        pd.concat(quarantined_frames, ignore_index=True)
        if quarantined_frames
        else pd.DataFrame(columns=list(df.columns) + ["quarantine_reason"])
    )

    clean_paths = save_table(
        df,
        os.path.join(manifest_dir, "combined_clean_manifest_v2.parquet"),
        os.path.join(manifest_dir, "combined_clean_manifest_v2.csv"),
    )
    quarantine_paths = save_table(
        quarantine_df,
        os.path.join(quarantine_dir, "quarantined_samples_v2.parquet"),
        os.path.join(quarantine_dir, "quarantined_samples_v2.csv"),
    )

    html_status_by_source: dict[str, dict[str, int]] = {}
    for src, grp in raw_combined.assign(html_status=meta_df["html_status"]).groupby("source_dataset"):
        html_status_by_source[str(src)] = {str(k): int(v) for k, v in grp["html_status"].value_counts().to_dict().items()}

    stats = {
        "raw_combined_total": int(len(raw_combined)),
        "clean_retained_total": int(len(df)),
        "quarantined_total": int(len(quarantine_df)),
        "max_per_domain": max_per_domain,
        "removal_breakdown_by_reason_and_source": removal_breakdown,
        "raw_html_status_counts": {str(k): int(v) for k, v in meta_df["html_status"].value_counts().to_dict().items()},
        "raw_html_status_by_source": html_status_by_source,
        "combined_manifest_paths": combined_manifest_paths,
        "clean_paths": clean_paths,
        "quarantine_paths": quarantine_paths,
    }

    return {
        "raw_combined_df": raw_combined,
        "clean_df": df,
        "quarantine_df": quarantine_df,
        "stats": stats,
    }
