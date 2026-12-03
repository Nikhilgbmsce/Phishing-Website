"""quality_report.py -- Generates machine-readable quality_report.json and readable quality_report.md."""

from __future__ import annotations

import json
import os
from typing import Any

import numpy as np
import pandas as pd

from combined_ml.extraction.offline_extractor import COMBINED_CORE_FEATURES


def generate_quality_reports(
    *,
    adapter_stats: dict[str, Any],
    dedup_stats: dict[str, Any],
    extract_stats: dict[str, Any],
    combined_df: pd.DataFrame,
    reports_dir: str,
) -> dict[str, Any]:
    """Compute strict dataset quality & bias metrics and write JSON + Markdown reports."""
    os.makedirs(reports_dir, exist_ok=True)

    n_rows = int(len(combined_df))
    phishing_rows = int((combined_df["label"] == 0).sum()) if n_rows else 0
    legit_rows = int((combined_df["label"] == 1).sum()) if n_rows else 0

    with_html = int((combined_df["html_available"] == 1).sum()) if n_rows else 0
    without_html = int((combined_df["html_available"] == 0).sum()) if n_rows else 0

    html_by_class: dict[str, dict[str, int]] = {}
    for cls_val, cls_name in ((0, "phishing"), (1, "legitimate")):
        sub = combined_df.loc[combined_df["label"] == cls_val] if n_rows else combined_df
        avail = int((sub["html_available"] == 1).sum()) if len(sub) else 0
        unavail = int((sub["html_available"] == 0).sum()) if len(sub) else 0
        html_by_class[cls_name] = {
            "total": int(len(sub)),
            "html_available": avail,
            "html_unavailable": unavail,
            "html_available_pct": round((avail / len(sub) * 100.0), 2) if len(sub) else 0.0,
        }

    # Unique registrable domains & per-domain distribution
    dom_counts = combined_df["registrable_domain"].value_counts() if n_rows else pd.Series(dtype=int)
    unique_domains = int(len(dom_counts))
    domain_dist = {
        "unique_registrable_domains": unique_domains,
        "min_samples_per_domain": int(dom_counts.min()) if unique_domains else 0,
        "median_samples_per_domain": float(round(float(dom_counts.median()), 2)) if unique_domains else 0.0,
        "mean_samples_per_domain": float(round(float(dom_counts.mean()), 2)) if unique_domains else 0.0,
        "p95_samples_per_domain": float(round(float(np.percentile(dom_counts.values, 95)), 2)) if unique_domains else 0.0,
        "max_samples_per_domain": int(dom_counts.max()) if unique_domains else 0,
        "top_10_domains": [
            {"domain": str(dom), "count": int(cnt)}
            for dom, cnt in dom_counts.head(10).items()
        ],
    }

    # Missing-value percentage for all 55 schema features
    missing_pct_by_feature = {
        feat: round(float(combined_df[feat].isna().mean() * 100.0), 3) if n_rows else 0.0
        for feat in COMBINED_CORE_FEATURES
    }

    # Class distribution by source_dataset
    class_by_source: dict[str, dict[str, int]] = {}
    if n_rows:
        for src, grp in combined_df.groupby("source_dataset"):
            class_by_source[str(src)] = {
                "total": int(len(grp)),
                "phishing_0": int((grp["label"] == 0).sum()),
                "legitimate_1": int((grp["label"] == 1).sum()),
            }

    # Potential bias diagnostics
    bias_warnings: list[str] = []
    if n_rows:
        p_avail_0 = html_by_class["phishing"]["html_available_pct"]
        p_avail_1 = html_by_class["legitimate"]["html_available_pct"]
        if abs(p_avail_0 - p_avail_1) > 10.0:
            bias_warnings.append(
                f"HTML availability imbalance between classes: Phishing={p_avail_0:.1f}% vs Legitimate={p_avail_1:.1f}%."
            )

        # URL length & root-path landing page comparison
        phish_root_pct = float((combined_df.loc[combined_df["label"] == 0, "path_length"] <= 1).mean() * 100.0) if phishing_rows else 0.0
        legit_root_pct = float((combined_df.loc[combined_df["label"] == 1, "path_length"] <= 1).mean() * 100.0) if legit_rows else 0.0
        if abs(legit_root_pct - phish_root_pct) > 20.0:
            bias_warnings.append(
                f"Root-path ('/') landing-page bias detected: {legit_root_pct:.1f}% of Legitimate URLs vs "
                f"{phish_root_pct:.1f}% of Phishing URLs have path_length <= 1 (expected when top-site homepages are paired against deep phishing paths)."
            )

        phish_url_mean = float(combined_df.loc[combined_df["label"] == 0, "url_length"].mean()) if phishing_rows else 0.0
        legit_url_mean = float(combined_df.loc[combined_df["label"] == 1, "url_length"].mean()) if legit_rows else 0.0
        if abs(phish_url_mean - legit_url_mean) > 15.0:
            bias_warnings.append(
                f"Mean URL length disparity: Phishing={phish_url_mean:.1f} chars vs Legitimate={legit_url_mean:.1f} chars."
            )

        imbalance_ratio = max(phishing_rows, legit_rows) / max(1, min(phishing_rows, legit_rows))
        if imbalance_ratio > 1.5:
            bias_warnings.append(
                f"Class imbalance ratio {imbalance_ratio:.2f}:1 ({phishing_rows} phishing vs {legit_rows} legitimate)."
            )

    raw_html_counts = dedup_stats.get("raw_html_status_counts", {})
    report = {
        "discovered_samples": {
            "total_discovered": int(adapter_stats.get("total_discovered", 0)),
            "discovered_phishing": int(adapter_stats.get("phishing_count", 0)),
            "discovered_legitimate": int(adapter_stats.get("legitimate_count", 0)),
            "discovered_paired_html": int(adapter_stats.get("paired_html_count", 0)),
            "indexed_html_files_on_disk": int(adapter_stats.get("indexed_html_files", 0)),
            "source_file": adapter_stats.get("source_file"),
        },
        "validation_and_deduplication": {
            "clean_retained_samples": int(dedup_stats.get("clean_samples", 0)),
            "quarantined_or_removed_total": int(dedup_stats.get("quarantined_total", 0)),
            "url_validation_failures": int(dedup_stats.get("invalid_url_removed", 0)),
            "invalid_label_failures": int(dedup_stats.get("invalid_label_removed", 0)),
            "missing_domain_failures": int(dedup_stats.get("missing_domain_removed", 0)),
            "duplicate_url_counts": int(dedup_stats.get("duplicate_url_removed", 0)),
            "duplicate_html_hash_counts": int(dedup_stats.get("duplicate_html_hash_removed", 0)),
            "conflicting_url_label_counts": int(dedup_stats.get("conflicting_url_label_quarantined", 0)),
            "conflicting_html_label_counts": int(dedup_stats.get("conflicting_html_label_quarantined", 0)),
            "domain_cap_removed": int(dedup_stats.get("domain_cap_removed", 0)),
            "max_per_domain": int(dedup_stats.get("max_per_domain", 25)),
            "raw_html_status_counts": raw_html_counts,
        },
        "extraction_summary": {
            "successfully_extracted_rows": int(extract_stats.get("extracted_rows", 0)),
            "feature_count": int(extract_stats.get("feature_count", len(COMBINED_CORE_FEATURES))),
            "successfully_parsed_html": with_html,
            "samples_without_html": without_html,
            "html_parsing_failures": int(extract_stats.get("html_parse_failures", 0)),
            "url_feature_extraction_failures": int(extract_stats.get("url_extraction_failures", 0)),
        },
        "final_class_distribution": {
            "total": n_rows,
            "phishing_0": phishing_rows,
            "legitimate_1": legit_rows,
        },
        "html_availability_by_class": html_by_class,
        "class_distribution_by_source": class_by_source,
        "domain_distribution": domain_dist,
        "missing_value_percentage_by_feature": missing_pct_by_feature,
        "potential_dataset_biases": bias_warnings,
    }

    json_path = os.path.join(reports_dir, "quality_report.json")
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)

    # Readable Markdown quality summary
    md_lines = [
        "# Combined Dataset Quality Report (Phase 2B — CompPhish)",
        "",
        "## 1. Sample Accounting",
        f"- **Source File:** `{report['discovered_samples']['source_file']}`",
        f"- **Total Discovered Samples:** {report['discovered_samples']['total_discovered']:,} "
        f"(Phishing=`{report['discovered_samples']['discovered_phishing']:,}`, Legitimate=`{report['discovered_samples']['discovered_legitimate']:,}`)",
        f"- **Paired HTML Files Found:** {report['discovered_samples']['discovered_paired_html']:,} "
        f"(`{report['discovered_samples']['indexed_html_files_on_disk']:,}` files indexed on disk)",
        f"- **Clean Retained Samples:** {report['final_class_distribution']['total']:,} "
        f"(Phishing=`{phishing_rows:,}`, Legitimate=`{legit_rows:,}`)",
        f"- **With Parsed HTML (`html_available=1`):** {with_html:,}",
        f"- **Without HTML (`html_available=0`):** {without_html:,}",
        "",
        "## 2. Validation, Deduplication & Quarantine",
        f"- **Total Quarantined / Removed:** {dedup_stats.get('quarantined_total', 0):,}",
        f"- **URL Validation Failures:** {dedup_stats.get('invalid_url_removed', 0):,}",
        f"- **Duplicate Canonical URLs:** {dedup_stats.get('duplicate_url_removed', 0):,}",
        f"- **Duplicate HTML SHA-256 Hashes:** {dedup_stats.get('duplicate_html_hash_removed', 0):,}",
        f"- **Conflicting URL Labels:** {dedup_stats.get('conflicting_url_label_quarantined', 0):,}",
        f"- **Conflicting HTML Hash Labels:** {dedup_stats.get('conflicting_html_label_quarantined', 0):,}",
        f"- **Domain Cap (`max={dedup_stats.get('max_per_domain', 25)}`) Removed:** {dedup_stats.get('domain_cap_removed', 0):,}",
        f"- **HTML Parsing Failures During Extraction:** {extract_stats.get('html_parse_failures', 0):,}",
        "",
        "## 3. Domain Distribution",
        f"- **Unique Registrable Domains (`eTLD+1`):** {unique_domains:,}",
        f"- **Samples per Domain:** min=`{domain_dist['min_samples_per_domain']}`, median=`{domain_dist['median_samples_per_domain']}`, "
        f"mean=`{domain_dist['mean_samples_per_domain']}`, p95=`{domain_dist['p95_samples_per_domain']}`, max=`{domain_dist['max_samples_per_domain']}`",
        "",
        "## 4. HTML Availability by Class",
        "| Class | Total | HTML Available | HTML Unavailable | Available % |",
        "| :--- | :---: | :---: | :---: | :---: |",
        f"| Phishing (`0`) | {html_by_class['phishing']['total']:,} | {html_by_class['phishing']['html_available']:,} | {html_by_class['phishing']['html_unavailable']:,} | {html_by_class['phishing']['html_available_pct']:.2f}% |",
        f"| Legitimate (`1`) | {html_by_class['legitimate']['total']:,} | {html_by_class['legitimate']['html_available']:,} | {html_by_class['legitimate']['html_unavailable']:,} | {html_by_class['legitimate']['html_available_pct']:.2f}% |",
        "",
        "## 5. Potential Dataset Bias Diagnostics",
    ]
    if bias_warnings:
        for w in bias_warnings:
            md_lines.append(f"- **Warning:** {w}")
    else:
        md_lines.append("- No major class/HTML/path bias thresholds triggered.")

    md_lines.extend([
        "",
        "## 6. Missing-Value Percentage Across All 55 Features",
        "| Feature | Missing % | Feature | Missing % |",
        "| :--- | :---: | :--- | :---: |",
    ])
    feat_items = list(missing_pct_by_feature.items())
    for i in range(0, len(feat_items), 2):
        f1, p1 = feat_items[i]
        if i + 1 < len(feat_items):
            f2, p2 = feat_items[i + 1]
            md_lines.append(f"| `{f1}` | {p1:.2f}% | `{f2}` | {p2:.2f}% |")
        else:
            md_lines.append(f"| `{f1}` | {p1:.2f}% | — | — |")

    md_path = os.path.join(reports_dir, "quality_report.md")
    with open(md_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(md_lines) + "\n")

    return {"report": report, "json_path": json_path, "md_path": md_path}
