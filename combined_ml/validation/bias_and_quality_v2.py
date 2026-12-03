"""bias_and_quality_v2.py -- Comprehensive quality, bias, source-shift, and missingness audit for v2."""

from __future__ import annotations

import json
import os
from typing import Any

import numpy as np
import pandas as pd

from combined_ml.extraction.offline_extractor import COMBINED_CORE_FEATURES


def _path_and_url_stats(df: pd.DataFrame) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for label_val, name in ((0, "phishing"), (1, "legitimate")):
        sub = df.loc[df["label"] == label_val]
        if sub.empty:
            out[name] = {}
            continue
        root_pct = float((sub["path_length"] <= 1).mean() * 100.0)
        has_query_pct = float((sub["query_param_count"] > 0).mean() * 100.0)
        out[name] = {
            "count": int(len(sub)),
            "root_path_pct": round(root_pct, 2),
            "interior_path_pct": round(100.0 - root_pct, 2),
            "mean_path_length": round(float(sub["path_length"].mean()), 2),
            "median_path_length": round(float(sub["path_length"].median()), 2),
            "has_query_pct": round(has_query_pct, 2),
            "mean_query_length": round(float(sub["query_length"].mean()), 2),
            "mean_url_length": round(float(sub["url_length"].mean()), 2),
            "median_url_length": round(float(sub["url_length"].median()), 2),
        }
    return out


def _univariate_source_vs_label_audit(df: pd.DataFrame) -> list[dict[str, Any]]:
    """
    Identify features whose standardized shift across `source_dataset` inside the SAME class
    rivals or exceeds their phishing-vs-legitimate signal (dataset-artifact diagnostic).
    """
    if df["source_dataset"].nunique() < 2:
        return []

    findings: list[dict[str, Any]] = []
    sources = sorted(df["source_dataset"].unique())
    s0, s1 = sources[0], sources[1]

    for feat in COMBINED_CORE_FEATURES:
        if feat == "html_available":
            continue
        vals = df[feat].dropna()
        if len(vals) < 100 or float(vals.std()) == 0.0:
            continue
        global_std = float(vals.std())

        p_mean = df.loc[df["label"] == 0, feat].mean()
        l_mean = df.loc[df["label"] == 1, feat].mean()
        label_effect_d = abs(float(p_mean - l_mean)) / global_std

        # Source difference holding class fixed (specifically Legitimate class, where DataForSEO vs Google/Ebbu differs)
        l_s0 = df.loc[(df["label"] == 1) & (df["source_dataset"] == s0), feat].mean()
        l_s1 = df.loc[(df["label"] == 1) & (df["source_dataset"] == s1), feat].mean()
        source_shift_legit_d = abs(float(l_s0 - l_s1)) / global_std if pd.notna(l_s0) and pd.notna(l_s1) else 0.0

        p_s0 = df.loc[(df["label"] == 0) & (df["source_dataset"] == s0), feat].mean()
        p_s1 = df.loc[(df["label"] == 0) & (df["source_dataset"] == s1), feat].mean()
        source_shift_phish_d = abs(float(p_s0 - p_s1)) / global_std if pd.notna(p_s0) and pd.notna(p_s1) else 0.0

        max_src_shift = max(source_shift_legit_d, source_shift_phish_d)
        findings.append({
            "feature": feat,
            "label_effect_d": round(label_effect_d, 3),
            "source_shift_legit_d": round(source_shift_legit_d, 3),
            "source_shift_phish_d": round(source_shift_phish_d, 3),
            "source_to_label_ratio": round(max_src_shift / max(0.05, label_effect_d), 2),
        })

    findings.sort(key=lambda x: x["source_shift_legit_d"], reverse=True)
    return findings[:15]


def generate_v2_quality_and_bias_report(
    *,
    compphish_adapter_stats: dict[str, Any],
    ariyadasa_adapter_stats: dict[str, Any],
    dedup_v2_stats: dict[str, Any],
    extract_v2_stats: dict[str, Any],
    combined_v2_df: pd.DataFrame,
    v1_df: pd.DataFrame | None,
    reports_dir: str,
) -> dict[str, Any]:
    """Produce combined_quality_report.json and combined_quality_report.md for Phase 2C."""
    os.makedirs(reports_dir, exist_ok=True)
    n_rows = int(len(combined_v2_df))
    phish_n = int((combined_v2_df["label"] == 0).sum()) if n_rows else 0
    legit_n = int((combined_v2_df["label"] == 1).sum()) if n_rows else 0
    with_html = int((combined_v2_df["html_available"] == 1).sum()) if n_rows else 0
    without_html = int((combined_v2_df["html_available"] == 0).sum()) if n_rows else 0

    # Source breakdown
    by_source: dict[str, Any] = {}
    for src, grp in combined_v2_df.groupby("source_dataset"):
        s_phish = int((grp["label"] == 0).sum())
        s_legit = int((grp["label"] == 1).sum())
        s_html = int((grp["html_available"] == 1).sum())
        ts_nonnull = int(grp["collection_timestamp"].notna().sum())
        by_source[str(src)] = {
            "total": int(len(grp)),
            "phishing_0": s_phish,
            "legitimate_1": s_legit,
            "phishing_pct": round(s_phish / len(grp) * 100.0, 2) if len(grp) else 0.0,
            "unique_domains": int(grp["registrable_domain"].nunique()),
            "html_available": s_html,
            "html_available_pct": round(s_html / len(grp) * 100.0, 2) if len(grp) else 0.0,
            "valid_timestamp_rows": ts_nonnull,
            "path_and_url_bias": _path_and_url_stats(grp),
        }

    # Missingness by class and source
    missing_overall = {
        feat: round(float(combined_v2_df[feat].isna().mean() * 100.0), 3) if n_rows else 0.0
        for feat in COMBINED_CORE_FEATURES
    }
    html_avail_by_class = {}
    for c_val, c_name in ((0, "phishing"), (1, "legitimate")):
        sub = combined_v2_df.loc[combined_v2_df["label"] == c_val]
        avail = int((sub["html_available"] == 1).sum())
        html_avail_by_class[c_name] = {
            "total": int(len(sub)),
            "html_available": avail,
            "html_unavailable": int(len(sub) - avail),
            "html_available_pct": round(avail / max(1, len(sub)) * 100.0, 2),
        }

    # Domain stats
    dom_counts = combined_v2_df["registrable_domain"].value_counts()
    domain_stats = {
        "unique_registrable_domains": int(len(dom_counts)),
        "min_per_domain": int(dom_counts.min()) if len(dom_counts) else 0,
        "median_per_domain": float(round(float(dom_counts.median()), 2)) if len(dom_counts) else 0.0,
        "mean_per_domain": float(round(float(dom_counts.mean()), 2)) if len(dom_counts) else 0.0,
        "p95_per_domain": float(round(float(np.percentile(dom_counts.values, 95)), 2)) if len(dom_counts) else 0.0,
        "max_per_domain": int(dom_counts.max()) if len(dom_counts) else 0,
        "top_10_domains": [{"domain": str(k), "count": int(v)} for k, v in dom_counts.head(10).items()],
    }

    # Path bias comparison v1 (CompPhish only) vs v2 (Combined)
    v2_path_bias = _path_and_url_stats(combined_v2_df)
    v1_path_bias = _path_and_url_stats(v1_df) if v1_df is not None and not v1_df.empty else None

    # Source leakage & artifact analysis
    top_source_shifts = _univariate_source_vs_label_audit(combined_v2_df)
    imbalance_ratio = round(max(phish_n, legit_n) / max(1, min(phish_n, legit_n)), 2)

    # Check if source_dataset alone correlates with label
    src_probs = {
        src: round(vals["phishing_pct"], 2)
        for src, vals in by_source.items()
    }

    recommendations = [
        f"Overall class ratio is {imbalance_ratio}:1 ({phish_n:,} phishing vs {legit_n:,} legitimate); use training-fold class_weight='balanced' / scale_pos_weight={round(legit_n/max(1,phish_n), 2)} instead of oversampling or synthetic duplication.",
        "Exclude `source_dataset` and `collection_timestamp` from the ML X feature matrix so classifiers cannot memorize source collection rates.",
        "Run Phase 3 training ablations comparing (a) Full 55 features vs (b) HTML+Content-heavy features without `url_length`/`path_length` to verify the model learns true phishing mechanics rather than DataForSEO homepage-vs-deep-URL bias.",
        "Evaluate strictly on domain-grouped splits (StratifiedGroupKFold by `registrable_domain`) AND report within-source vs cross-source generalization separately.",
    ]

    report = {
        "sources_ingested": {
            "compphish_v4": compphish_adapter_stats,
            "ariyadasa_2021": ariyadasa_adapter_stats,
        },
        "deduplication_and_quarantine": dedup_v2_stats,
        "extraction_summary": extract_v2_stats,
        "final_combined_v2": {
            "total_rows": n_rows,
            "phishing_0": phish_n,
            "legitimate_1": legit_n,
            "phishing_pct": round(phish_n / max(1, n_rows) * 100.0, 2),
            "legitimate_pct": round(legit_n / max(1, n_rows) * 100.0, 2),
            "class_imbalance_ratio_legit_to_phish": round(legit_n / max(1, phish_n), 2),
            "html_available": with_html,
            "html_unavailable": without_html,
            "html_available_pct": round(with_html / max(1, n_rows) * 100.0, 2),
        },
        "class_distribution_by_source": by_source,
        "html_availability_by_class": html_avail_by_class,
        "domain_distribution": domain_stats,
        "url_path_bias_comparison": {
            "v1_compphish_only": v1_path_bias,
            "v2_combined": v2_path_bias,
        },
        "source_bias_and_drift_diagnostics": {
            "phishing_rate_by_source_pct": src_probs,
            "top_cross_source_shifted_features": top_source_shifts,
        },
        "missing_value_percentage_by_feature": missing_overall,
        "training_recommendations": recommendations,
    }

    json_path = os.path.join(reports_dir, "combined_quality_report.json")
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)

    md_lines = [
        "# Phase 2C Combined Dataset Quality & Bias Report (`combined_features_v2`)",
        "",
        "## 1. Combined Sample Accounting",
        f"- **Raw Combined Records:** {dedup_v2_stats['raw_combined_total']:,} "
        f"(CompPhish=`{compphish_adapter_stats['total_discovered']:,}` + Ariyadasa=`{ariyadasa_adapter_stats['total_discovered']:,}`)",
        f"- **Quarantined / Removed Total:** {dedup_v2_stats['quarantined_total']:,}",
        f"- **Final Clean `combined_features_v2`:** **{n_rows:,} rows × {len(COMBINED_CORE_FEATURES)} features**",
        f"  - **Phishing (`0`):** `{phish_n:,}` ({report['final_combined_v2']['phishing_pct']}%)",
        f"  - **Legitimate (`1`):** `{legit_n:,}` ({report['final_combined_v2']['legitimate_pct']}%) | Ratio=`{report['final_combined_v2']['class_imbalance_ratio_legit_to_phish']}:1`",
        f"  - **HTML Available (`1`):** `{with_html:,}` ({report['final_combined_v2']['html_available_pct']}%) | Unavailable (`0`): `{without_html:,}`",
        f"- **Unique Registrable Domains (`eTLD+1`):** `{domain_stats['unique_registrable_domains']:,}` (max `{domain_stats['max_per_domain']}`/domain)",
        "",
        "## 2. Source Breakdown",
        "| Source Dataset | Clean Rows | Phishing (`0`) | Legitimate (`1`) | Phishing % | HTML Available % | Unique Domains |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for src, vals in by_source.items():
        md_lines.append(
            f"| `{src}` | {vals['total']:,} | {vals['phishing_0']:,} | {vals['legitimate_1']:,} | "
            f"{vals['phishing_pct']:.2f}% | {vals['html_available_pct']:.2f}% | {vals['unique_domains']:,} |"
        )

    md_lines.extend([
        "",
        "## 3. URL Path Bias: Phase 2B (`v1`) vs. Phase 2C Combined (`v2`)",
    ])
    if v1_path_bias:
        md_lines.append(
            f"- **Legitimate Root-Path (`path_length <= 1`) %:** `{v1_path_bias['legitimate']['root_path_pct']:.2f}%` (`v1`) → **`{v2_path_bias['legitimate']['root_path_pct']:.2f}%` (`v2`)**"
        )
        md_lines.append(
            f"- **Legitimate Mean Path Length:** `{v1_path_bias['legitimate']['mean_path_length']}` chars (`v1`) → **`{v2_path_bias['legitimate']['mean_path_length']}` chars (`v2`)**"
        )
        md_lines.append(
            f"- **Legitimate Mean URL Length:** `{v1_path_bias['legitimate']['mean_url_length']}` chars (`v1`) vs Phishing `{v1_path_bias['phishing']['mean_url_length']}` (`v1`) → "
            f"**Legitimate `{v2_path_bias['legitimate']['mean_url_length']}` vs Phishing `{v2_path_bias['phishing']['mean_url_length']}` (`v2`)**"
        )

    md_lines.extend([
        "",
        "## 4. Top Source-Shifted Features (Legitimate Class Across CompPhish vs. Ariyadasa)",
        "| Feature | Label Effect (`|d|`) | Legit Shift Across Sources (`|d|`) | Ratio |",
        "| :--- | :---: | :---: | :---: |",
    ])
    for item in top_source_shifts[:10]:
        md_lines.append(
            f"| `{item['feature']}` | {item['label_effect_d']:.3f} | {item['source_shift_legit_d']:.3f} | {item['source_to_label_ratio']:.2f} |"
        )

    md_lines.extend(["", "## 5. Recommendations for Phase 3 Model Training"])
    for rec in recommendations:
        md_lines.append(f"- {rec}")

    md_path = os.path.join(reports_dir, "combined_quality_report.md")
    with open(md_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(md_lines) + "\n")

    return {"report": report, "json_path": json_path, "md_path": md_path}
