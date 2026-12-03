"""phase3c_robustness.py -- Local explanations, robustness stress tests, error & cross-source SHAP analysis."""

from __future__ import annotations

import os
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from combined_ml.extraction.offline_extractor import CONTENT_FEATURE_NAMES, HTML_FEATURE_NAMES
from combined_ml.explainability.phase3c_shap import (
    extract_phishing_shap,
    predict_phishing_proba,
    summarize_global_shap,
)
from combined_ml.training.baseline_preprocess import DOMAIN_LEXICAL_FEATURES, URL_ONLY_FEATURES
from combined_ml.training.phase3b_tuner import evaluate_probabilities

HTML_AND_CONTENT_COLS: list[str] = [c for c in (HTML_FEATURE_NAMES + CONTENT_FEATURE_NAMES) if c != "html_available"]
COUNT_LIKE_HTML_COLS: list[str] = [
    c for c in HTML_AND_CONTENT_COLS if c not in {"external_link_ratio", "empty_link_ratio"}
]


def explain_local_samples(
    pipeline: Any,
    test_df: pd.DataFrame,
    feature_names: list[str],
    threshold: float,
    *,
    samples_per_quadrant: int = 2,
) -> dict[str, Any]:
    """Select representative TP, FN, TN, FP samples from untouched test predictions and explain via SHAP."""
    X_te = test_df[list(feature_names)].astype(float)
    y_te = test_df["label"].astype(int).values
    p_phish = predict_phishing_proba(pipeline, X_te)
    y_pred = np.where(p_phish >= threshold, 0, 1)

    buckets = {
        "TP_correct_phishing": np.where((y_te == 0) & (y_pred == 0))[0],
        "FN_missed_phishing": np.where((y_te == 0) & (y_pred == 1))[0],
        "TN_correct_legitimate": np.where((y_te == 1) & (y_pred == 1))[0],
        "FP_flagged_legitimate": np.where((y_te == 1) & (y_pred == 0))[0],
    }

    selected_indices: list[tuple[str, int]] = []
    for quad, idxs in buckets.items():
        if len(idxs) == 0:
            continue
        # Pick diverse source/confidence cases deterministically:
        # for TP/TN pick highest confidence; for FN/FP pick clear error + borderline error
        probs = p_phish[idxs]
        if quad == "TP_correct_phishing":
            order = np.argsort(-probs)
        elif quad == "TN_correct_legitimate":
            order = np.argsort(probs)
        elif quad == "FN_missed_phishing":
            order = np.argsort(probs)  # lowest P(phish) on true phishing first, plus another
        else:
            order = np.argsort(-probs)  # highest P(phish) on true legit first

        chosen: list[int] = [int(idxs[order[0]])]
        if samples_per_quadrant > 1 and len(order) > 1:
            mid = order[len(order) // 2]
            if int(idxs[mid]) not in chosen:
                chosen.append(int(idxs[mid]))
        for idx in chosen[:samples_per_quadrant]:
            selected_indices.append((quad, idx))

    idx_only = [idx for _, idx in selected_indices]
    X_sel = X_te.iloc[idx_only]
    shap_out = extract_phishing_shap(pipeline, X_sel, feature_names, verify_additivity=True)

    explanations: list[dict[str, Any]] = []
    for pos, (quad, row_idx) in enumerate(selected_indices):
        row_meta = test_df.iloc[row_idx]
        sv_row = shap_out["shap_values_phish"][pos]
        imp_row = shap_out["X_imputed_df"].iloc[pos]
        raw_row = X_te.iloc[row_idx]
        top_order = np.argsort(-np.abs(sv_row))[:10]

        top_10 = []
        for f_idx in top_order:
            fname = feature_names[f_idx]
            s_val = float(sv_row[f_idx])
            raw_v = raw_row[fname]
            top_10.append(
                {
                    "feature": fname,
                    "raw_value": None if pd.isna(raw_v) else round(float(raw_v), 4),
                    "imputed_value": round(float(imp_row[fname]), 4),
                    "shap_value_phish": round(s_val, 6),
                    "direction": "increases_phishing_probability" if s_val >= 0 else "decreases_phishing_probability",
                }
            )

        actual = int(y_te[row_idx])
        pred = int(y_pred[row_idx])
        explanations.append(
            {
                "quadrant": quad,
                "test_row_index": int(row_idx),
                "sample_id": str(row_meta.get("sample_id", "")),
                "source_dataset": str(row_meta.get("source_dataset", "")),
                "registrable_domain": str(row_meta.get("registrable_domain", "")),
                "actual_class": actual,
                "actual_label_name": "Phishing" if actual == 0 else "Legitimate",
                "predicted_class": pred,
                "predicted_label_name": "Phishing" if pred == 0 else "Legitimate",
                "phishing_probability": round(float(p_phish[row_idx]), 6),
                "expected_value_phish": round(float(shap_out["expected_value_phish"]), 6),
                "top_10_contributors": top_10,
            }
        )

    return {
        "threshold": threshold,
        "selected_samples": explanations,
    }


def save_local_explanation_plot(local_res: dict[str, Any], plots_dir: str) -> str:
    """Plot a 2x2 grid showing one representative TP, FN, TN, and FP local SHAP explanation."""
    os.makedirs(plots_dir, exist_ok=True)
    first_by_quad: dict[str, dict[str, Any]] = {}
    for item in local_res["selected_samples"]:
        if item["quadrant"] not in first_by_quad:
            first_by_quad[item["quadrant"]] = item

    quads = [
        ("TP_correct_phishing", "TP — Correctly Classified Phishing"),
        ("FN_missed_phishing", "FN — Missed Phishing"),
        ("TN_correct_legitimate", "TN — Correctly Classified Legitimate"),
        ("FP_flagged_legitimate", "FP — Legitimate Flagged as Phishing"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.5))
    for ax, (q_key, title) in zip(axes.ravel(), quads):
        item = first_by_quad.get(q_key)
        if not item:
            ax.axis("off")
            continue
        contribs = list(reversed(item["top_10_contributors"]))
        names = [f"{c['feature']} ({c['imputed_value']})" for c in contribs]
        vals = [c["shap_value_phish"] for c in contribs]
        colors = ["#ef4444" if v >= 0 else "#06b6d4" for v in vals]
        ax.barh(names, vals, color=colors, height=0.68)
        ax.axvline(0.0, color="#64748b", linewidth=1.0)
        ax.set_title(
            f"{title}\nSrc={item['source_dataset']} | P(Phish)={item['phishing_probability']:.3f}",
            fontsize=10.5,
        )
        ax.set_xlabel("SHAP Impact on Phishing (0)", fontsize=9)
        ax.grid(axis="x", linestyle="--", alpha=0.3)

    out_path = os.path.join(plots_dir, "local_shap_quadrants.png")
    plt.suptitle("Phase 3C Local SHAP Explanations Across Test Prediction Outcomes", fontsize=13, y=0.99)
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def run_robustness_scenarios(
    pipeline: Any,
    val_df: pd.DataFrame,
    feature_names: list[str],
    threshold: float,
    *,
    random_state: int = 42,
) -> list[dict[str, Any]]:
    """
    Evaluate frozen Phase 3B model on controlled deep copies of validation data.
    Clearly separates realistic missing/empty-HTML conditions from artificial stress tests.
    """
    X_clean = val_df[list(feature_names)].astype(float).copy(deep=True)
    y_val = val_df["label"].astype(int).values

    # Training-realistic upper percentiles (99th percentile on clean validation) for valid stress bounds
    p99 = X_clean.quantile(0.99)
    rng = np.random.default_rng(random_state)

    def _eval_copy(X_mod: pd.DataFrame) -> tuple[dict[str, Any], float]:
        p_mod = predict_phishing_proba(pipeline, X_mod)
        m = evaluate_probabilities(p_mod, y_val, threshold=threshold)
        return m, float(p_mod.mean())

    clean_p = predict_phishing_proba(pipeline, X_clean)
    clean_pred = (clean_p >= threshold).astype(int)
    clean_metrics = evaluate_probabilities(clean_p, y_val, threshold=threshold)

    scenarios: list[tuple[str, str, str, pd.DataFrame]] = []

    # 0. Clean Reference
    scenarios.append(("clean_baseline_val", "baseline", "Unmodified Phase 3B validation split", X_clean))

    # Realistic Missing-Data & HTML Unavailability Scenarios
    X_no_html = X_clean.copy(deep=True)
    X_no_html["html_available"] = 0.0
    for c in HTML_AND_CONTENT_COLS:
        if c in X_no_html.columns:
            X_no_html[c] = np.nan
    scenarios.append(
        (
            "realistic_missing_html_100pct",
            "realistic_missing_data",
            "HTML fetch failed across all pages (html_available=0, 31 HTML/Content features NaN -> imputed)",
            X_no_html,
        )
    )

    X_partial_html = X_clean.copy(deep=True)
    mask_25 = rng.random(len(X_partial_html)) < 0.25
    X_partial_html.loc[mask_25, "html_available"] = 0.0
    for c in HTML_AND_CONTENT_COLS:
        if c in X_partial_html.columns:
            X_partial_html.loc[mask_25, c] = np.nan
    scenarios.append(
        (
            "realistic_missing_html_25pct",
            "realistic_missing_data",
            "25% of live scans fail HTML retrieval (html_available=0, HTML/Content features NaN)",
            X_partial_html,
        )
    )

    X_empty_html = X_clean.copy(deep=True)
    X_empty_html["html_available"] = 1.0
    for c in HTML_AND_CONTENT_COLS:
        if c in X_empty_html.columns:
            X_empty_html[c] = 0.0
    scenarios.append(
        (
            "realistic_empty_html_dom_zeros",
            "realistic_missing_data",
            "Page fetched cleanly (html_available=1) but minimal/empty 0-element DOM",
            X_empty_html,
        )
    )

    X_url_nan_10 = X_clean.copy(deep=True)
    url_nan_cols = ["hostname_length", "path_length", "query_length", "url_shannon_entropy", "tld_length"]
    for c in url_nan_cols:
        m_nan = rng.random(len(X_url_nan_10)) < 0.10
        X_url_nan_10.loc[m_nan, c] = np.nan
    scenarios.append(
        (
            "realistic_partial_url_missing_10pct",
            "realistic_missing_data",
            "10% NaN injected into 5 continuous URL/domain columns to test SimpleImputer robustness",
            X_url_nan_10,
        )
    )

    # Artificial Extreme-Value Stress Tests
    X_long_url = X_clean.copy(deep=True)
    X_long_url["url_length"] = X_long_url["url_length"] + 200.0
    X_long_url["path_length"] = X_long_url["path_length"] + 150.0
    X_long_url["slash_count_path"] = X_long_url["slash_count_path"] + 6.0
    scenarios.append(
        (
            "stress_unusual_long_urls",
            "artificial_stress_test",
            "Extreme URL path inflation (+200 url_length, +150 path_length, +6 slashes)",
            X_long_url,
        )
    )

    X_special_chars = X_clean.copy(deep=True)
    X_special_chars["special_char_count_url"] = X_special_chars["special_char_count_url"] + 15.0
    X_special_chars["query_param_count"] = X_special_chars["query_param_count"] + 8.0
    X_special_chars["query_length"] = X_special_chars["query_length"] + 120.0
    X_special_chars["digit_ratio_url"] = np.clip(X_special_chars["digit_ratio_url"] + 0.25, 0.0, 0.90)
    X_special_chars["url_shannon_entropy"] = X_special_chars["url_shannon_entropy"] + 0.8
    scenarios.append(
        (
            "stress_special_chars_and_queries",
            "artificial_stress_test",
            "Artificial spike in URL special characters, query params, digits, and entropy",
            X_special_chars,
        )
    )

    X_extreme_p99 = X_clean.copy(deep=True)
    for col in ["total_links", "external_resources", "visible_text_length", "hidden_elements", "inline_scripts"]:
        X_extreme_p99[col] = float(p99[col])
    scenarios.append(
        (
            "stress_extreme_valid_dom_p99",
            "artificial_stress_test",
            "Heavy valid DOM footprint setting key HTML/content counts to validation 99th percentile",
            X_extreme_p99,
        )
    )

    results: list[dict[str, Any]] = []
    for name, category, desc, X_mat in scenarios:
        p_cur = predict_phishing_proba(pipeline, X_mat)
        cur_pred = (p_cur >= threshold).astype(int)
        flip_rate = float(np.mean(cur_pred != clean_pred))
        mean_abs_prob_shift = float(np.mean(np.abs(p_cur - clean_p)))
        metrics = evaluate_probabilities(p_cur, y_val, threshold=threshold)
        results.append(
            {
                "scenario": name,
                "category": category,
                "description": desc,
                "mean_phishing_prob": round(float(np.mean(p_cur)), 6),
                "mean_abs_prob_shift_vs_clean": round(mean_abs_prob_shift, 6),
                "prediction_flip_rate_vs_clean": round(flip_rate, 6),
                "metrics": metrics,
                "delta_pr_auc_vs_clean": round(float((metrics["pr_auc"] or 0.0) - (clean_metrics["pr_auc"] or 0.0)), 6),
                "delta_phishing_recall_vs_clean": round(float(metrics["phishing_recall"] - clean_metrics["phishing_recall"]), 6),
                "delta_fpr_vs_clean": round(float(metrics["fpr"] - clean_metrics["fpr"]), 6),
            }
        )
    return results


def save_robustness_plot(robustness_rows: list[dict[str, Any]], plots_dir: str) -> str:
    """Visualize Phishing Recall and FPR across realistic missing-data and artificial stress tests."""
    os.makedirs(plots_dir, exist_ok=True)
    rows = list(reversed(robustness_rows))
    names = [r["scenario"] for r in rows]
    recalls = [r["metrics"]["phishing_recall"] * 100.0 for r in rows]
    fprs = [r["metrics"]["fpr"] * 100.0 for r in rows]

    y_pos = np.arange(len(names))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), sharey=True)
    ax1.barh(y_pos, recalls, color="#06b6d4", height=0.65)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(names, fontsize=9.5)
    ax1.set_xlabel("Phishing Recall (%)", fontsize=10)
    ax1.set_xlim(0, 105)
    ax1.set_title("Phishing Recall Under Perturbations", fontsize=11)
    ax1.grid(axis="x", linestyle="--", alpha=0.35)

    ax2.barh(y_pos, fprs, color="#f97316", height=0.65)
    ax2.set_xlabel("False Positive Rate (%)", fontsize=10)
    ax2.set_title("False Positive Rate Under Perturbations", fontsize=11)
    ax2.grid(axis="x", linestyle="--", alpha=0.35)

    plt.suptitle("Phase 3C Robustness Evaluation (Controlled Validation Perturbations)", fontsize=12.5)
    plt.tight_layout()
    out_path = os.path.join(plots_dir, "robustness_degradation_plot.png")
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def run_test_error_analysis(
    pipeline: Any,
    test_df: pd.DataFrame,
    feature_names: list[str],
    threshold: float,
) -> dict[str, Any]:
    """Post-hoc error analysis of held-out test False Positives and False Negatives (no retuning)."""
    X_te = test_df[list(feature_names)].astype(float)
    y_te = test_df["label"].astype(int).values
    p_phish = predict_phishing_proba(pipeline, X_te)
    y_pred = np.where(p_phish >= threshold, 0, 1)

    fp_mask = (y_te == 1) & (y_pred == 0)
    tn_mask = (y_te == 1) & (y_pred == 1)
    fn_mask = (y_te == 0) & (y_pred == 1)
    tp_mask = (y_te == 0) & (y_pred == 0)

    # Source concentration breakdown
    by_source: dict[str, Any] = {}
    for src, grp in test_df.groupby("source_dataset"):
        idx = grp.index
        pos_in_te = test_df.index.get_indexer(idx)
        m = evaluate_probabilities(p_phish[pos_in_te], y_te[pos_in_te], threshold=threshold)
        cm = m["confusion_matrix_phish_pos"]
        by_source[str(src)] = {
            "samples": int(len(grp)),
            "actual_phishing": int((y_te[pos_in_te] == 0).sum()),
            "actual_legitimate": int((y_te[pos_in_te] == 1).sum()),
            "fp_count": cm["fp_legit_flagged_phish"],
            "fn_count": cm["fn_phish_missed"],
            "fpr": m["fpr"],
            "fnr": m["fnr"],
            "precision": m["precision"],
            "phishing_recall": m["phishing_recall"],
            "pr_auc": m["pr_auc"],
        }

    # Feature median/mean differences comparing FP vs TN and FN vs TP
    X_imp = pd.DataFrame(pipeline.named_steps["imputer"].transform(X_te), columns=feature_names)
    key_feats = [
        "url_length", "path_length", "is_https", "total_links", "external_link_ratio",
        "empty_link_ratio", "total_forms", "password_fields", "inline_scripts",
        "hidden_elements", "visible_text_length", "title_length", "domain_token_in_title",
        "has_meta_description", "button_count", "image_count",
    ]
    fp_vs_tn: list[dict[str, Any]] = []
    fn_vs_tp: list[dict[str, Any]] = []
    for col in key_feats:
        fp_vs_tn.append(
            {
                "feature": col,
                "fp_mean": round(float(X_imp.loc[fp_mask, col].mean()), 4),
                "tn_mean": round(float(X_imp.loc[tn_mask, col].mean()), 4),
                "fp_median": round(float(X_imp.loc[fp_mask, col].median()), 4),
                "tn_median": round(float(X_imp.loc[tn_mask, col].median()), 4),
            }
        )
        fn_vs_tp.append(
            {
                "feature": col,
                "fn_mean": round(float(X_imp.loc[fn_mask, col].mean()), 4),
                "tp_mean": round(float(X_imp.loc[tp_mask, col].mean()), 4),
                "fn_median": round(float(X_imp.loc[fn_mask, col].median()), 4),
                "tp_median": round(float(X_imp.loc[tp_mask, col].median()), 4),
            }
        )

    # SHAP attribution drivers on all FP and all FN errors (exact error counts: ~265 FP, ~164 FN)
    fp_shap = extract_phishing_shap(pipeline, X_te.loc[fp_mask], feature_names, verify_additivity=True)
    fn_shap = extract_phishing_shap(pipeline, X_te.loc[fn_mask], feature_names, verify_additivity=True)

    fp_mean_signed = np.mean(fp_shap["shap_values_phish"], axis=0)
    fn_mean_signed = np.mean(fn_shap["shap_values_phish"], axis=0)

    fp_top_drivers = [
        {"feature": feature_names[i], "mean_shap_pushing_phishing": round(float(fp_mean_signed[i]), 6)}
        for i in np.argsort(-fp_mean_signed)[:12]
    ]
    fn_top_drivers = [
        {"feature": feature_names[i], "mean_shap_pushing_legitimate": round(float(fn_mean_signed[i]), 6)}
        for i in np.argsort(fn_mean_signed)[:12]
    ]

    # Structural patterns on errors
    fp_df_imp = X_imp.loc[fp_mask]
    tn_df_imp = X_imp.loc[tn_mask]
    fn_df_imp = X_imp.loc[fn_mask]
    tp_df_imp = X_imp.loc[tp_mask]

    structural_rates = {
        "fp_low_links_le_5_rate": round(float((fp_df_imp["total_links"] <= 5).mean()), 4),
        "tn_low_links_le_5_rate": round(float((tn_df_imp["total_links"] <= 5).mean()), 4),
        "fp_root_path_rate": round(float((fp_df_imp["path_length"] <= 1).mean()), 4),
        "tn_root_path_rate": round(float((tn_df_imp["path_length"] <= 1).mean()), 4),
        "fp_no_meta_desc_rate": round(float((fp_df_imp["has_meta_description"] == 0).mean()), 4),
        "tn_no_meta_desc_rate": round(float((tn_df_imp["has_meta_description"] == 0).mean()), 4),
        "fn_https_rate": round(float((fn_df_imp["is_https"] == 1).mean()), 4),
        "tp_https_rate": round(float((tp_df_imp["is_https"] == 1).mean()), 4),
        "fn_rich_links_gt_20_rate": round(float((fn_df_imp["total_links"] > 20).mean()), 4),
        "tp_rich_links_gt_20_rate": round(float((tp_df_imp["total_links"] > 20).mean()), 4),
        "fn_domain_in_title_rate": round(float((fn_df_imp["domain_token_in_title"] == 1).mean()), 4),
        "tp_domain_in_title_rate": round(float((tp_df_imp["domain_token_in_title"] == 1).mean()), 4),
    }

    return {
        "total_test_samples": int(len(test_df)),
        "counts": {
            "tp": int(tp_mask.sum()),
            "fn": int(fn_mask.sum()),
            "fp": int(fp_mask.sum()),
            "tn": int(tn_mask.sum()),
        },
        "source_error_breakdown": by_source,
        "fp_vs_tn_feature_comparison": fp_vs_tn,
        "fn_vs_tp_feature_comparison": fn_vs_tp,
        "fp_top_shap_pushers": fp_top_drivers,
        "fn_top_shap_suppressors": fn_top_drivers,
        "structural_error_rates": structural_rates,
    }


def run_cross_source_explainability(
    pipeline: Any,
    val_df: pd.DataFrame,
    feature_names: list[str],
    threshold: float,
    plots_dir: str,
) -> dict[str, Any]:
    """Compare global SHAP importance, feature distributions, and predictions across CompPhish vs Ariyadasa."""
    out: dict[str, Any] = {"sources": {}, "comparison_top_features": []}

    top_map_by_src: dict[str, dict[str, float]] = {}
    for src_name in ("ariyadasa_2021", "compphish_v4"):
        sub_df = val_df[val_df["source_dataset"] == src_name]
        X_sub = sub_df[list(feature_names)].astype(float)
        y_sub = sub_df["label"].astype(int).values
        shap_res = extract_phishing_shap(pipeline, X_sub, feature_names, verify_additivity=True)
        g_sum = summarize_global_shap(
            shap_res["shap_values_phish"], feature_names, X_imputed_df=shap_res["X_imputed_df"]
        )
        metrics = evaluate_probabilities(shap_res["p_phish"], y_sub, threshold=threshold)
        out["sources"][src_name] = {
            "val_samples": int(len(sub_df)),
            "metrics_at_0_50": metrics,
            "top_15_shap": g_sum["top_20_features"][:15],
            "group_contributions": g_sum["group_contributions"],
            "key_feature_means": {
                col: round(float(shap_res["X_imputed_df"][col].mean()), 4)
                for col in [
                    "url_length", "path_length", "slash_count_path", "total_links",
                    "visible_text_length", "external_link_ratio", "is_https", "password_fields",
                ]
            },
        }
        top_map_by_src[src_name] = {r["feature"]: r["mean_abs_shap"] for r in g_sum["all_features_ranked"]}

    # Compare top union of features across sources
    combined_rank = sorted(
        feature_names,
        key=lambda f: max(top_map_by_src["ariyadasa_2021"][f], top_map_by_src["compphish_v4"][f]),
        reverse=True,
    )[:15]

    for col in combined_rank:
        a_val = top_map_by_src["ariyadasa_2021"][col]
        c_val = top_map_by_src["compphish_v4"][col]
        out["comparison_top_features"].append(
            {
                "feature": col,
                "ariyadasa_mean_abs_shap": round(a_val, 6),
                "compphish_mean_abs_shap": round(c_val, 6),
                "abs_diff": round(abs(a_val - c_val), 6),
            }
        )

    # Save comparison grouped horizontal bar plot
    os.makedirs(plots_dir, exist_ok=True)
    plot_rows = list(reversed(out["comparison_top_features"]))
    y_pos = np.arange(len(plot_rows))
    h = 0.36
    fig, ax = plt.subplots(figsize=(11.0, 7.2))
    ax.barh(y_pos + h / 2, [r["ariyadasa_mean_abs_shap"] for r in plot_rows], height=h, color="#06b6d4", label="ariyadasa_2021")
    ax.barh(y_pos - h / 2, [r["compphish_mean_abs_shap"] for r in plot_rows], height=h, color="#f59e0b", label="compphish_v4")
    ax.set_yticks(y_pos)
    ax.set_yticklabels([r["feature"] for r in plot_rows], fontsize=9.5)
    ax.set_xlabel("mean(|SHAP value|) on Validation Samples", fontsize=10)
    ax.set_title("Phase 3C Cross-Source SHAP Reliance: Ariyadasa vs CompPhish", fontsize=12)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.legend(loc="lower right")
    plt.tight_layout()
    plot_path = os.path.join(plots_dir, "cross_source_shap_comparison.png")
    plt.savefig(plot_path, bbox_inches="tight")
    plt.close(fig)
    out["plot_path"] = plot_path
    return out
