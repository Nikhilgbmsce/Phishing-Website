"""phase3c_shap.py -- Frozen Phase 3B LightGBM loader, class-0 SHAP extraction, and plots."""

from __future__ import annotations

import hashlib
import json
import os
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from combined_ml.training.baseline_preprocess import prepare_feature_matrix
from combined_ml.training.phase3b_analysis import feature_category_map

CATEGORY_DISPLAY_NAMES: dict[str, str] = {
    "URL": "URL features",
    "Domain": "Domain features",
    "HTML": "HTML structure features",
    "Content": "Website content features",
}


def compute_file_sha256(path: str) -> str:
    """Compute SHA-256 digest of a file for strict read-only preservation checks."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_frozen_phase3b_bundle(project_root: str) -> dict[str, Any]:
    """Load the frozen Phase 3B LightGBM pipeline, exact 55 features, and 0.50 threshold."""
    model_path = os.path.join(
        project_root, "combined_ml", "models", "phase3b", "selected_phase3b_candidate.joblib"
    )
    feat_path = os.path.join(
        project_root, "combined_ml", "results", "phase3b", "selected_features.json"
    )
    thresh_path = os.path.join(
        project_root, "combined_ml", "results", "phase3b", "threshold_config.json"
    )

    with open(feat_path, "r", encoding="utf-8") as fh:
        feat_cfg = json.load(fh)
    with open(thresh_path, "r", encoding="utf-8") as fh:
        thresh_cfg = json.load(fh)

    pipeline = joblib.load(model_path)
    features = list(feat_cfg["features"])
    threshold = float(thresh_cfg["frozen_threshold"])
    clf = pipeline.named_steps["clf"]
    classes = list(getattr(clf, "classes_", [0, 1]))
    if 0 not in classes:
        raise ValueError(f"Expected label 0 (Phishing) in classifier classes_, found {classes}")

    return {
        "pipeline": pipeline,
        "features": features,
        "threshold": threshold,
        "phish_class_index": classes.index(0),
        "hashes": {
            "selected_phase3b_candidate.joblib": compute_file_sha256(model_path),
            "selected_features.json": compute_file_sha256(feat_path),
            "threshold_config.json": compute_file_sha256(thresh_path),
        },
        "paths": {
            "model_path": model_path,
            "feat_path": feat_path,
            "thresh_path": thresh_path,
        },
    }


def predict_phishing_proba(pipeline: Any, X_df: pd.DataFrame) -> np.ndarray:
    """Return P(y == 0 | X) explicitly indexed by clf.classes_.index(0)."""
    clf = pipeline.named_steps["clf"]
    classes = list(clf.classes_)
    phish_idx = classes.index(0)
    proba = pipeline.predict_proba(X_df)
    return np.clip(proba[:, phish_idx], 0.0, 1.0)


def extract_phishing_shap(
    pipeline: Any,
    X_df: pd.DataFrame,
    feature_names: list[str],
    *,
    verify_additivity: bool = True,
) -> dict[str, Any]:
    """
    Compute TreeExplainer SHAP values oriented strictly toward Label 0 (Phishing).

    In binary LightGBM with classes_=[0, 1], LightGBM's raw margin is log-odds(class 1 = Legitimate),
    so shap.TreeExplainer returns SHAP attributions for class 1 unless indexed/negated.
    This helper verifies the exact probability equation:
      sigmoid(expected_value_phish + sum(shap_phish[i])) == P(y == 0 | x_i)
    """
    X_ordered = X_df[list(feature_names)].astype(float)
    imputer = pipeline.named_steps["imputer"]
    clf = pipeline.named_steps["clf"]

    X_imp_arr = imputer.transform(X_ordered)
    X_imp_df = pd.DataFrame(X_imp_arr, columns=list(feature_names), index=X_ordered.index)
    p_phish = predict_phishing_proba(pipeline, X_ordered)

    explainer = shap.TreeExplainer(clf)
    raw_sv = explainer.shap_values(X_imp_arr)
    raw_ev = explainer.expected_value

    if isinstance(raw_sv, list):
        # Legacy list format: [class_0_shap, class_1_shap]
        sv_arr = np.asarray(raw_sv[0], dtype=float)
        ev_arr = np.asarray(raw_ev, dtype=float).ravel()
        ev_phish = float(ev_arr[0])
    else:
        arr = np.asarray(raw_sv, dtype=float)
        if arr.ndim == 3:
            phish_idx = list(clf.classes_).index(0)
            sv_arr = arr[:, :, phish_idx]
            ev_phish = float(np.asarray(raw_ev, dtype=float).ravel()[phish_idx])
        elif arr.ndim == 2:
            # Determine sign directly against P(y == 0) via logistic link
            ev_scalar = float(np.asarray(raw_ev, dtype=float).ravel()[-1])
            margin = ev_scalar + arr.sum(axis=1)
            sig_pos = 1.0 / (1.0 + np.exp(-np.clip(margin, -50.0, 50.0)))
            sig_neg = 1.0 / (1.0 + np.exp(np.clip(margin, -50.0, 50.0)))
            err_pos = float(np.max(np.abs(sig_pos - p_phish)))
            err_neg = float(np.max(np.abs(sig_neg - p_phish)))
            if err_neg <= err_pos:
                sv_arr = -arr
                ev_phish = -ev_scalar
            else:
                sv_arr = arr
                ev_phish = ev_scalar
        else:
            raise ValueError(f"Unexpected SHAP array shape: {arr.shape}")

    if verify_additivity and len(X_imp_df) > 0:
        margin_phish = ev_phish + sv_arr.sum(axis=1)
        reconstructed_p0 = 1.0 / (1.0 + np.exp(-np.clip(margin_phish, -50.0, 50.0)))
        max_prob_diff = float(np.max(np.abs(reconstructed_p0 - p_phish)))
        if max_prob_diff > 1e-4:
            raise AssertionError(
                f"SHAP Phishing additivity check failed (max_prob_diff={max_prob_diff:.6f})."
            )
    else:
        max_prob_diff = 0.0

    return {
        "shap_values_phish": sv_arr,
        "expected_value_phish": ev_phish,
        "X_imputed_df": X_imp_df,
        "p_phish": p_phish,
        "max_prob_reconstruction_error": max_prob_diff,
    }


def summarize_global_shap(
    shap_values_phish: np.ndarray,
    feature_names: list[str],
    *,
    X_imputed_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Rank all 55 features by mean(|SHAP|) and summarize by URL/Domain/HTML/Content category."""
    mean_abs = np.mean(np.abs(shap_values_phish), axis=0)
    mean_signed = np.mean(shap_values_phish, axis=0)
    total_abs = float(mean_abs.sum()) or 1.0

    cat_map = feature_category_map()
    rows: list[dict[str, Any]] = []
    group_abs: dict[str, float] = {"URL": 0.0, "Domain": 0.0, "HTML": 0.0, "Content": 0.0}
    group_counts: dict[str, int] = {"URL": 0, "Domain": 0, "HTML": 0, "Content": 0}

    for idx, col in enumerate(feature_names):
        cat = cat_map.get(col, "Other")
        val_abs = float(mean_abs[idx])
        val_signed = float(mean_signed[idx])
        group_abs[cat] = group_abs.get(cat, 0.0) + val_abs
        group_counts[cat] = group_counts.get(cat, 0) + 1

        corr_val: float | None = None
        if X_imputed_df is not None and len(X_imputed_df) > 2:
            std_x = float(X_imputed_df[col].std())
            std_s = float(np.std(shap_values_phish[:, idx]))
            if std_x > 1e-12 and std_s > 1e-12:
                corr_val = round(float(np.corrcoef(X_imputed_df[col].values, shap_values_phish[:, idx])[0, 1]), 4)

        rows.append(
            {
                "feature": col,
                "category": cat,
                "category_label": CATEGORY_DISPLAY_NAMES.get(cat, cat),
                "mean_abs_shap": round(val_abs, 6),
                "share_of_total": round(val_abs / total_abs, 6),
                "mean_signed_shap": round(val_signed, 6),
                "feature_shap_correlation": corr_val,
            }
        )

    rows.sort(key=lambda r: r["mean_abs_shap"], reverse=True)
    group_summary = [
        {
            "category": cat,
            "category_label": CATEGORY_DISPLAY_NAMES[cat],
            "feature_count": group_counts[cat],
            "mean_abs_shap_sum": round(group_abs[cat], 6),
            "share_of_total": round(group_abs[cat] / total_abs, 6),
        }
        for cat in ("HTML", "URL", "Content", "Domain")
    ]
    group_summary.sort(key=lambda g: g["mean_abs_shap_sum"], reverse=True)

    return {
        "n_samples": int(shap_values_phish.shape[0]),
        "n_features": int(shap_values_phish.shape[1]),
        "total_mean_abs_shap": round(total_abs, 6),
        "top_20_features": rows[:20],
        "all_features_ranked": rows,
        "group_contributions": group_summary,
    }


def save_global_shap_plots(
    shap_values_phish: np.ndarray,
    X_imputed_df: pd.DataFrame,
    global_summary: dict[str, Any],
    plots_dir: str,
    *,
    max_beeswarm_samples: int = 3000,
    random_state: int = 42,
) -> dict[str, str]:
    """Generate publication-quality SHAP summary, global bar, and category plots."""
    os.makedirs(plots_dir, exist_ok=True)
    plt.rcParams.update({"figure.dpi": 150, "axes.edgecolor": "#334155"})

    # 1. SHAP Summary (Beeswarm) oriented strictly toward Label 0 = Phishing
    if len(X_imputed_df) > max_beeswarm_samples:
        rng = np.random.default_rng(random_state)
        sub_idx = np.sort(rng.choice(len(X_imputed_df), size=max_beeswarm_samples, replace=False))
        sv_plot = shap_values_phish[sub_idx]
        X_plot = X_imputed_df.iloc[sub_idx]
    else:
        sv_plot = shap_values_phish
        X_plot = X_imputed_df

    summary_path = os.path.join(plots_dir, "shap_summary_beeswarm.png")
    plt.figure(figsize=(10.5, 8.0))
    shap.summary_plot(sv_plot, X_plot, max_display=20, show=False)
    plt.title(
        "Phase 3C Tuned LightGBM — Global SHAP Summary (Positive => Higher Phishing Probability)",
        fontsize=11.5,
        pad=12,
    )
    plt.xlabel("SHAP value (log-odds impact on Label 0 = Phishing)", fontsize=10)
    plt.tight_layout()
    plt.savefig(summary_path, bbox_inches="tight")
    plt.close()

    # 2. SHAP Global Bar Plot (Top 20 colored by URL/Domain/HTML/Content)
    top20 = list(reversed(global_summary["top_20_features"]))
    palette = {
        "HTML": "#0891b2",
        "URL": "#f59e0b",
        "Content": "#10b981",
        "Domain": "#8b5cf6",
    }
    colors = [palette.get(r["category"], "#64748b") for r in top20]
    labels = [r["feature"] for r in top20]
    vals = [r["mean_abs_shap"] for r in top20]

    bar_path = os.path.join(plots_dir, "shap_global_bar.png")
    fig, ax = plt.subplots(figsize=(10.5, 7.5))
    ax.barh(labels, vals, color=colors, edgecolor="none", height=0.72)
    ax.set_xlabel("mean(|SHAP value|) for Phishing (Label 0)", fontsize=10.5)
    ax.set_title("Phase 3C Top 20 Features by Global SHAP Importance (Tuned LightGBM)", fontsize=12, pad=10)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    for cat, col_hex in palette.items():
        ax.barh([], [], color=col_hex, label=CATEGORY_DISPLAY_NAMES[cat])
    ax.legend(loc="lower right", frameon=True)
    plt.tight_layout()
    plt.savefig(bar_path, bbox_inches="tight")
    plt.close(fig)

    # 3. Group Category Contribution Plot
    groups = global_summary["group_contributions"]
    grp_labels = [g["category_label"] for g in groups]
    grp_shares = [g["share_of_total"] * 100.0 for g in groups]
    grp_colors = [palette.get(g["category"], "#64748b") for g in groups]

    grp_path = os.path.join(plots_dir, "shap_group_contributions.png")
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    bars = ax.barh(list(reversed(grp_labels)), list(reversed(grp_shares)), color=list(reversed(grp_colors)), height=0.58)
    for bar, pct in zip(bars, reversed(grp_shares)):
        ax.text(bar.get_width() + 0.8, bar.get_y() + bar.get_height() / 2.0, f"{pct:.1f}%", va="center", fontsize=10)
    ax.set_xlim(0, max(grp_shares) * 1.18)
    ax.set_xlabel("Share of Total mean(|SHAP|) (%)", fontsize=10.5)
    ax.set_title("Global SHAP Importance by Feature Category", fontsize=12, pad=10)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    plt.tight_layout()
    plt.savefig(grp_path, bbox_inches="tight")
    plt.close(fig)

    return {
        "shap_summary_beeswarm": summary_path,
        "shap_global_bar": bar_path,
        "shap_group_contributions": grp_path,
    }
