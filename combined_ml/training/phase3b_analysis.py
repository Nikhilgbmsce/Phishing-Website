"""phase3b_analysis.py -- Feature importance, permutation importance, correlation, ablation & cross-source evals."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline

from combined_ml.extraction.offline_extractor import (
    COMBINED_CORE_FEATURES,
    CONTENT_FEATURE_NAMES,
    HTML_FEATURE_NAMES,
)
from combined_ml.training.baseline_preprocess import (
    DOMAIN_LEXICAL_FEATURES,
    FEATURE_GROUPS,
    URL_ONLY_FEATURES,
    build_preprocessing_pipeline,
    prepare_feature_matrix,
)
from combined_ml.training.baseline_trainer import RANDOM_SEED, _extract_phishing_proba
from combined_ml.training.phase3b_tuner import (
    build_estimator_from_params,
    evaluate_pipeline_at_threshold,
)

DRIFT_URL_ARTIFACTS: list[str] = [
    "url_length",
    "path_length",
    "slash_count_path",
    "url_shannon_entropy",
]
DRIFT_REDUCED_51_FEATURES: list[str] = [
    c for c in COMBINED_CORE_FEATURES if c not in set(DRIFT_URL_ARTIFACTS)
]

PHASE3B_ABLATION_GROUPS: dict[str, list[str]] = {
    "A_all_55": list(FEATURE_GROUPS["D_all_55"]),
    "B_url_only_20": list(FEATURE_GROUPS["A_url_only"]),
    "C_url_plus_html_43": list(FEATURE_GROUPS["B_url_plus_html"]),
    "D_drift_reduced_51": list(DRIFT_REDUCED_51_FEATURES),
}


def feature_category_map() -> dict[str, str]:
    """Map every core feature name into URL, HTML, Domain, or Content."""
    mapping: dict[str, str] = {}
    for col in URL_ONLY_FEATURES:
        mapping[col] = "URL"
    for col in HTML_FEATURE_NAMES:
        mapping[col] = "HTML"
    for col in DOMAIN_LEXICAL_FEATURES:
        mapping[col] = "Domain"
    for col in CONTENT_FEATURE_NAMES:
        mapping[col] = "Content"
    return mapping


def compute_native_and_group_importance(
    pipeline: Pipeline,
    feature_names: list[str],
) -> dict[str, Any]:
    """Compute normalized tree feature importances and sum them across URL, HTML, Domain, Content."""
    clf = pipeline.named_steps["clf"]
    raw_imp = np.asarray(getattr(clf, "feature_importances_", np.zeros(len(feature_names))), dtype=float)
    total = float(raw_imp.sum())
    norm_imp = raw_imp / total if total > 0 else raw_imp

    cat_map = feature_category_map()
    rows: list[dict[str, Any]] = []
    group_totals: dict[str, float] = {"URL": 0.0, "HTML": 0.0, "Domain": 0.0, "Content": 0.0}
    group_counts: dict[str, int] = {"URL": 0, "HTML": 0, "Domain": 0, "Content": 0}

    for col, r_val, n_val in zip(feature_names, raw_imp, norm_imp):
        cat = cat_map.get(col, "Other")
        group_totals[cat] = group_totals.get(cat, 0.0) + float(n_val)
        group_counts[cat] = group_counts.get(cat, 0) + 1
        rows.append(
            {
                "feature": col,
                "category": cat,
                "importance_normalized": round(float(n_val), 6),
                "importance_raw": round(float(r_val), 6),
            }
        )

    rows.sort(key=lambda r: r["importance_normalized"], reverse=True)
    group_summary = [
        {
            "category": cat,
            "feature_count": group_counts.get(cat, 0),
            "importance_share": round(float(group_totals.get(cat, 0.0)), 6),
        }
        for cat in ("URL", "HTML", "Domain", "Content")
    ]
    group_summary.sort(key=lambda r: r["importance_share"], reverse=True)

    return {
        "top_20_features": rows[:20],
        "all_features_ranked": rows,
        "group_contributions": group_summary,
    }


def compute_val_permutation_importance(
    pipeline: Pipeline,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    *,
    n_repeats: int = 5,
    max_samples: int = 5000,
    random_state: int = RANDOM_SEED,
) -> dict[str, Any]:
    """Compute permutation importance on validation split measuring drop in minority-class PR-AUC."""
    if len(X_val) > max_samples:
        rng = np.random.default_rng(random_state)
        idx = np.sort(rng.choice(len(X_val), size=max_samples, replace=False))
        X_sub = X_val.iloc[idx].reset_index(drop=True)
        y_sub = y_val[idx]
    else:
        X_sub = X_val
        y_sub = y_val

    def _phish_pr_auc_scorer(est: Pipeline, X_eval: pd.DataFrame, y_eval: np.ndarray) -> float:
        p_phish = _extract_phishing_proba(est, X_eval)
        y_phish = (y_eval == 0).astype(int)
        return float(average_precision_score(y_phish, p_phish))

    perm = permutation_importance(
        pipeline,
        X_sub,
        y_sub,
        scoring=_phish_pr_auc_scorer,
        n_repeats=n_repeats,
        random_state=random_state,
        n_jobs=1,
    )

    cat_map = feature_category_map()
    rows: list[dict[str, Any]] = []
    group_drop: dict[str, float] = {"URL": 0.0, "HTML": 0.0, "Domain": 0.0, "Content": 0.0}
    for col, mean_v, std_v in zip(X_sub.columns, perm.importances_mean, perm.importances_std):
        cat = cat_map.get(col, "Other")
        group_drop[cat] = group_drop.get(cat, 0.0) + max(0.0, float(mean_v))
        rows.append(
            {
                "feature": col,
                "category": cat,
                "pr_auc_drop_mean": round(float(mean_v), 6),
                "pr_auc_drop_std": round(float(std_v), 6),
            }
        )
    rows.sort(key=lambda r: r["pr_auc_drop_mean"], reverse=True)
    return {
        "eval_samples": int(len(X_sub)),
        "n_repeats": int(n_repeats),
        "scoring": "average_precision (minority class 0 = Phishing)",
        "top_20_permutation": rows[:20],
        "all_permutation_ranked": rows,
        "group_positive_drop_sum": {k: round(v, 6) for k, v in group_drop.items()},
    }


def analyze_correlated_features(
    X_train: pd.DataFrame,
    *,
    threshold: float = 0.80,
) -> list[dict[str, Any]]:
    """Find highly correlated feature pairs strictly inside training split X_train."""
    imputed = X_train.fillna(X_train.median(numeric_only=True))
    corr = imputed.corr().abs()
    cols = list(corr.columns)
    pairs: list[dict[str, Any]] = []
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            val = float(corr.iloc[i, j])
            if np.isfinite(val) and val >= threshold:
                pairs.append(
                    {
                        "feature_a": cols[i],
                        "feature_b": cols[j],
                        "abs_pearson_r": round(val, 4),
                    }
                )
    pairs.sort(key=lambda p: p["abs_pearson_r"], reverse=True)
    return pairs


def evaluate_tuned_spec_on_split(
    model_short: str,
    params: dict[str, Any],
    train_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    feature_names: list[str],
    *,
    threshold: float = 0.50,
) -> dict[str, Any]:
    """Fit tuned hyperparameters cleanly on train_df[feature_names] and score on eval_df[feature_names]."""
    X_tr, y_tr = prepare_feature_matrix(train_df, feature_names)
    X_ev, y_ev = prepare_feature_matrix(eval_df, feature_names)
    est = build_estimator_from_params(model_short, params, y_tr)
    pipe = build_preprocessing_pipeline(est, scale=False)
    pipe.fit(X_tr, y_tr)
    eval_metrics, _ = evaluate_pipeline_at_threshold(pipe, X_ev, y_ev, threshold=threshold)
    return {
        "train_rows": int(len(X_tr)),
        "eval_rows": int(len(X_ev)),
        "feature_count": int(len(feature_names)),
        "eval_metrics": eval_metrics,
    }
