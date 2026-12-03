"""phase3d_fallback.py -- Phase 3D dedicated URL-only fallback tuning, calibration & uncertainty analysis."""

from __future__ import annotations

import time
from typing import Any

from lightgbm import LGBMClassifier
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import ParameterSampler
from xgboost import XGBClassifier

from combined_ml.extraction.offline_extractor import COMBINED_CORE_FEATURES
from combined_ml.preprocessing.url_utils import URL_DOMAIN_FEATURE_NAMES
from combined_ml.training.baseline_preprocess import (
    DOMAIN_LEXICAL_FEATURES,
    URL_ONLY_FEATURES,
    build_preprocessing_pipeline,
)
from combined_ml.training.baseline_trainer import RANDOM_SEED, compute_xgb_scale_pos_weight
from combined_ml.training.phase3b_tuner import (
    evaluate_pipeline_at_threshold,
    evaluate_probabilities,
    sweep_thresholds,
)
from ml_training.feature_extractor import URL_FEATURE_NAMES

FALLBACK_FEATURE_SETS: dict[str, list[str]] = {
    "url_20": list(URL_ONLY_FEATURES),
    "url_domain_23": list(URL_DOMAIN_FEATURE_NAMES),
}


def build_feature_compatibility_matrix() -> dict[str, Any]:
    """Document exact differences across production url11, combined url_20, url_domain_23, and all_55."""
    return {
        "production_url11": {
            "count": len(URL_FEATURE_NAMES),
            "dataset": "dataset/phishing.csv (11,055 rows, UCI -1/0/1 discrete flags, random 80/20 split)",
            "features": list(URL_FEATURE_NAMES),
            "interchangeable_with_combined": False,
            "notes": (
                "Uses discrete ternary/binary UCI encodings (-1=Phishing, 0=Suspicious, 1=Legit) "
                "and is NOT domain-grouped."
            ),
        },
        "combined_url_20": {
            "count": len(URL_ONLY_FEATURES),
            "dataset": "combined_features_v2.parquet (62,976 rows, 40,641 registrable domains, continuous + binary URL metrics)",
            "features": list(URL_ONLY_FEATURES),
            "requires_network_or_html": False,
        },
        "combined_url_domain_23": {
            "count": len(URL_DOMAIN_FEATURE_NAMES),
            "dataset": "combined_features_v2.parquet (adds 3 deterministic hostname lexical features: tld_length, domain_digit_ratio, domain_shannon_entropy)",
            "features": list(URL_DOMAIN_FEATURE_NAMES),
            "requires_network_or_html": False,
        },
        "combined_all_55": {
            "count": len(COMBINED_CORE_FEATURES),
            "features": list(COMBINED_CORE_FEATURES),
            "requires_network_or_html": True,
        },
    }


def get_fallback_search_spaces(y_train: np.ndarray) -> dict[str, dict[str, Any]]:
    """Bounded search spaces for lightweight URL-only fallback classifiers."""
    xgb_spw = compute_xgb_scale_pos_weight(y_train)
    return {
        "XGB": {
            "name": "XGBoost",
            "n_iter": 6,
            "base_kwargs": {
                "scale_pos_weight": xgb_spw,
                "eval_metric": "logloss",
                "tree_method": "hist",
                "n_jobs": 4,
                "random_state": RANDOM_SEED,
            },
            "param_dist": {
                "n_estimators": [200, 300, 450],
                "max_depth": [4, 6, 8, 10],
                "learning_rate": [0.03, 0.05, 0.08, 0.10],
                "min_child_weight": [1, 3, 5, 10],
                "subsample": [0.8, 0.9, 1.0],
                "colsample_bytree": [0.7, 0.85, 1.0],
                "reg_alpha": [0.0, 0.5, 2.0],
                "reg_lambda": [1.0, 3.0, 8.0],
            },
        },
        "LGB": {
            "name": "LightGBM",
            "n_iter": 6,
            "base_kwargs": {
                "class_weight": "balanced",
                "n_jobs": 1,
                "random_state": RANDOM_SEED,
                "verbose": -1,
            },
            "param_dist": {
                "n_estimators": [200, 300, 400],
                "num_leaves": [31, 45, 63],
                "max_depth": [-1, 8, 10, 12],
                "learning_rate": [0.03, 0.05, 0.08, 0.10],
                "min_child_samples": [20, 35, 60],
                "subsample": [0.8, 0.9, 1.0],
                "subsample_freq": [1],
                "colsample_bytree": [0.7, 0.85, 1.0],
                "reg_alpha": [0.0, 0.5, 2.0],
                "reg_lambda": [1.0, 3.0, 8.0],
            },
        },
        "RF": {
            "name": "Random Forest",
            "n_iter": 5,
            "base_kwargs": {
                "n_jobs": 4,
                "random_state": RANDOM_SEED,
            },
            "param_dist": {
                "n_estimators": [200, 300],
                "max_depth": [16, 22, 28, None],
                "min_samples_split": [2, 5, 10],
                "min_samples_leaf": [1, 2, 4, 8],
                "max_features": ["sqrt", 0.4],
                "class_weight": ["balanced", "balanced_subsample"],
            },
        },
    }


def build_fallback_estimator(model_short: str, params: dict[str, Any], y_train: np.ndarray) -> Any:
    """Instantiate a clean fallback estimator from get_fallback_search_spaces."""
    spaces = get_fallback_search_spaces(y_train)
    merged = dict(spaces[model_short]["base_kwargs"])
    merged.update(params)
    if model_short == "XGB":
        return XGBClassifier(**merged)
    if model_short == "LGB":
        return LGBMClassifier(**merged)
    return RandomForestClassifier(**merged)


def tune_fallback_candidate(
    model_short: str,
    feature_set_name: str,
    feature_names: list[str],
    X_train_full: pd.DataFrame,
    y_train: np.ndarray,
    X_val_full: pd.DataFrame,
    y_val: np.ndarray,
    *,
    n_iter_override: int | None = None,
    random_state: int = RANDOM_SEED,
    log_progress: bool = True,
) -> dict[str, Any]:
    """Tune a dedicated URL-only classifier fitting strictly on X_train[feature_names] and scoring on X_val."""
    X_tr = X_train_full[list(feature_names)].astype(float)
    X_va = X_val_full[list(feature_names)].astype(float)
    spaces = get_fallback_search_spaces(y_train)
    spec = spaces[model_short]
    n_iter = int(n_iter_override if n_iter_override is not None else spec["n_iter"])
    sampled = list(ParameterSampler(spec["param_dist"], n_iter=n_iter, random_state=random_state))

    best_trial: dict[str, Any] | None = None
    best_pipe = None
    best_val_proba = None

    for idx, raw_params in enumerate(sampled, start=1):
        params = {
            k: (None if v is None else (float(v) if isinstance(v, (np.floating, float)) else (int(v) if isinstance(v, (np.integer, int)) else v)))
            for k, v in raw_params.items()
        }
        est = build_fallback_estimator(model_short, params, y_train)
        pipe = build_preprocessing_pipeline(est, scale=False)

        t0 = time.perf_counter()
        pipe.fit(X_tr, y_train)
        fit_sec = round(time.perf_counter() - t0, 3)

        val_m, val_p = evaluate_pipeline_at_threshold(pipe, X_va, y_val, threshold=0.50)
        rec = {"trial": idx, "params": params, "train_time_sec": fit_sec, "val_metrics_0_50": val_m}
        if log_progress:
            print(
                f"      ({feature_set_name} | {model_short} {idx:02d}/{len(sampled):02d}) "
                f"PR-AUC={val_m['pr_auc']:.4f} Rec={val_m['phishing_recall']:.4f} FPR={val_m['fpr']:.4f} ({fit_sec:.1f}s)",
                flush=True,
            )

        score_key = (val_m["pr_auc"] or 0.0, val_m["roc_auc"] or 0.0, -val_m["fpr"])
        if best_trial is None:
            is_better = True
        else:
            prev = best_trial["val_metrics_0_50"]
            is_better = score_key > (prev["pr_auc"] or 0.0, prev["roc_auc"] or 0.0, -prev["fpr"])

        if is_better:
            best_trial = rec
            best_pipe = pipe
            best_val_proba = val_p

    assert best_trial is not None and best_pipe is not None and best_val_proba is not None

    # Sweep thresholds on validation (fallback recall/FPR tradeoff: maximize F1, tie-break ROC/FPR)
    sweep = sweep_thresholds(best_val_proba, y_val)
    # Note: URL-only fallback often sits around ~0.79-0.84 recall; fallback-specific balanced recommendation:
    best_f1_row = max(
        sweep["thresholds"],
        key=lambda r: (r["f1_score"], -r["fpr"], r["phishing_recall"]),
    )
    sweep["recommended_fallback_f1"] = best_f1_row
    rec_thresh = float(best_f1_row["threshold"])
    val_opt = evaluate_probabilities(
        best_val_proba,
        y_val,
        threshold=rec_thresh,
        predict_time_sec=best_trial["val_metrics_0_50"]["predict_time_sec"],
    )

    if log_progress:
        m0 = best_trial["val_metrics_0_50"]
        print(
            f"      [{feature_set_name} | {model_short}] @0.50 PR-AUC={m0['pr_auc']:.4f} ROC-AUC={m0['roc_auc']:.4f} "
            f"Rec={m0['phishing_recall']:.4f} FPR={m0['fpr']:.4f} F1={m0['f1_score']:.4f} "
            f"| @{rec_thresh:.2f} F1={val_opt['f1_score']:.4f} Rec={val_opt['phishing_recall']:.4f} FPR={val_opt['fpr']:.4f}",
            flush=True,
        )

    return {
        "model_short": model_short,
        "model_name": spec["name"],
        "feature_set_name": feature_set_name,
        "feature_count": len(feature_names),
        "features": list(feature_names),
        "n_trials": len(sampled),
        "best_params": best_trial["params"],
        "best_train_time_sec": best_trial["train_time_sec"],
        "val_metrics_default_0_50": best_trial["val_metrics_0_50"],
        "threshold_sweep": sweep["thresholds"],
        "recommended_threshold": rec_thresh,
        "val_metrics_recommended_threshold": val_opt,
        "pipeline": best_pipe,
        "val_proba": best_val_proba,
    }


def evaluate_calibration_and_uncertainty(
    p_phish: np.ndarray,
    y_true: np.ndarray,
    *,
    threshold: float = 0.50,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Compute Brier score, 10-bin ECE, and selective accuracy across uncertainty bands."""
    y_phish = (y_true == 0).astype(int)
    brier = float(brier_score_loss(y_phish, p_phish))

    prob_true, prob_pred = calibration_curve(y_phish, p_phish, n_bins=n_bins, strategy="uniform")
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins_detail: list[dict[str, Any]] = []
    n = len(y_phish)
    for b in range(n_bins):
        if b < n_bins - 1:
            mask = (p_phish >= bin_edges[b]) & (p_phish < bin_edges[b + 1])
        else:
            mask = (p_phish >= bin_edges[b]) & (p_phish <= bin_edges[b + 1])
        cnt = int(mask.sum())
        if cnt > 0:
            emp = float(y_phish[mask].mean())
            conf = float(p_phish[mask].mean())
            ece += (cnt / n) * abs(emp - conf)
            bins_detail.append(
                {
                    "bin": f"[{bin_edges[b]:.1f}, {bin_edges[b+1]:.1f}]",
                    "count": cnt,
                    "mean_pred_prob": round(conf, 4),
                    "empirical_phishing_rate": round(emp, 4),
                }
            )

    # Abstention / uncertainty bands centered around threshold
    bands: list[dict[str, Any]] = []
    for half_width in (0.05, 0.10, 0.15, 0.20):
        lo = max(0.0, threshold - half_width)
        hi = min(1.0, threshold + half_width)
        uncertain = (p_phish >= lo) & (p_phish <= hi)
        confident = ~uncertain
        cov = float(confident.mean())
        unc_rate = float(uncertain.mean())
        # Accuracy among confident samples & error rate inside uncertain band
        y_pred = (p_phish >= threshold).astype(int)
        err_all = float(np.mean(y_pred != y_phish))
        acc_conf = float(np.mean(y_pred[confident] == y_phish[confident])) if confident.any() else 1.0
        err_unc = float(np.mean(y_pred[uncertain] != y_phish[uncertain])) if uncertain.any() else 0.0
        bands.append(
            {
                "uncertainty_interval": f"[{lo:.2f}, {hi:.2f}]",
                "half_width": half_width,
                "uncertain_count": int(uncertain.sum()),
                "uncertain_rate": round(unc_rate, 6),
                "confident_coverage": round(cov, 6),
                "confident_accuracy": round(acc_conf, 6),
                "uncertain_band_error_rate": round(err_unc, 6),
                "overall_accuracy_without_abstention": round(1.0 - err_all, 6),
            }
        )

    return {
        "brier_score": round(brier, 6),
        "ece_10bin": round(float(ece), 6),
        "calibration_bins": bins_detail,
        "uncertainty_bands": bands,
    }
