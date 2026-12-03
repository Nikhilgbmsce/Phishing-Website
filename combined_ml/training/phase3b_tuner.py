"""phase3b_tuner.py -- Phase 3B hyperparameter search, threshold tuning, and phishing metrics.

All hyperparameter selection uses ONLY train_split (fit) and val_split (evaluation).
Label convention:
  0 = Phishing (positive class for precision, recall, F1, ROC-AUC, PR-AUC, FPR, FNR)
  1 = Legitimate (negative class)
"""

from __future__ import annotations

import time
from typing import Any

from lightgbm import LGBMClassifier
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import ParameterSampler
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from combined_ml.training.baseline_preprocess import build_preprocessing_pipeline
from combined_ml.training.baseline_trainer import (
    RANDOM_SEED,
    _extract_phishing_proba,
    compute_xgb_scale_pos_weight,
)

THRESHOLDS_TO_COMPARE: list[float] = [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]


def evaluate_probabilities(
    p_phish: np.ndarray,
    y_true: np.ndarray,
    *,
    threshold: float = 0.50,
    predict_time_sec: float = 0.0,
) -> dict[str, Any]:
    """Compute full phishing-detection metrics at a given threshold for class 0 (Phishing)."""
    y_true_phish = (y_true == 0).astype(int)
    y_pred_phish = (p_phish >= float(threshold)).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true_phish, y_pred_phish, labels=[0, 1]).ravel()
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    fnr = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0
    phish_recall = float(recall_score(y_true_phish, y_pred_phish, zero_division=0))
    phish_prec = float(precision_score(y_true_phish, y_pred_phish, zero_division=0))
    phish_f1 = float(f1_score(y_true_phish, y_pred_phish, zero_division=0))
    acc = float(accuracy_score(y_true_phish, y_pred_phish))
    roc_auc = float(roc_auc_score(y_true_phish, p_phish)) if len(np.unique(y_true_phish)) == 2 else float("nan")
    pr_auc = float(average_precision_score(y_true_phish, p_phish)) if len(np.unique(y_true_phish)) == 2 else float("nan")

    return {
        "threshold": round(float(threshold), 2),
        "samples": int(len(y_true)),
        "accuracy": round(acc, 6),
        "precision": round(phish_prec, 6),
        "recall": round(phish_recall, 6),
        "phishing_recall": round(phish_recall, 6),
        "f1_score": round(phish_f1, 6),
        "roc_auc": round(roc_auc, 6) if np.isfinite(roc_auc) else None,
        "pr_auc": round(pr_auc, 6) if np.isfinite(pr_auc) else None,
        "fpr": round(fpr, 6),
        "fnr": round(fnr, 6),
        "confusion_matrix_phish_pos": {
            "tn_legit_correct": int(tn),
            "fp_legit_flagged_phish": int(fp),
            "fn_phish_missed": int(fn),
            "tp_phish_caught": int(tp),
        },
        "predict_time_sec": round(float(predict_time_sec), 4),
        "predict_ms_per_1k": round(float(predict_time_sec / max(1, len(y_true)) * 1000.0 * 1000.0), 3),
    }


def evaluate_pipeline_at_threshold(
    pipeline: Pipeline,
    X_df: pd.DataFrame,
    y_true: np.ndarray,
    *,
    threshold: float = 0.50,
) -> tuple[dict[str, Any], np.ndarray]:
    """Predict phishing probabilities respecting clf.classes_ ordering and score at threshold."""
    t0 = time.perf_counter()
    p_phish = _extract_phishing_proba(pipeline, X_df)
    pred_time = time.perf_counter() - t0
    metrics = evaluate_probabilities(
        p_phish,
        y_true,
        threshold=threshold,
        predict_time_sec=pred_time,
    )
    return metrics, p_phish


def sweep_thresholds(
    p_phish: np.ndarray,
    y_val: np.ndarray,
    thresholds: list[float] | None = None,
) -> dict[str, Any]:
    """Evaluate all comparison thresholds on validation predictions and recommend balanced point."""
    grid = list(thresholds) if thresholds is not None else list(THRESHOLDS_TO_COMPARE)
    rows: list[dict[str, Any]] = []
    for th in grid:
        rows.append(evaluate_probabilities(p_phish, y_val, threshold=th))

    # Balanced operational rule on validation only:
    # Prefer maximizing F1 (balances precision/FPR and phishing recall), tie-broken by phishing_recall, then lowest FPR.
    # Also record highest F1 among rows keeping FPR <= 0.045 when available, and check strict recall >= 0.90.
    high_rec_low_fpr = [r for r in rows if r["phishing_recall"] >= 0.90 and r["fpr"] <= 0.045]
    pool = high_rec_low_fpr if high_rec_low_fpr else rows
    recommended = max(
        pool,
        key=lambda r: (r["f1_score"], r["phishing_recall"], -r["fpr"]),
    )
    return {
        "thresholds": rows,
        "recommended": recommended,
        "selection_rationale": (
            "Selected threshold from validation probabilities maximizing F1 within "
            "(phishing_recall >= 0.90 and FPR <= 0.045), or highest F1 if constraint unmet."
        ),
    }


def get_search_spaces(y_train: np.ndarray) -> dict[str, dict[str, Any]]:
    """Define bounded, reproducible hyperparameter search spaces for XGBoost, LightGBM, and Random Forest."""
    xgb_spw = compute_xgb_scale_pos_weight(y_train)
    return {
        "XGB": {
            "name": "XGBoost",
            "n_iter": 15,
            "base_kwargs": {
                "scale_pos_weight": xgb_spw,
                "eval_metric": "logloss",
                "tree_method": "hist",
                "n_jobs": 4,
                "random_state": RANDOM_SEED,
            },
            "param_dist": {
                "n_estimators": [300, 450, 600, 750],
                "max_depth": [4, 5, 6, 7, 8],
                "learning_rate": [0.03, 0.05, 0.08, 0.10],
                "min_child_weight": [1, 3, 5, 10],
                "subsample": [0.7, 0.8, 0.9, 1.0],
                "colsample_bytree": [0.6, 0.75, 0.85, 1.0],
                "reg_alpha": [0.0, 0.1, 0.5, 1.0, 3.0],
                "reg_lambda": [1.0, 2.0, 5.0, 10.0],
                "gamma": [0.0, 0.1, 0.3, 0.5],
            },
        },
        "LGB": {
            "name": "LightGBM",
            "n_iter": 12,
            "base_kwargs": {
                "class_weight": "balanced",
                "n_jobs": 4,
                "random_state": RANDOM_SEED,
                "verbose": -1,
            },
            "param_dist": {
                "n_estimators": [300, 450, 600],
                "num_leaves": [31, 45, 63, 95],
                "max_depth": [-1, 6, 8, 10, 12],
                "learning_rate": [0.03, 0.05, 0.08, 0.10],
                "min_child_samples": [20, 35, 50, 80],
                "subsample": [0.7, 0.8, 0.9, 1.0],
                "subsample_freq": [1],
                "colsample_bytree": [0.6, 0.75, 0.85, 1.0],
                "reg_alpha": [0.0, 0.1, 0.5, 1.0, 3.0],
                "reg_lambda": [0.0, 1.0, 3.0, 5.0, 10.0],
            },
        },
        "RF": {
            "name": "Random Forest",
            "n_iter": 10,
            "base_kwargs": {
                "n_jobs": 4,
                "random_state": RANDOM_SEED,
            },
            "param_dist": {
                "n_estimators": [200, 300],
                "max_depth": [18, 24, 32, None],
                "min_samples_split": [2, 5, 10],
                "min_samples_leaf": [1, 2, 4, 8],
                "max_features": ["sqrt", 0.25, 0.35],
                "class_weight": ["balanced", "balanced_subsample"],
            },
        },
    }


def build_estimator_from_params(model_short: str, params: dict[str, Any], y_train: np.ndarray) -> Any:
    """Instantiate fresh estimator for model_short ('XGB', 'LGB', 'RF') with reproducible params."""
    spaces = get_search_spaces(y_train)
    if model_short not in spaces:
        raise ValueError(f"Unsupported model_short: {model_short}")
    merged = dict(spaces[model_short]["base_kwargs"])
    merged.update(params)

    if model_short == "XGB":
        return XGBClassifier(**merged)
    if model_short == "LGB":
        return LGBMClassifier(**merged)
    return RandomForestClassifier(**merged)


def tune_model_on_val(
    model_short: str,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    *,
    n_iter_override: int | None = None,
    random_state: int = RANDOM_SEED,
    log_progress: bool = True,
) -> dict[str, Any]:
    """
    Run reproducible ParameterSampler search fitting strictly on X_train and scoring on X_val.
    Selects the best trial by Validation PR-AUC (Phishing class 0), tie-broken by Validation ROC-AUC and lower FPR.
    """
    spaces = get_search_spaces(y_train)
    spec = spaces[model_short]
    n_iter = int(n_iter_override if n_iter_override is not None else spec["n_iter"])
    sampled = list(ParameterSampler(spec["param_dist"], n_iter=n_iter, random_state=random_state))

    trials: list[dict[str, Any]] = []
    best_trial: dict[str, Any] | None = None
    best_pipeline: Pipeline | None = None
    best_val_proba: np.ndarray | None = None

    for idx, raw_params in enumerate(sampled, start=1):
        params = {
            k: (None if v is None else (float(v) if isinstance(v, (np.floating, float)) else (int(v) if isinstance(v, (np.integer, int)) else v)))
            for k, v in raw_params.items()
        }
        est = build_estimator_from_params(model_short, params, y_train)
        pipe = build_preprocessing_pipeline(est, scale=False)

        t0 = time.perf_counter()
        pipe.fit(X_train, y_train)
        fit_time = round(time.perf_counter() - t0, 3)

        val_metrics, val_proba = evaluate_pipeline_at_threshold(pipe, X_val, y_val, threshold=0.50)
        trial_record = {
            "trial": idx,
            "params": params,
            "train_time_sec": fit_time,
            "val_metrics_default_0_50": val_metrics,
        }
        trials.append(trial_record)

        if log_progress:
            print(
                f"      [{model_short} {idx:02d}/{len(sampled):02d}] "
                f"PR-AUC={val_metrics['pr_auc']:.4f} | ROC-AUC={val_metrics['roc_auc']:.4f} "
                f"| Rec={val_metrics['phishing_recall']:.4f} | FPR={val_metrics['fpr']:.4f} "
                f"| F1={val_metrics['f1_score']:.4f} | {fit_time:.1f}s",
                flush=True,
            )

        score_key = (
            val_metrics["pr_auc"] or 0.0,
            val_metrics["roc_auc"] or 0.0,
            -val_metrics["fpr"],
        )
        if best_trial is None:
            is_better = True
        else:
            prev = best_trial["val_metrics_default_0_50"]
            prev_key = (prev["pr_auc"] or 0.0, prev["roc_auc"] or 0.0, -prev["fpr"])
            is_better = score_key > prev_key

        if is_better:
            best_trial = trial_record
            best_pipeline = pipe
            best_val_proba = val_proba

    assert best_trial is not None and best_pipeline is not None and best_val_proba is not None
    train_metrics_default, _ = evaluate_pipeline_at_threshold(best_pipeline, X_train, y_train, threshold=0.50)
    threshold_analysis = sweep_thresholds(best_val_proba, y_val)
    rec_thresh = float(threshold_analysis["recommended"]["threshold"])
    val_metrics_opt = evaluate_probabilities(
        best_val_proba,
        y_val,
        threshold=rec_thresh,
        predict_time_sec=best_trial["val_metrics_default_0_50"]["predict_time_sec"],
    )

    return {
        "model_short": model_short,
        "model_name": spec["name"],
        "search_strategy": f"ParameterSampler(n_iter={len(sampled)}, random_state={random_state}) evaluated on validation split",
        "selection_criterion": "Validation PR-AUC (class 0=Phishing), tie-broken by ROC-AUC and lower FPR",
        "n_trials": len(sampled),
        "best_params": best_trial["params"],
        "best_trial_index": best_trial["trial"],
        "best_train_time_sec": best_trial["train_time_sec"],
        "train_metrics_default_0_50": train_metrics_default,
        "val_metrics_default_0_50": best_trial["val_metrics_default_0_50"],
        "threshold_sweep": threshold_analysis,
        "recommended_threshold": rec_thresh,
        "val_metrics_optimized_threshold": val_metrics_opt,
        "trials": trials,
        "pipeline": best_pipeline,
    }
