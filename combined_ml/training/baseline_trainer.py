"""baseline_trainer.py -- Reproducible Phase 3A baseline model suite and phishing-focused evaluation.

Label convention:
  0 = Phishing (positive target for recall, precision, F1, ROC-AUC, PR-AUC, FPR, FNR)
  1 = Legitimate
"""

from __future__ import annotations

import time
from typing import Any

from lightgbm import LGBMClassifier
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from combined_ml.training.baseline_preprocess import build_preprocessing_pipeline

RANDOM_SEED = 42


def compute_xgb_scale_pos_weight(y_train: np.ndarray) -> float:
    """
    In XGBClassifier binary:logistic, `scale_pos_weight` weights class `y == 1`.
    Because our convention uses `0 = Phishing` and `1 = Legitimate`, setting
    `scale_pos_weight = count(0) / count(1)` balances Phishing (0) up to match Legitimate (1).
    """
    n_phish = int((y_train == 0).sum())
    n_legit = int((y_train == 1).sum())
    if n_phish == 0 or n_legit == 0:
        return 1.0
    return float(n_phish / n_legit)


def get_baseline_model_specs(y_train: np.ndarray, random_state: int = RANDOM_SEED) -> list[dict[str, Any]]:
    """Return the 6 requested baseline classifier specifications with training-only imbalance weighting."""
    xgb_spw = compute_xgb_scale_pos_weight(y_train)
    return [
        {
            "name": "Random Forest",
            "short": "RF",
            "scale": False,
            "imbalance_param": "class_weight='balanced'",
            "estimator": RandomForestClassifier(
                n_estimators=200,
                max_depth=20,
                min_samples_leaf=2,
                class_weight="balanced",
                n_jobs=-1,
                random_state=random_state,
            ),
        },
        {
            "name": "XGBoost",
            "short": "XGB",
            "scale": False,
            "imbalance_param": f"scale_pos_weight={xgb_spw:.4f} (n_phish/n_legit for label 0=Phishing)",
            "estimator": XGBClassifier(
                n_estimators=300,
                max_depth=6,
                learning_rate=0.1,
                subsample=0.8,
                colsample_bytree=0.8,
                scale_pos_weight=xgb_spw,
                eval_metric="logloss",
                n_jobs=-1,
                random_state=random_state,
            ),
        },
        {
            "name": "LightGBM",
            "short": "LGB",
            "scale": False,
            "imbalance_param": "class_weight='balanced'",
            "estimator": LGBMClassifier(
                n_estimators=300,
                learning_rate=0.05,
                num_leaves=31,
                class_weight="balanced",
                n_jobs=-1,
                random_state=random_state,
                verbose=-1,
            ),
        },
        {
            "name": "Extra Trees",
            "short": "ET",
            "scale": False,
            "imbalance_param": "class_weight='balanced'",
            "estimator": ExtraTreesClassifier(
                n_estimators=200,
                max_depth=20,
                min_samples_leaf=2,
                class_weight="balanced",
                n_jobs=-1,
                random_state=random_state,
            ),
        },
        {
            "name": "HistGradientBoosting",
            "short": "HGB",
            "scale": False,
            "imbalance_param": "class_weight='balanced'",
            "estimator": HistGradientBoostingClassifier(
                max_iter=300,
                learning_rate=0.05,
                class_weight="balanced",
                random_state=random_state,
            ),
        },
        {
            "name": "Logistic Regression",
            "short": "LR",
            "scale": True,
            "imbalance_param": "class_weight='balanced'",
            "estimator": LogisticRegression(
                max_iter=2000,
                class_weight="balanced",
                random_state=random_state,
            ),
        },
    ]


def _extract_phishing_proba(pipeline: Pipeline, X_df: pd.DataFrame) -> np.ndarray:
    proba = pipeline.predict_proba(X_df)
    clf = pipeline.named_steps["clf"]
    classes = list(getattr(clf, "classes_", [0, 1]))
    phish_idx = classes.index(0) if 0 in classes else 0
    return np.clip(proba[:, phish_idx], 0.0, 1.0)


def evaluate_phishing_classifier(pipeline: Pipeline, X_df: pd.DataFrame, y_true: np.ndarray) -> dict[str, Any]:
    """
    Evaluate predictions with Phishing (label 0) treated strictly as the positive detection target.
    """
    t0 = time.perf_counter()
    p_phish = _extract_phishing_proba(pipeline, X_df)
    pred_time = time.perf_counter() - t0

    y_true_phish = (y_true == 0).astype(int)
    y_pred_phish = (p_phish >= 0.5).astype(int)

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
        "predict_time_sec": round(float(pred_time), 4),
        "predict_ms_per_1k": round(float(pred_time / max(1, len(y_true)) * 1000.0 * 1000.0), 3),
    }


def train_and_evaluate_spec(
    spec: dict[str, Any],
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
) -> dict[str, Any]:
    """Fit a baseline model spec on X_train strictly, evaluate train + validation metrics."""
    pipe = build_preprocessing_pipeline(spec["estimator"], scale=bool(spec["scale"]))
    t0 = time.perf_counter()
    pipe.fit(X_train, y_train)
    train_time = time.perf_counter() - t0

    train_metrics = evaluate_phishing_classifier(pipe, X_train, y_train)
    val_metrics = evaluate_phishing_classifier(pipe, X_val, y_val)

    return {
        "name": spec["name"],
        "short": spec["short"],
        "scaled": bool(spec["scale"]),
        "imbalance_param": spec["imbalance_param"],
        "train_time_sec": round(float(train_time), 3),
        "train_metrics": train_metrics,
        "val_metrics": val_metrics,
        "pipeline": pipe,
    }
