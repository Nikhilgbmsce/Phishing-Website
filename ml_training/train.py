"""
train.py -- Train and evaluate ML models for phishing detection without test leakage.

Model selection uses strictly 5-fold Stratified Cross-Validation on X_train
(cv_acc, tie-broken by cv_auc). Held-out X_test/y_test are used ONLY for final
evaluation, calibration assessment (Brier score + calibration curve), and reporting.
"""

import json
import os
import time
import warnings

import joblib
import numpy as np
from lightgbm import LGBMClassifier
from sklearn.calibration import calibration_curve
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

# Resolve ml_model folder relative to this file (ml_training/ -> ../ml_model/)
_HERE = os.path.dirname(os.path.abspath(__file__))
ARTIFACTS_DIR = os.path.join(_HERE, "..", "ml_model")


def get_models() -> list[dict]:
    """Define all 7 base models to be trained and cross-validated."""
    return [
        {
            "name": "Naive Bayes",
            "short": "NB",
            "weight": "Very Light",
            "model": GaussianNB(),
        },
        {
            "name": "Logistic Regression",
            "short": "LR",
            "weight": "Light",
            "model": LogisticRegression(max_iter=2000, random_state=42),
        },
        {
            "name": "Decision Tree",
            "short": "DT",
            "weight": "Light",
            "model": DecisionTreeClassifier(max_depth=10, random_state=42),
        },
        {
            "name": "Random Forest",
            "short": "RF",
            "weight": "Moderate",
            "model": RandomForestClassifier(
                n_estimators=100, max_depth=10, n_jobs=-1, random_state=42
            ),
        },
        {
            "name": "XGBoost",
            "short": "XGB",
            "weight": "Heavy",
            "model": XGBClassifier(eval_metric="logloss", random_state=42),
        },
        {
            "name": "LightGBM",
            "short": "LGB",
            "weight": "Heavy",
            "model": LGBMClassifier(random_state=42, verbose=-1),
        },
        {
            "name": "Neural Net (MLP)",
            "short": "MLP",
            "weight": "Heavy",
            "model": MLPClassifier(
                hidden_layer_sizes=(64, 32),
                max_iter=300,
                random_state=42,
                early_stopping=True,
            ),
        },
    ]


def _phishing_proba(estimator, X: np.ndarray) -> np.ndarray:
    """Return P(Phishing | X) where class 0 = Phishing."""
    proba = estimator.predict_proba(X)
    classes = list(getattr(estimator, "classes_", [0, 1]))
    phish_idx = classes.index(0) if 0 in classes else 0
    return np.clip(proba[:, phish_idx], 0.0, 1.0)


def _eval_heldout_metrics(estimator, X_test: np.ndarray, y_test: np.ndarray) -> dict:
    """Evaluate classification & calibration metrics on held-out test data (Phishing=0)."""
    y_pred = estimator.predict(X_test)
    p_phish = _phishing_proba(estimator, X_test)
    y_test_phish = (y_test == 0).astype(int)
    y_pred_phish = (p_phish >= 0.5).astype(int)

    prob_true, prob_pred = calibration_curve(y_test_phish, p_phish, n_bins=10)
    return {
        "y_pred": y_pred,
        "y_prob": _phishing_proba_legit(estimator, X_test),
        "p_phish": p_phish,
        "test_acc": float(accuracy_score(y_test, y_pred)),
        "test_auc": float(roc_auc_score(y_test_phish, p_phish)),
        "brier_score": float(brier_score_loss(y_test_phish, p_phish)),
        "precision": float(precision_score(y_test_phish, y_pred_phish, zero_division=0)),
        "recall": float(recall_score(y_test_phish, y_pred_phish, zero_division=0)),
        "f1_score": float(f1_score(y_test_phish, y_pred_phish, zero_division=0)),
        "calibration_bins": [
            {"pred_mean": float(round(pp, 4)), "true_frac": float(round(pt, 4))}
            for pp, pt in zip(prob_pred, prob_true)
        ],
    }


def _phishing_proba_legit(estimator, X: np.ndarray) -> np.ndarray:
    """Return P(Legitimate | X) where class 1 = Legitimate (for ROC/evaluate.py)."""
    proba = estimator.predict_proba(X)
    classes = list(getattr(estimator, "classes_", [0, 1]))
    legit_idx = classes.index(1) if 1 in classes else 1
    return np.clip(proba[:, legit_idx], 0.0, 1.0)


def train_all(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    feature_names: list[str] | None = None,
    artifacts_dir: str = ARTIFACTS_DIR,
    pipeline_mode: str = "url11",
) -> dict:
    """
    Train all models with 5-fold stratified CV on X_train, select best model via CV
    (zero test leakage), train Stacking Ensemble, and evaluate all 8 models on X_test.
    """
    print("\n" + "=" * 60)
    print(f"MODEL TRAINING ({pipeline_mode} | {X_train.shape[1]} features)")
    print("=" * 60)

    os.makedirs(artifacts_dir, exist_ok=True)
    models = get_models()
    results = []
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    for cfg in models:
        name = cfg["name"]
        model = cfg["model"]
        print(f"\n  [{cfg['weight']}] Training {name} ...")

        t0 = time.time()
        cv_scores = cross_validate(
            model,
            X_train,
            y_train,
            cv=cv,
            scoring={"accuracy": "accuracy", "roc_auc": "roc_auc"},
            n_jobs=-1,
        )
        model.fit(X_train, y_train)
        train_time = time.time() - t0

        heldout = _eval_heldout_metrics(model, X_test, y_test)
        res = {
            "name": name,
            "short": cfg["short"],
            "weight": cfg["weight"],
            "model": model,
            "cv_acc": float(cv_scores["test_accuracy"].mean()),
            "cv_auc": float(cv_scores["test_roc_auc"].mean()),
            "train_time": float(train_time),
            **heldout,
        }
        results.append(res)

        print(f"     CV   Acc={res['cv_acc']:.4f}  AUC={res['cv_auc']:.4f}")
        print(
            f"     Test Acc={res['test_acc']:.4f}  AUC={res['test_auc']:.4f}  "
            f"Brier={res['brier_score']:.4f}  F1={res['f1_score']:.4f}  Time={train_time:.2f}s"
        )

    # Select best single model STRICTLY using training CV metrics (never test_acc!)
    results.sort(key=lambda r: (r["cv_acc"], r["cv_auc"]), reverse=True)

    print("\n  -- Model Ranking (Selected by 5-Fold Training CV; Evaluated on Held-Out Test) --")
    print(
        f"  {'#':<3} {'Model':<22} {'Weight':<11} {'CV Acc':>8} {'CV AUC':>8} "
        f"{'Test Acc':>9} {'Test AUC':>9} {'Brier':>7} {'Time':>7}"
    )
    print("  " + "-" * 90)
    for rank, r in enumerate(results, 1):
        star = " * BEST (CV)" if rank == 1 else ""
        print(
            f"  {rank:<3} {r['name']:<22} {r['weight']:<11} "
            f"{r['cv_acc']:>8.4f} {r['cv_auc']:>8.4f} "
            f"{r['test_acc']:>9.4f} {r['test_auc']:>9.4f} "
            f"{r['brier_score']:>7.4f} {r['train_time']:>6.2f}s{star}"
        )

    best = results[0]
    best_model_path = os.path.join(artifacts_dir, "best_model.pkl")
    all_results_path = os.path.join(artifacts_dir, "all_results.pkl")
    stack_path = os.path.join(artifacts_dir, "best_stack.pkl")
    metadata_path = os.path.join(artifacts_dir, "model_metadata.json")

    joblib.dump(best["model"], best_model_path)
    print(f"\n  [SAVE] Best model by CV ({best['name']}) -> '{best_model_path}'")

    # ---- Stacking Ensemble ----
    print("\n  Training Stacking Ensemble ...")
    base_estimators = [
        ("nb", GaussianNB()),
        ("lr", LogisticRegression(max_iter=2000, random_state=42)),
        ("dt", DecisionTreeClassifier(max_depth=10, random_state=42)),
        ("rf", RandomForestClassifier(n_estimators=100, max_depth=10, n_jobs=-1, random_state=42)),
        ("mlp", MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=300, random_state=42, early_stopping=True)),
        ("xgb", XGBClassifier(eval_metric="logloss", random_state=42)),
        ("lgb", LGBMClassifier(random_state=42, verbose=-1)),
    ]
    meta_est = LogisticRegression(max_iter=2000, random_state=42)
    stack_clf = StackingClassifier(
        estimators=base_estimators, final_estimator=meta_est, cv=5, n_jobs=-1
    )

    t0 = time.time()
    stack_cv_scores = cross_validate(
        stack_clf,
        X_train,
        y_train,
        cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=42),
        scoring={"accuracy": "accuracy", "roc_auc": "roc_auc"},
        n_jobs=1,
    )
    stack_clf.fit(X_train, y_train)
    stack_time = time.time() - t0
    stack_heldout = _eval_heldout_metrics(stack_clf, X_test, y_test)

    stack_res = {
        "name": "Stacking Ensemble",
        "short": "STACK",
        "weight": "Heavy",
        "model": stack_clf,
        "cv_acc": float(stack_cv_scores["test_accuracy"].mean()),
        "cv_auc": float(stack_cv_scores["test_roc_auc"].mean()),
        "train_time": float(stack_time),
        **stack_heldout,
    }
    results.append(stack_res)

    joblib.dump(results, all_results_path)
    joblib.dump(stack_clf, stack_path)

    metadata = {
        "pipeline_mode": pipeline_mode,
        "feature_count": int(X_train.shape[1]),
        "feature_names": list(feature_names) if feature_names is not None else [],
        "selection_criterion": "5-fold Stratified CV on X_train (cv_acc, tie-broken by cv_auc)",
        "best_model": best["name"],
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "total_samples": int(len(X_train) + len(X_test)),
        "label_mapping": {"0": "Phishing", "1": "Legitimate"},
        "models": [
            {
                "name": r["name"],
                "short": r["short"],
                "weight": r["weight"],
                "cv_acc": round(r["cv_acc"], 6),
                "cv_auc": round(r["cv_auc"], 6),
                "test_acc": round(r["test_acc"], 6),
                "test_auc": round(r["test_auc"], 6),
                "brier_score": round(r["brier_score"], 6),
                "precision": round(r["precision"], 6),
                "recall": round(r["recall"], 6),
                "f1_score": round(r["f1_score"], 6),
                "train_time": round(r["train_time"], 3),
                "calibration_bins": r["calibration_bins"],
                "is_best": r["name"] == best["name"],
                "is_stack": r["short"] == "STACK",
            }
            for r in results
        ],
    }
    with open(metadata_path, "w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2)

    print(f"  [SAVE] All {len(results)} model results -> '{all_results_path}'")
    print(f"  [SAVE] Stacking model -> '{stack_path}' (Acc={stack_res['test_acc']:.4f}, AUC={stack_res['test_auc']:.4f})")
    print(f"  [SAVE] Metadata & calibration -> '{metadata_path}'")
    print("=" * 60 + "\n")
    return {"best": best, "all": results, "metadata": metadata}


if __name__ == "__main__":
    from data_loader import load_data
    from feature_extractor import URL_FEATURE_NAMES
    from preprocess import preprocess

    df = load_data()
    data = preprocess(df, feature_names=URL_FEATURE_NAMES)
    train_all(
        data["X_train"],
        data["y_train"],
        data["X_test"],
        data["y_test"],
        feature_names=data["feature_names"],
        pipeline_mode="url11",
    )
