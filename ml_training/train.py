"""
train.py -- Train lightweight ML models for phishing detection.
"""

import os
import warnings
import time
import numpy as np
import joblib

from sklearn.naive_bayes       import GaussianNB
from sklearn.linear_model      import LogisticRegression
from sklearn.tree              import DecisionTreeClassifier
from sklearn.ensemble          import RandomForestClassifier, StackingClassifier
from sklearn.neural_network    import MLPClassifier
from sklearn.model_selection   import StratifiedKFold, cross_validate
from sklearn.metrics           import roc_auc_score, accuracy_score

from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

warnings.filterwarnings("ignore")

# Resolve ml_model folder relative to this file (ml_training/ -> ../ml_model/)
_HERE           = os.path.dirname(os.path.abspath(__file__))
ARTIFACTS_DIR   = os.path.join(_HERE, '..', 'ml_model')
BEST_MODEL_PATH = os.path.join(ARTIFACTS_DIR, "best_model.pkl")
ALL_RESULTS_PATH= os.path.join(ARTIFACTS_DIR, "all_results.pkl")


def get_models() -> list[dict]:
    """Define models to be trained."""
    return [
        {
            "name"   : "Random Forest",
            "short"  : "RF",
            "weight" : "Moderate",
            "model"  : RandomForestClassifier(n_estimators=100, max_depth=10,
                                              n_jobs=-1, random_state=42),
            "params" : {},
        },
        {
            "name"   : "LightGBM",
            "short"  : "LGB",
            "weight" : "Heavy",
            "model"  : LGBMClassifier(random_state=42),
            "params" : {},
        },
    ]


def train_all(X_train: np.ndarray,
              y_train: np.ndarray,
              X_test:  np.ndarray,
              y_test:  np.ndarray) -> dict:
    """Train all models with cross-validation and evaluate on test set."""
    print("\n" + "=" * 60)
    print("MODEL TRAINING")
    print("=" * 60)

    os.makedirs(ARTIFACTS_DIR, exist_ok=True)
    models  = get_models()
    models += [
        {
            "name": "XGBoost",
            "short": "XGB",
            "weight": "Heavy",
            "model": XGBClassifier(use_label_encoder=False, eval_metric="logloss", random_state=42),
            "params": {},
        },
        {
            "name": "LightGBM",
            "short": "LGB",
            "weight": "Heavy",
            "model": LGBMClassifier(random_state=42),
            "params": {},
        },
    ]
    results = []
    cv      = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    for cfg in models:
        name  = cfg["name"]
        model = cfg["model"]
        print(f"\n  [{cfg['weight']}] Training {name} ...")

        t0 = time.time()
        cv_scores = cross_validate(
            model, X_train, y_train,
            cv=cv,
            scoring={"accuracy": "accuracy", "roc_auc": "roc_auc"},
            n_jobs=-1
        )
        train_time = time.time() - t0

        model.fit(X_train, y_train)
        y_pred  = model.predict(X_test)
        y_prob  = model.predict_proba(X_test)[:, 1]

        test_acc = accuracy_score(y_test, y_pred)
        test_auc = roc_auc_score(y_test, y_prob)

        res = {
            "name"       : name,
            "short"      : cfg["short"],
            "weight"     : cfg["weight"],
            "model"      : model,
            "cv_acc"     : cv_scores["test_accuracy"].mean(),
            "cv_auc"     : cv_scores["test_roc_auc"].mean(),
            "test_acc"   : test_acc,
            "test_auc"   : test_auc,
            "train_time" : train_time,
            "y_pred"     : y_pred,
            "y_prob"     : y_prob,
        }
        results.append(res)

        print(f"     CV  Acc={res['cv_acc']:.4f}  AUC={res['cv_auc']:.4f}")
        print(f"     Test Acc={test_acc:.4f}  AUC={test_auc:.4f}  Time={train_time:.2f}s")

    results.sort(key=lambda r: r["test_acc"], reverse=True)

    print("\n  -- Model Ranking (Test Accuracy) --")
    print(f"  {'#':<3} {'Model':<24} {'Weight':<12} {'CV Acc':>8} {'Test Acc':>10} {'AUC':>8} {'Time':>8}")
    print("  " + "-" * 75)
    for rank, r in enumerate(results, 1):
        star = " * BEST" if rank == 1 else ""
        print(f"  {rank:<3} {r['name']:<24} {r['weight']:<12} "
              f"{r['cv_acc']:>8.4f} {r['test_acc']:>10.4f} "
              f"{r['test_auc']:>8.4f} {r['train_time']:>7.2f}s{star}")

    best = results[0]
    joblib.dump(best["model"], BEST_MODEL_PATH)
    joblib.dump(results, ALL_RESULTS_PATH)
    print(f"\n  [SAVE] Best model ({best['name']}) -> '{BEST_MODEL_PATH}'")
    print("=" * 60 + "\n")

    # ---- Stacking Ensemble ----
    print("\n  Training Stacking Ensemble ...")
    base_estimators = [
        ('nb',  GaussianNB()),
        ('lr',  LogisticRegression(max_iter=2000, random_state=42)),
        ('dt',  DecisionTreeClassifier(max_depth=10, random_state=42)),
        ('rf',  RandomForestClassifier(n_estimators=100, max_depth=10, n_jobs=-1, random_state=42)),
        ('mlp', MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=300, random_state=42, early_stopping=True)),
        ('xgb', XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)),
        ('lgb', LGBMClassifier(random_state=42))
    ]
    meta_est  = LogisticRegression(max_iter=2000, random_state=42)
    stack_clf = StackingClassifier(estimators=base_estimators, final_estimator=meta_est, cv=5, n_jobs=-1)
    t0 = time.time()
    stack_clf.fit(X_train, y_train)
    y_pred_stack = stack_clf.predict(X_test)
    y_prob_stack = stack_clf.predict_proba(X_test)[:, 1]
    stack_acc    = accuracy_score(y_test, y_pred_stack)
    stack_auc    = roc_auc_score(y_test, y_prob_stack)
    stack_time   = time.time() - t0
    stack_res = {
        "name": "Stacking Ensemble", "short": "STACK", "weight": "Heavy",
        "model": stack_clf,
        "cv_acc": stack_acc, "cv_auc": stack_auc,
        "test_acc": stack_acc, "test_auc": stack_auc,
        "train_time": stack_time,
        "y_pred": y_pred_stack, "y_prob": y_prob_stack,
    }
    results.append(stack_res)
    STACK_PATH = os.path.join(ARTIFACTS_DIR, "best_stack.pkl")
    joblib.dump(stack_clf, STACK_PATH)
    print(f"\n  [SAVE] Stacking model -> '{STACK_PATH}' (Acc={stack_acc:.4f}, AUC={stack_auc:.4f})")
    return {"best": best, "all": results}


if __name__ == "__main__":
    from data_loader import load_data
    from preprocess  import preprocess
    df   = load_data()
    data = preprocess(df)
    train_all(data["X_train"], data["y_train"],
              data["X_test"],  data["y_test"])
