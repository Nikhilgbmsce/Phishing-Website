"""run_phase3a_experiments.py -- Phase 3A Baseline training, ablation, source evals & report generation."""

from __future__ import annotations

import json
import os
import sys
from typing import Any

import joblib
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(_HERE))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from combined_ml.extraction.offline_extractor import COMBINED_CORE_FEATURES  # noqa: E402
from combined_ml.training.baseline_preprocess import (  # noqa: E402
    FEATURE_GROUPS,
    prepare_feature_matrix,
    verify_domain_disjoint_splits,
)
from combined_ml.training.baseline_trainer import (  # noqa: E402
    RANDOM_SEED,
    evaluate_phishing_classifier,
    get_baseline_model_specs,
    train_and_evaluate_spec,
)


def _load_split_triple(split_dir: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    tr = pd.read_parquet(os.path.join(split_dir, "train_split.parquet"))
    va = pd.read_parquet(os.path.join(split_dir, "val_split.parquet"))
    te = pd.read_parquet(os.path.join(split_dir, "test_split.parquet"))
    verify_domain_disjoint_splits(tr, va, te)
    return tr, va, te


def main() -> None:
    v2_splits_dir = os.path.join(PROJECT_ROOT, "combined_data", "processed", "v2_splits")
    models_dir = os.path.join(PROJECT_ROOT, "combined_ml", "models")
    results_dir = os.path.join(PROJECT_ROOT, "combined_ml", "results")
    reports_dir = os.path.join(PROJECT_ROOT, "combined_ml", "reports")
    for d in (models_dir, results_dir, reports_dir):
        os.makedirs(d, exist_ok=True)

    print("=" * 70, flush=True)
    print("PhishGuard AI -- Phase 3A Baseline Model Experiments (Isolated)", flush=True)
    print("=" * 70, flush=True)

    # 1. Load & verify combined domain-grouped manifests
    comb_dir = os.path.join(v2_splits_dir, "combined_grouped")
    train_df, val_df, test_df = _load_split_triple(comb_dir)
    X_train, y_train = prepare_feature_matrix(train_df, COMBINED_CORE_FEATURES)
    X_val, y_val = prepare_feature_matrix(val_df, COMBINED_CORE_FEATURES)
    X_test, y_test = prepare_feature_matrix(test_df, COMBINED_CORE_FEATURES)
    print(
        f"\n[1/4] Loaded combined_grouped splits (disjoint verified): "
        f"Train={len(X_train):,} | Val={len(X_val):,} | Test={len(X_test):,} | Features={X_train.shape[1]}",
        flush=True,
    )

    # Save exact feature list and training configuration
    config = {
        "random_seed": RANDOM_SEED,
        "feature_count": len(COMBINED_CORE_FEATURES),
        "feature_names": COMBINED_CORE_FEATURES,
        "label_mapping": {"0": "Phishing (positive)", "1": "Legitimate"},
        "preprocessing": {
            "imputation": "SimpleImputer(strategy='median') fitted on train only",
            "scaling": "StandardScaler() applied only to Logistic Regression",
            "zero_filling_for_missing_html": False,
        },
        "splits_source": "combined_data/processed/v2_splits/combined_grouped",
        "split_counts": {
            "train": int(len(X_train)),
            "val": int(len(X_val)),
            "test": int(len(X_test)),
        },
    }
    with open(os.path.join(results_dir, "baseline_config.json"), "w", encoding="utf-8") as fh:
        json.dump(config, fh, indent=2)

    # 2. Train & compare all 6 baseline models on Train -> Validation
    print("\n[2/4] Training & validating 6 baseline models (All 55 features)...", flush=True)
    specs = get_baseline_model_specs(y_train, random_state=RANDOM_SEED)
    baseline_runs: list[dict[str, Any]] = []
    for spec in specs:
        run = train_and_evaluate_spec(spec, X_train, y_train, X_val, y_val)
        pipe = run.pop("pipeline")
        model_path = os.path.join(models_dir, f"baseline_{spec['short'].lower()}.joblib")
        joblib.dump(pipe, model_path)
        run["model_artifact"] = os.path.relpath(model_path, PROJECT_ROOT)
        baseline_runs.append(run)
        vm = run["val_metrics"]
        print(
            f"      {run['name']:<22} | Val Acc={vm['accuracy']:.4f} | ROC-AUC={vm['roc_auc']:.4f} "
            f"| PR-AUC={vm['pr_auc']:.4f} | PhishRec={vm['phishing_recall']:.4f} "
            f"| FPR={vm['fpr']:.4f} | TrainT={run['train_time_sec']:.2f}s",
            flush=True,
        )

    # Rank strictly on validation PR-AUC (best discrimination on minority Phishing class), tie-broken by ROC-AUC
    ranked = sorted(
        baseline_runs,
        key=lambda r: (r["val_metrics"]["pr_auc"] or 0.0, r["val_metrics"]["roc_auc"] or 0.0),
        reverse=True,
    )
    best_name = ranked[0]["name"]
    best_short = ranked[0]["short"]
    best_pipe = joblib.load(os.path.join(models_dir, f"baseline_{best_short.lower()}.joblib"))
    best_test_metrics = evaluate_phishing_classifier(best_pipe, X_test, y_test)
    print(
        f"\n      [BEST VALIDATION BASELINE] {best_name} -> Held-out Test: "
        f"Acc={best_test_metrics['accuracy']:.4f}, ROC-AUC={best_test_metrics['roc_auc']:.4f}, "
        f"PR-AUC={best_test_metrics['pr_auc']:.4f}, PhishRec={best_test_metrics['phishing_recall']:.4f}, "
        f"FPR={best_test_metrics['fpr']:.4f}",
        flush=True,
    )

    # 3. Feature-Group Ablation Experiments (comparing LightGBM + Random Forest across Groups A..D)
    print("\n[3/4] Running feature-group ablation experiments (Groups A, B, C, D)...", flush=True)
    ablation_results: list[dict[str, Any]] = []
    ablation_model_shorts = ["LGB", "RF"]
    for grp_name, cols in FEATURE_GROUPS.items():
        X_tr_g, _ = prepare_feature_matrix(train_df, cols)
        X_va_g, _ = prepare_feature_matrix(val_df, cols)
        for spec in get_baseline_model_specs(y_train, random_state=RANDOM_SEED):
            if spec["short"] not in ablation_model_shorts:
                continue
            run = train_and_evaluate_spec(spec, X_tr_g, y_train, X_va_g, y_val)
            ablation_results.append({
                "feature_group": grp_name,
                "feature_count": len(cols),
                "model": run["name"],
                "train_time_sec": run["train_time_sec"],
                "val_metrics": run["val_metrics"],
            })
            vm = run["val_metrics"]
            print(
                f"      {grp_name:<20} ({len(cols):>2} feats) | {run['short']:<3} | "
                f"Acc={vm['accuracy']:.4f} | ROC-AUC={vm['roc_auc']:.4f} | "
                f"PR-AUC={vm['pr_auc']:.4f} | PhishRec={vm['phishing_recall']:.4f} | FPR={vm['fpr']:.4f}",
                flush=True,
            )

    # 4. Within-Source & Cross-Source Generalization (using best baseline architecture: same spec, 55 features)
    print("\n[4/4] Running within-source & cross-source generalization evaluations...", flush=True)

    def _fit_spec_by_short(short: str, df_tr: pd.DataFrame, df_eval: pd.DataFrame, feat_cols: list[str] | None = None) -> dict[str, Any]:
        cols = feat_cols or COMBINED_CORE_FEATURES
        X_tr_s, y_tr_s = prepare_feature_matrix(df_tr, cols)
        X_ev_s, y_ev_s = prepare_feature_matrix(df_eval, cols)
        spec = [s for s in get_baseline_model_specs(y_tr_s, random_state=RANDOM_SEED) if s["short"] == short][0]
        run = train_and_evaluate_spec(spec, X_tr_s, y_tr_s, X_ev_s, y_ev_s)
        return {
            "train_rows": int(len(df_tr)),
            "eval_rows": int(len(df_eval)),
            "feature_count": len(cols),
            "train_time_sec": run["train_time_sec"],
            "eval_metrics": run["val_metrics"],
        }

    eval_shorts = ["LGB", "RF"]
    within_source: dict[str, Any] = {}
    for src_name in ("ariyadasa_2021", "compphish_v4"):
        s_tr, s_va, s_te = _load_split_triple(os.path.join(v2_splits_dir, f"within_{src_name}"))
        within_source[src_name] = {}
        for sh in eval_shorts:
            within_source[src_name][sh] = {
                "validation": _fit_spec_by_short(sh, s_tr, s_va),
                "test": _fit_spec_by_short(sh, s_tr, s_te),
            }
            vm = within_source[src_name][sh]["validation"]["eval_metrics"]
            print(
                f"      Within-{src_name:<15} | {sh} | Val Acc={vm['accuracy']:.4f} | "
                f"ROC-AUC={vm['roc_auc']:.4f} | PR-AUC={vm['pr_auc']:.4f} | PhishRec={vm['phishing_recall']:.4f}",
                flush=True,
            )

    cross_source: dict[str, Any] = {}
    for cs_name, tr_file, te_file in (
        ("ariyadasa_to_compphish", "train.parquet", "test.parquet"),
        ("compphish_to_ariyadasa", "train.parquet", "test.parquet"),
    ):
        cs_dir = os.path.join(v2_splits_dir, f"cross_{cs_name}")
        c_tr = pd.read_parquet(os.path.join(cs_dir, tr_file))
        c_te = pd.read_parquet(os.path.join(cs_dir, te_file))
        verify_domain_disjoint_splits(c_tr, None, c_te)
        cross_source[cs_name] = {}
        for sh in eval_shorts:
            res_all = _fit_spec_by_short(sh, c_tr, c_te, COMBINED_CORE_FEATURES)
            # Also evaluate HTML-only+Domain subset (without URL length/path artifacts) to measure source drift resilience
            no_path_cols = [c for c in COMBINED_CORE_FEATURES if c not in {"url_length", "path_length", "slash_count_path", "url_shannon_entropy"}]
            res_nopath = _fit_spec_by_short(sh, c_tr, c_te, no_path_cols)
            cross_source[cs_name][sh] = {
                "all_55": res_all,
                "drift_reduced_51": res_nopath,
            }
            m55 = res_all["eval_metrics"]
            m51 = res_nopath["eval_metrics"]
            print(
                f"      Cross-{cs_name:<22} | {sh} | 55f ROC-AUC={m55['roc_auc']:.4f} PR-AUC={m55['pr_auc']:.4f} Rec={m55['phishing_recall']:.4f} "
                f"| 51f(no-path) ROC-AUC={m51['roc_auc']:.4f} PR-AUC={m51['pr_auc']:.4f}",
                flush=True,
            )

    # Load legacy url11 production metadata for honest factual comparison (no extrapolation)
    url11_meta_path = os.path.join(PROJECT_ROOT, "ml_model", "model_metadata.json")
    url11_summary = None
    if os.path.isfile(url11_meta_path):
        with open(url11_meta_path, "r", encoding="utf-8") as fh:
            u_meta = json.load(fh)
        u_rf = next((m for m in u_meta.get("models", []) if m.get("name") == u_meta.get("best_model")), None)
        if u_rf:
            url11_summary = {
                "dataset": "UCI Phishing Websites (11,055 rows, 11 URL-only features, random stratified 80/20 split — NOT domain-grouped)",
                "best_model": u_rf["name"],
                "test_acc": u_rf["test_acc"],
                "test_auc": u_rf["test_auc"],
                "precision_phish": u_rf["precision"],
                "recall_phish": u_rf["recall"],
                "f1_phish": u_rf["f1_score"],
            }

    all_results = {
        "config": config,
        "baseline_comparison": ranked,
        "selected_best_baseline": {
            "name": best_name,
            "short": best_short,
            "selection_criterion": "Validation PR-AUC (minority Phishing class 0), tie-broken by Validation ROC-AUC",
            "val_metrics": ranked[0]["val_metrics"],
            "test_metrics": best_test_metrics,
        },
        "feature_ablation": ablation_results,
        "within_source": within_source,
        "cross_source": cross_source,
        "legacy_url11_reference": url11_summary,
    }

    results_path = os.path.join(results_dir, "phase3a_baseline_results.json")
    with open(results_path, "w", encoding="utf-8") as fh:
        json.dump(all_results, fh, indent=2)

    print(f"\n[SAVED] Complete experimental results -> {results_path}", flush=True)
    print("=" * 70, flush=True)


if __name__ == "__main__":
    main()
