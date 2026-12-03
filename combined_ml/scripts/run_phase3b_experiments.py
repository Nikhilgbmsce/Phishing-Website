"""run_phase3b_experiments.py -- Phase 3B hyperparameter tuning, threshold tuning, ablation, cross-source & final test eval."""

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
    build_preprocessing_pipeline,
    prepare_feature_matrix,
    verify_domain_disjoint_splits,
)
from combined_ml.training.baseline_trainer import RANDOM_SEED, _extract_phishing_proba  # noqa: E402
from combined_ml.training.phase3b_analysis import (  # noqa: E402
    DRIFT_REDUCED_51_FEATURES,
    DRIFT_URL_ARTIFACTS,
    PHASE3B_ABLATION_GROUPS,
    analyze_correlated_features,
    compute_native_and_group_importance,
    compute_val_permutation_importance,
    evaluate_tuned_spec_on_split,
)
from combined_ml.training.phase3b_tuner import (  # noqa: E402
    THRESHOLDS_TO_COMPARE,
    build_estimator_from_params,
    evaluate_pipeline_at_threshold,
    evaluate_probabilities,
    sweep_thresholds,
    tune_model_on_val,
)


def _load_split_triple(split_dir: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    tr = pd.read_parquet(os.path.join(split_dir, "train_split.parquet"))
    va = pd.read_parquet(os.path.join(split_dir, "val_split.parquet"))
    te = pd.read_parquet(os.path.join(split_dir, "test_split.parquet"))
    verify_domain_disjoint_splits(tr, va, te)
    return tr, va, te


def _write_json(path: str, payload: Any) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)


def main() -> None:
    v2_splits_dir = os.path.join(PROJECT_ROOT, "combined_data", "processed", "v2_splits")
    models_dir = os.path.join(PROJECT_ROOT, "combined_ml", "models", "phase3b")
    results_dir = os.path.join(PROJECT_ROOT, "combined_ml", "results", "phase3b")
    reports_dir = os.path.join(PROJECT_ROOT, "combined_ml", "reports", "phase3b")
    for d in (models_dir, results_dir, reports_dir):
        os.makedirs(d, exist_ok=True)

    print("=" * 72, flush=True)
    print("PhishGuard AI -- Phase 3B Hyperparameter Tuning & Optimization (Isolated)", flush=True)
    print("=" * 72, flush=True)

    # 1. Load & verify combined domain-grouped manifests (Test untouched until Step 6)
    comb_dir = os.path.join(v2_splits_dir, "combined_grouped")
    train_df, val_df, test_df = _load_split_triple(comb_dir)
    X_train, y_train = prepare_feature_matrix(train_df, COMBINED_CORE_FEATURES)
    X_val, y_val = prepare_feature_matrix(val_df, COMBINED_CORE_FEATURES)
    print(
        f"\n[1/6] Loaded combined_grouped (disjoint verified): "
        f"Train={len(X_train):,} | Val={len(X_val):,} | Test(frozen)={len(test_df):,} | Features={X_train.shape[1]}",
        flush=True,
    )

    # Load Phase 3A baseline results for before/after comparison
    p3a_path = os.path.join(PROJECT_ROOT, "combined_ml", "results", "phase3a_baseline_results.json")
    with open(p3a_path, "r", encoding="utf-8") as fh:
        p3a_results = json.load(fh)
    p3a_by_short = {row["short"]: row for row in p3a_results["baseline_comparison"]}

    # 2. Hyperparameter Tuning + Threshold Sweeps (Train -> Val ONLY)
    print("\n[2/6] Running reproducible hyperparameter tuning (Train -> Val only)...", flush=True)
    tuned_summaries: dict[str, Any] = {}
    tuned_pipelines: dict[str, Any] = {}
    hp_configs: dict[str, Any] = {
        "random_seed": RANDOM_SEED,
        "label_mapping": {"0": "Phishing (positive)", "1": "Legitimate"},
        "models": {},
    }

    for model_short in ("XGB", "LGB", "RF"):
        print(f"\n   -> Tuning {model_short}...", flush=True)
        res = tune_model_on_val(model_short, X_train, y_train, X_val, y_val, random_state=RANDOM_SEED)
        pipe = res.pop("pipeline")
        tuned_pipelines[model_short] = pipe

        model_path = os.path.join(models_dir, f"tuned_{model_short.lower()}.joblib")
        joblib.dump(pipe, model_path)
        res["model_artifact"] = os.path.relpath(model_path, PROJECT_ROOT)
        tuned_summaries[model_short] = res

        hp_configs["models"][model_short] = {
            "model_name": res["model_name"],
            "search_strategy": res["search_strategy"],
            "best_params": res["best_params"],
            "best_trial_index": res["best_trial_index"],
            "best_train_time_sec": res["best_train_time_sec"],
            "recommended_threshold": res["recommended_threshold"],
            "model_artifact": res["model_artifact"],
        }

        vm0 = res["val_metrics_default_0_50"]
        vmo = res["val_metrics_optimized_threshold"]
        print(
            f"   [BEST {model_short}] @0.50: PR-AUC={vm0['pr_auc']:.4f} | ROC-AUC={vm0['roc_auc']:.4f} "
            f"| Rec={vm0['phishing_recall']:.4f} | FPR={vm0['fpr']:.4f} | F1={vm0['f1_score']:.4f}\n"
            f"               @{res['recommended_threshold']:.2f}: PR-AUC={vmo['pr_auc']:.4f} "
            f"| Rec={vmo['phishing_recall']:.4f} | FPR={vmo['fpr']:.4f} | F1={vmo['f1_score']:.4f}",
            flush=True,
        )

    _write_json(os.path.join(results_dir, "hyperparameter_configs.json"), hp_configs)

    # 3. Feature Importance, Validation Permutation Importance & Correlation Analysis
    print("\n[3/6] Computing native & validation permutation importance + feature correlations...", flush=True)
    # Rank tuned models by Val PR-AUC (at 0.50), tie-broken by Val ROC-AUC
    ranked_shorts = sorted(
        ("XGB", "LGB", "RF"),
        key=lambda sh: (
            tuned_summaries[sh]["val_metrics_default_0_50"]["pr_auc"] or 0.0,
            tuned_summaries[sh]["val_metrics_default_0_50"]["roc_auc"] or 0.0,
        ),
        reverse=True,
    )
    top_tuned_short = ranked_shorts[0]

    native_imp_by_model: dict[str, Any] = {}
    perm_imp_by_model: dict[str, Any] = {}
    for sh in ("XGB", "LGB", "RF"):
        native_imp_by_model[sh] = compute_native_and_group_importance(tuned_pipelines[sh], COMBINED_CORE_FEATURES)
        print(
            f"      Native group shares ({sh}): "
            + ", ".join(f"{g['category']}={g['importance_share']:.3f}" for g in native_imp_by_model[sh]["group_contributions"]),
            flush=True,
        )

    # Compute full-validation permutation importance for top 2 tuned GBDT models (XGB & LGB)
    for sh in ranked_shorts[:2]:
        print(f"      Permutation importance on Val ({len(X_val):,} rows) for {sh}...", flush=True)
        perm_imp_by_model[sh] = compute_val_permutation_importance(
            tuned_pipelines[sh], X_val, y_val, n_repeats=5, max_samples=len(X_val), random_state=RANDOM_SEED
        )

    correlated_pairs = analyze_correlated_features(X_train, threshold=0.80)
    print(f"      Found {len(correlated_pairs)} feature pairs with |r| >= 0.80 on X_train.", flush=True)

    feature_importance_report = {
        "native_importance": native_imp_by_model,
        "validation_permutation_importance": perm_imp_by_model,
        "correlated_pairs_abs_r_ge_0_80": correlated_pairs,
    }
    _write_json(os.path.join(results_dir, "feature_importance_report.json"), feature_importance_report)

    # 4. Feature Ablation on Validation (All 55, URL-only 20, URL+HTML 43, Drift-reduced 51)
    print("\n[4/6] Running tuned feature-group ablations on validation split...", flush=True)
    ablation_rows: list[dict[str, Any]] = []
    drift_51_threshold_sweeps: dict[str, Any] = {}
    drift_51_pipelines: dict[str, Any] = {}

    for group_name, cols in PHASE3B_ABLATION_GROUPS.items():
        for sh in ("XGB", "LGB", "RF"):
            params = tuned_summaries[sh]["best_params"]
            X_tr_sub, _ = prepare_feature_matrix(train_df, cols)
            X_va_sub, _ = prepare_feature_matrix(val_df, cols)
            est = build_estimator_from_params(sh, params, y_train)
            pipe_sub = build_preprocessing_pipeline(est, scale=False)
            pipe_sub.fit(X_tr_sub, y_train)
            val_m0, val_p = evaluate_pipeline_at_threshold(pipe_sub, X_va_sub, y_val, threshold=0.50)

            row: dict[str, Any] = {
                "feature_group": group_name,
                "feature_count": len(cols),
                "model_short": sh,
                "val_metrics_default_0_50": val_m0,
            }
            if group_name == "D_drift_reduced_51":
                sw = sweep_thresholds(val_p, y_val)
                rec_th = float(sw["recommended"]["threshold"])
                row["recommended_threshold"] = rec_th
                row["val_metrics_optimized_threshold"] = evaluate_probabilities(
                    val_p, y_val, threshold=rec_th, predict_time_sec=val_m0["predict_time_sec"]
                )
                drift_51_threshold_sweeps[sh] = sw
                drift_51_pipelines[sh] = pipe_sub
            ablation_rows.append(row)
            print(
                f"      {group_name:<20} ({len(cols):>2}f) | {sh} | PR-AUC={val_m0['pr_auc']:.4f} "
                f"| ROC-AUC={val_m0['roc_auc']:.4f} | Rec={val_m0['phishing_recall']:.4f} | FPR={val_m0['fpr']:.4f}",
                flush=True,
            )

    # 5. Within-Source & Cross-Source Robustness (all_55 vs drift_reduced_51)
    print("\n[5/6] Evaluating within-source & cross-source generalization (all_55 vs drift_reduced_51)...", flush=True)
    def _fit_once(model_short: str, params: dict[str, Any], tr_df: pd.DataFrame, cols: list[str]):
        X_tr, y_tr = prepare_feature_matrix(tr_df, cols)
        est = build_estimator_from_params(model_short, params, y_tr)
        pipe = build_preprocessing_pipeline(est, scale=False)
        pipe.fit(X_tr, y_tr)
        return pipe, len(X_tr)

    def _eval_fitted(pipe: Any, n_tr: int, ev_df: pd.DataFrame, cols: list[str], threshold: float) -> dict[str, Any]:
        X_ev, y_ev = prepare_feature_matrix(ev_df, cols)
        m, _ = evaluate_pipeline_at_threshold(pipe, X_ev, y_ev, threshold=threshold)
        return {"train_rows": int(n_tr), "eval_rows": int(len(X_ev)), "feature_count": int(len(cols)), "eval_metrics": m}

    within_source: dict[str, Any] = {}
    for src_name in ("ariyadasa_2021", "compphish_v4"):
        s_tr, s_va, s_te = _load_split_triple(os.path.join(v2_splits_dir, f"within_{src_name}"))
        within_source[src_name] = {}
        for sh in ("XGB", "LGB", "RF"):
            params = tuned_summaries[sh]["best_params"]
            rec_th = tuned_summaries[sh]["recommended_threshold"]
            p55, n55 = _fit_once(sh, params, s_tr, COMBINED_CORE_FEATURES)
            p51, n51 = _fit_once(sh, params, s_tr, DRIFT_REDUCED_51_FEATURES)
            within_source[src_name][sh] = {
                "all_55_val_0_50": _eval_fitted(p55, n55, s_va, COMBINED_CORE_FEATURES, 0.50),
                "all_55_val_opt_th": _eval_fitted(p55, n55, s_va, COMBINED_CORE_FEATURES, rec_th),
                "drift_51_val_0_50": _eval_fitted(p51, n51, s_va, DRIFT_REDUCED_51_FEATURES, 0.50),
                "all_55_test_0_50": _eval_fitted(p55, n55, s_te, COMBINED_CORE_FEATURES, 0.50),
                "drift_51_test_0_50": _eval_fitted(p51, n51, s_te, DRIFT_REDUCED_51_FEATURES, 0.50),
            }
            m55 = within_source[src_name][sh]["all_55_val_0_50"]["eval_metrics"]
            m51 = within_source[src_name][sh]["drift_51_val_0_50"]["eval_metrics"]
            print(
                f"      Within-{src_name:<14} | {sh} | 55f Val PR-AUC={m55['pr_auc']:.4f} Rec={m55['phishing_recall']:.4f} FPR={m55['fpr']:.4f} "
                f"| 51f Val PR-AUC={m51['pr_auc']:.4f} Rec={m51['phishing_recall']:.4f} FPR={m51['fpr']:.4f}",
                flush=True,
            )

    cross_source: dict[str, Any] = {}
    for cs_name in ("ariyadasa_to_compphish", "compphish_to_ariyadasa"):
        cs_dir = os.path.join(v2_splits_dir, f"cross_{cs_name}")
        c_tr = pd.read_parquet(os.path.join(cs_dir, "train.parquet"))
        c_te = pd.read_parquet(os.path.join(cs_dir, "test.parquet"))
        verify_domain_disjoint_splits(c_tr, None, c_te)
        cross_source[cs_name] = {}
        for sh in ("XGB", "LGB", "RF"):
            params = tuned_summaries[sh]["best_params"]
            rec_th_55 = tuned_summaries[sh]["recommended_threshold"]
            rec_th_51 = drift_51_threshold_sweeps[sh]["recommended"]["threshold"]
            p55, n55 = _fit_once(sh, params, c_tr, COMBINED_CORE_FEATURES)
            p51, n51 = _fit_once(sh, params, c_tr, DRIFT_REDUCED_51_FEATURES)
            res_55_def = _eval_fitted(p55, n55, c_te, COMBINED_CORE_FEATURES, 0.50)
            res_55_opt = _eval_fitted(p55, n55, c_te, COMBINED_CORE_FEATURES, rec_th_55)
            res_51_def = _eval_fitted(p51, n51, c_te, DRIFT_REDUCED_51_FEATURES, 0.50)
            res_51_opt = _eval_fitted(p51, n51, c_te, DRIFT_REDUCED_51_FEATURES, rec_th_51)
            cross_source[cs_name][sh] = {
                "all_55_default_0_50": res_55_def,
                "all_55_opt_threshold": res_55_opt,
                "drift_reduced_51_default_0_50": res_51_def,
                "drift_reduced_51_opt_threshold": res_51_opt,
            }
            e55 = res_55_def["eval_metrics"]
            e51 = res_51_def["eval_metrics"]
            print(
                f"      Cross-{cs_name:<22} | {sh} | 55f PR-AUC={e55['pr_auc']:.4f} Rec={e55['phishing_recall']:.4f} FPR={e55['fpr']:.4f} "
                f"| 51f PR-AUC={e51['pr_auc']:.4f} Rec={e51['phishing_recall']:.4f} FPR={e51['fpr']:.4f}",
                flush=True,
            )

    # 6. Freeze Best Candidate from Validation ONLY -> Single Final Evaluation on Held-Out Test Set
    print("\n[6/6] Freezing best candidate from Validation & evaluating ONCE on untouched Test split...", flush=True)
    best_tuned_row = tuned_summaries[top_tuned_short]
    # Check whether drift_reduced_51 keeps combined_grouped Val PR-AUC within 0.005 while materially boosting cross-source robustness
    val_pr_55 = float(best_tuned_row["val_metrics_default_0_50"]["pr_auc"])
    drift_51_best_row = next(
        r for r in ablation_rows if r["feature_group"] == "D_drift_reduced_51" and r["model_short"] == top_tuned_short
    )
    val_pr_51 = float(drift_51_best_row["val_metrics_default_0_50"]["pr_auc"])

    # Compute mean cross-source PR-AUC and FPR across both directions for 55f vs 51f on top_tuned_short
    cs_mean_pr_55 = sum(cross_source[d][top_tuned_short]["all_55_default_0_50"]["eval_metrics"]["pr_auc"] for d in cross_source) / 2.0
    cs_mean_pr_51 = sum(cross_source[d][top_tuned_short]["drift_reduced_51_default_0_50"]["eval_metrics"]["pr_auc"] for d in cross_source) / 2.0
    cs_mean_fpr_55 = sum(cross_source[d][top_tuned_short]["all_55_default_0_50"]["eval_metrics"]["fpr"] for d in cross_source) / 2.0
    cs_mean_fpr_51 = sum(cross_source[d][top_tuned_short]["drift_reduced_51_default_0_50"]["eval_metrics"]["fpr"] for d in cross_source) / 2.0

    # Primary selection balances combined_grouped Validation PR-AUC with generalization:
    # Keep all_55 unless drift_51 loses <= 0.005 Val PR-AUC AND improves mean cross-source PR-AUC & reduces FPR.
    use_drift_51 = (
        (val_pr_55 - val_pr_51) <= 0.005
        and cs_mean_pr_51 >= cs_mean_pr_55
        and cs_mean_fpr_51 < cs_mean_fpr_55
    )

    if use_drift_51:
        frozen_feature_set_name = "drift_reduced_51"
        frozen_features = list(DRIFT_REDUCED_51_FEATURES)
        frozen_pipeline = drift_51_pipelines[top_tuned_short]
        frozen_threshold = float(drift_51_best_row["recommended_threshold"])
        frozen_val_metrics_default = drift_51_best_row["val_metrics_default_0_50"]
        frozen_val_metrics_opt = drift_51_best_row["val_metrics_optimized_threshold"]
        selection_reason = (
            f"{best_tuned_row['model_name']} with drift_reduced_51: within {val_pr_55 - val_pr_51:.4f} Val PR-AUC "
            f"of all_55 while achieving higher mean cross-source PR-AUC ({cs_mean_pr_51:.4f} vs {cs_mean_pr_55:.4f}) "
            f"and lower mean cross-source FPR ({cs_mean_fpr_51:.4f} vs {cs_mean_fpr_55:.4f})."
        )
    else:
        frozen_feature_set_name = "all_55"
        frozen_features = list(COMBINED_CORE_FEATURES)
        frozen_pipeline = tuned_pipelines[top_tuned_short]
        frozen_threshold = float(best_tuned_row["recommended_threshold"])
        frozen_val_metrics_default = best_tuned_row["val_metrics_default_0_50"]
        frozen_val_metrics_opt = best_tuned_row["val_metrics_optimized_threshold"]
        selection_reason = (
            f"{best_tuned_row['model_name']} with all_55 features achieved highest Validation PR-AUC ({val_pr_55:.4f} vs {val_pr_51:.4f} for 51f); "
            f"mean cross-source PR-AUC={cs_mean_pr_55:.4f} vs {cs_mean_pr_51:.4f} (51f), mean cross-source FPR={cs_mean_fpr_55:.4f} vs {cs_mean_fpr_51:.4f}."
        )

    selected_model_path = os.path.join(models_dir, "selected_phase3b_candidate.joblib")
    joblib.dump(frozen_pipeline, selected_model_path)

    selected_features_payload = {
        "frozen_feature_set_name": frozen_feature_set_name,
        "feature_count": len(frozen_features),
        "features": frozen_features,
        "excluded_drift_url_artifacts": list(DRIFT_URL_ARTIFACTS) if use_drift_51 else [],
        "selection_rationale": selection_reason,
    }
    _write_json(os.path.join(results_dir, "selected_features.json"), selected_features_payload)

    threshold_config_payload = {
        "thresholds_evaluated": THRESHOLDS_TO_COMPARE,
        "positive_class": "0 = Phishing",
        "selected_model_short": top_tuned_short,
        "frozen_feature_set": frozen_feature_set_name,
        "frozen_threshold": frozen_threshold,
        "all_55_threshold_sweeps": {sh: tuned_summaries[sh]["threshold_sweep"] for sh in ("XGB", "LGB", "RF")},
        "drift_51_threshold_sweeps": drift_51_threshold_sweeps,
    }
    _write_json(os.path.join(results_dir, "threshold_config.json"), threshold_config_payload)

    validation_results_payload = {
        "split_counts": {"train": len(train_df), "val": len(val_df), "test_frozen": len(test_df)},
        "phase3a_val_baselines": {sh: p3a_by_short[sh]["val_metrics"] for sh in ("XGB", "LGB", "RF")},
        "tuned_models_all_55": tuned_summaries,
        "ablation_val_results": ablation_rows,
        "within_source": within_source,
        "cross_source": cross_source,
    }
    _write_json(os.path.join(results_dir, "validation_results.json"), validation_results_payload)

    # Single final evaluation on untouched held-out test set
    X_test_sel, y_test_sel = prepare_feature_matrix(test_df, frozen_features)
    p_test = _extract_phishing_proba(frozen_pipeline, X_test_sel)
    _, _ = evaluate_pipeline_at_threshold(frozen_pipeline, X_test_sel, y_test_sel, threshold=frozen_threshold)
    test_metrics_opt = evaluate_probabilities(p_test, y_test_sel, threshold=frozen_threshold)
    test_metrics_0_50 = evaluate_probabilities(p_test, y_test_sel, threshold=0.50)

    # Phase 3A baseline test figures for honest comparison (XGB directly recorded; check LGB/RF from saved Phase 3A artifacts)
    p3a_test_refs: dict[str, Any] = {
        "XGB_phase3a": p3a_results["selected_best_baseline"]["test_metrics"],
    }
    for sh in ("LGB", "RF"):
        b_path = os.path.join(PROJECT_ROOT, "combined_ml", "models", f"baseline_{sh.lower()}.joblib")
        if os.path.isfile(b_path):
            b_pipe = joblib.load(b_path)
            X_te_55, y_te_55 = prepare_feature_matrix(test_df, COMBINED_CORE_FEATURES)
            b_m, _ = evaluate_pipeline_at_threshold(b_pipe, X_te_55, y_te_55, threshold=0.50)
            p3a_test_refs[f"{sh}_phase3a"] = b_m

    final_test_payload = {
        "frozen_candidate": {
            "model_short": top_tuned_short,
            "model_name": best_tuned_row["model_name"],
            "feature_set": frozen_feature_set_name,
            "feature_count": len(frozen_features),
            "best_params": best_tuned_row["best_params"],
            "frozen_threshold": frozen_threshold,
            "model_artifact": os.path.relpath(selected_model_path, PROJECT_ROOT),
            "selection_reason": selection_reason,
        },
        "validation_metrics_at_0_50": frozen_val_metrics_default,
        "validation_metrics_at_frozen_threshold": frozen_val_metrics_opt,
        "held_out_test_metrics_at_frozen_threshold": test_metrics_opt,
        "held_out_test_metrics_at_0_50": test_metrics_0_50,
        "phase3a_held_out_test_comparison": p3a_test_refs,
    }
    _write_json(os.path.join(results_dir, "final_test_results.json"), final_test_payload)

    # Save concise optimization summary inside combined_ml/reports/phase3b/
    summary_md = "\n".join(
        [
            "# Phase 3B Optimization Summary",
            "",
            f"- **Frozen Candidate**: `{best_tuned_row['model_name']}` (`{top_tuned_short}`)",
            f"- **Frozen Feature Set**: `{frozen_feature_set_name}` (`{len(frozen_features)}` features)",
            f"- **Frozen Classification Threshold**: `{frozen_threshold:.2f}` (class `0 = Phishing`)",
            "",
            "## Held-Out Domain-Grouped Test Comparison (`n = 9,445`)",
            "",
            "| Candidate | Thresh | Acc | Prec (0) | Recall (0) | F1 (0) | ROC-AUC | PR-AUC (0) | FPR | FNR |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            f"| Phase 3B **{best_tuned_row['model_name']} ({frozen_feature_set_name})** | {frozen_threshold:.2f} | **{test_metrics_opt['accuracy']:.4f}** | **{test_metrics_opt['precision']:.4f}** | **{test_metrics_opt['phishing_recall']:.4f}** | **{test_metrics_opt['f1_score']:.4f}** | **{test_metrics_opt['roc_auc']:.4f}** | **{test_metrics_opt['pr_auc']:.4f}** | **{test_metrics_opt['fpr']:.4f}** | **{test_metrics_opt['fnr']:.4f}** |",
            f"| Phase 3B {best_tuned_row['model_name']} (default thresh) | 0.50 | {test_metrics_0_50['accuracy']:.4f} | {test_metrics_0_50['precision']:.4f} | {test_metrics_0_50['phishing_recall']:.4f} | {test_metrics_0_50['f1_score']:.4f} | {test_metrics_0_50['roc_auc']:.4f} | {test_metrics_0_50['pr_auc']:.4f} | {test_metrics_0_50['fpr']:.4f} | {test_metrics_0_50['fnr']:.4f} |",
            f"| Phase 3A XGBoost baseline (55f) | 0.50 | {p3a_test_refs['XGB_phase3a']['accuracy']:.4f} | {p3a_test_refs['XGB_phase3a']['precision']:.4f} | {p3a_test_refs['XGB_phase3a']['phishing_recall']:.4f} | {p3a_test_refs['XGB_phase3a']['f1_score']:.4f} | {p3a_test_refs['XGB_phase3a']['roc_auc']:.4f} | {p3a_test_refs['XGB_phase3a']['pr_auc']:.4f} | {p3a_test_refs['XGB_phase3a']['fpr']:.4f} | {p3a_test_refs['XGB_phase3a']['fnr']:.4f} |",
        ]
    )
    with open(os.path.join(reports_dir, "optimization_summary.md"), "w", encoding="utf-8") as fh:
        fh.write(summary_md + "\n")

    print("\n" + "=" * 72, flush=True)
    print(
        f"[FROZEN TEST RESULT] {best_tuned_row['model_name']} ({frozen_feature_set_name}, th={frozen_threshold:.2f}) -> "
        f"Acc={test_metrics_opt['accuracy']:.4f} | Prec={test_metrics_opt['precision']:.4f} | "
        f"Rec={test_metrics_opt['phishing_recall']:.4f} | F1={test_metrics_opt['f1_score']:.4f} | "
        f"ROC-AUC={test_metrics_opt['roc_auc']:.4f} | PR-AUC={test_metrics_opt['pr_auc']:.4f} | "
        f"FPR={test_metrics_opt['fpr']:.4f}",
        flush=True,
    )
    print(f"[SAVED] Phase 3B results -> {results_dir}", flush=True)
    print("=" * 72, flush=True)


if __name__ == "__main__":
    main()
