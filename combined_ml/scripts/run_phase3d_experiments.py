"""run_phase3d_experiments.py -- Phase 3D URL-only fallback tuning, calibration, routing & final test eval."""

from __future__ import annotations

import json
import os
import sys
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import StratifiedGroupKFold

_HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(_HERE))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from combined_ml.explainability.phase3c_robustness import HTML_AND_CONTENT_COLS  # noqa: E402
from combined_ml.explainability.phase3c_shap import (  # noqa: E402
    compute_file_sha256,
    load_frozen_phase3b_bundle,
    predict_phishing_proba,
)
from combined_ml.inference.live_router import Phase3DLiveRouter, evaluate_routed_dataframe  # noqa: E402
from combined_ml.training.baseline_preprocess import (  # noqa: E402
    build_preprocessing_pipeline,
    prepare_feature_matrix,
    verify_domain_disjoint_splits,
)
from combined_ml.training.baseline_trainer import RANDOM_SEED  # noqa: E402
from combined_ml.training.phase3b_tuner import (  # noqa: E402
    evaluate_pipeline_at_threshold,
    evaluate_probabilities,
)
from combined_ml.training.phase3d_fallback import (  # noqa: E402
    FALLBACK_FEATURE_SETS,
    build_fallback_estimator,
    build_feature_compatibility_matrix,
    evaluate_calibration_and_uncertainty,
    tune_fallback_candidate,
)


def _write_json(path: str, payload: Any) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)


def _oof_calibration_check(
    p_phish: np.ndarray,
    y_true: np.ndarray,
    domains: pd.Series,
) -> dict[str, Any]:
    """Check out-of-fold Platt (logistic) & Isotonic calibration on validation grouped by registrable_domain."""
    y_phish = (y_true == 0).astype(int)
    sgkf = StratifiedGroupKFold(n_splits=5)
    p_clipped = np.clip(p_phish, 1e-6, 1.0 - 1e-6)
    logits = np.log(p_clipped / (1.0 - p_clipped)).reshape(-1, 1)

    oof_platt = np.zeros_like(p_phish)
    oof_iso = np.zeros_like(p_phish)
    for tr_idx, va_idx in sgkf.split(logits, y_phish, groups=domains.astype(str)):
        lr = LogisticRegression(max_iter=1000)
        lr.fit(logits[tr_idx], y_phish[tr_idx])
        oof_platt[va_idx] = lr.predict_proba(logits[va_idx])[:, 1]

        iso = IsotonicRegression(out_of_bounds="clip")
        iso.fit(p_phish[tr_idx], y_phish[tr_idx])
        oof_iso[va_idx] = iso.predict(p_phish[va_idx])

    raw_brier = float(brier_score_loss(y_phish, p_phish))
    platt_brier = float(brier_score_loss(y_phish, oof_platt))
    iso_brier = float(brier_score_loss(y_phish, oof_iso))
    return {
        "uncalibrated_brier": round(raw_brier, 6),
        "oof_platt_brier": round(platt_brier, 6),
        "oof_isotonic_brier": round(iso_brier, 6),
    }


def main() -> None:
    models_dir = os.path.join(PROJECT_ROOT, "combined_ml", "models", "phase3d")
    results_dir = os.path.join(PROJECT_ROOT, "combined_ml", "results", "phase3d")
    reports_dir = os.path.join(PROJECT_ROOT, "combined_ml", "reports", "phase3d")
    for d in (models_dir, results_dir, reports_dir):
        os.makedirs(d, exist_ok=True)

    print("=" * 72, flush=True)
    print("PhishGuard AI -- Phase 3D Fallback Development & Live Readiness", flush=True)
    print("=" * 72, flush=True)

    # 1. Load frozen Phase 3B model & verify read-only hashes
    bundle = load_frozen_phase3b_bundle(PROJECT_ROOT)
    initial_hashes = bundle["hashes"]

    splits_dir = os.path.join(PROJECT_ROOT, "combined_data", "processed", "v2_splits")
    comb_dir = os.path.join(splits_dir, "combined_grouped")
    train_df = pd.read_parquet(os.path.join(comb_dir, "train_split.parquet"))
    val_df = pd.read_parquet(os.path.join(comb_dir, "val_split.parquet"))
    test_df = pd.read_parquet(os.path.join(comb_dir, "test_split.parquet"))
    verify_domain_disjoint_splits(train_df, val_df, test_df)

    _, y_train = prepare_feature_matrix(train_df)
    _, y_val = prepare_feature_matrix(val_df)
    _, y_test = prepare_feature_matrix(test_df)

    compat = build_feature_compatibility_matrix()
    _write_json(os.path.join(results_dir, "feature_compatibility.json"), compat)
    print(f"[1/6] Verified domain-disjoint splits & feature compatibility matrix.", flush=True)

    # 2. Tune URL-only fallback models across url_20 and url_domain_23 (Train -> Val ONLY)
    print("\n[2/6] Tuning dedicated URL-only fallback models (url_20 & url_domain_23)...", flush=True)
    candidates: list[dict[str, Any]] = []
    pipelines_by_key: dict[str, Any] = {}
    val_probas_by_key: dict[str, np.ndarray] = {}

    for fset_name, f_cols in FALLBACK_FEATURE_SETS.items():
        for m_short in ("LGB", "XGB", "RF"):
            res = tune_fallback_candidate(
                m_short,
                fset_name,
                f_cols,
                train_df,
                y_train,
                val_df,
                y_val,
                random_state=RANDOM_SEED,
                log_progress=True,
            )
            pipe = res.pop("pipeline")
            v_proba = res.pop("val_proba")
            key = f"{fset_name}__{m_short}"
            pipelines_by_key[key] = pipe
            val_probas_by_key[key] = v_proba
            candidates.append(res)

    # Save best model per algorithm across candidate feature sets
    for m_short in ("LGB", "XGB", "RF"):
        best_alg = max(
            [c for c in candidates if c["model_short"] == m_short],
            key=lambda c: (c["val_metrics_default_0_50"]["pr_auc"] or 0.0, c["val_metrics_default_0_50"]["roc_auc"] or 0.0),
        )
        b_key = f"{best_alg['feature_set_name']}__{m_short}"
        joblib.dump(pipelines_by_key[b_key], os.path.join(models_dir, f"fallback_{m_short.lower()}.joblib"))

    # Rank overall fallback candidates on Validation PR-AUC, tie-broken by ROC-AUC and F1
    ranked = sorted(
        candidates,
        key=lambda c: (
            c["val_metrics_default_0_50"]["pr_auc"] or 0.0,
            c["val_metrics_default_0_50"]["roc_auc"] or 0.0,
            c["val_metrics_recommended_threshold"]["f1_score"],
        ),
        reverse=True,
    )
    winner = ranked[0]
    win_key = f"{winner['feature_set_name']}__{winner['model_short']}"
    win_pipe = pipelines_by_key[win_key]
    win_val_proba = val_probas_by_key[win_key]
    win_thresh = float(winner["recommended_threshold"])

    sel_fallback_path = os.path.join(models_dir, "selected_fallback_model.joblib")
    joblib.dump(win_pipe, sel_fallback_path)

    _write_json(
        os.path.join(results_dir, "fallback_validation_results.json"),
        {
            "selected_key": win_key,
            "candidates_ranked": ranked,
        },
    )
    _write_json(
        os.path.join(results_dir, "fallback_threshold_config.json"),
        {
            "selected_model_short": winner["model_short"],
            "selected_model_name": winner["model_name"],
            "feature_set_name": winner["feature_set_name"],
            "feature_count": winner["feature_count"],
            "fallback_features": winner["features"],
            "best_params": winner["best_params"],
            "frozen_fallback_threshold": win_thresh,
            "combined_model_threshold_reference": bundle["threshold"],
            "fallback_threshold_sweep": winner["threshold_sweep"],
            "model_artifact": os.path.relpath(sel_fallback_path, PROJECT_ROOT),
        },
    )
    print(
        f"\n   [FROZEN FALLBACK WINNER] {winner['model_name']} ({winner['feature_set_name']}, "
        f"{winner['feature_count']}f, th={win_thresh:.2f}) | Val PR-AUC={winner['val_metrics_default_0_50']['pr_auc']:.4f} "
        f"| Rec={winner['val_metrics_recommended_threshold']['phishing_recall']:.4f} "
        f"| FPR={winner['val_metrics_recommended_threshold']['fpr']:.4f}",
        flush=True,
    )

    # 3. Confidence, Calibration & Uncertainty Analysis on Validation (Frozen 3B & Selected 3D Fallback)
    print("\n[3/6] Analyzing calibration & uncertainty regions on validation...", flush=True)
    comb_val_proba = predict_phishing_proba(bundle["pipeline"], val_df[bundle["features"]].astype(float))
    cal_payload = {
        "combined_lgb_55": {
            **evaluate_calibration_and_uncertainty(comb_val_proba, y_val, threshold=bundle["threshold"]),
            "oof_calibration_check": _oof_calibration_check(comb_val_proba, y_val, val_df["registrable_domain"]),
        },
        "fallback_url_only": {
            **evaluate_calibration_and_uncertainty(win_val_proba, y_val, threshold=win_thresh),
            "oof_calibration_check": _oof_calibration_check(win_val_proba, y_val, val_df["registrable_domain"]),
        },
    }
    _write_json(os.path.join(results_dir, "confidence_calibration.json"), cal_payload)
    print(
        f"      Combined 55f Brier={cal_payload['combined_lgb_55']['brier_score']:.4f} ECE={cal_payload['combined_lgb_55']['ece_10bin']:.4f} | "
        f"Fallback Brier={cal_payload['fallback_url_only']['brier_score']:.4f} ECE={cal_payload['fallback_url_only']['ece_10bin']:.4f}",
        flush=True,
    )

    # 4. Cross-Source & Within-Source Evaluation of Fallback Candidate
    print("\n[4/6] Evaluating URL-only fallback across within-source & cross-source splits...", flush=True)

    def _fit_and_eval_fallback(tr_df: pd.DataFrame, ev_df: pd.DataFrame, cols: list[str], thresh: float) -> dict[str, Any]:
        X_tr_f, y_tr_f = prepare_feature_matrix(tr_df, cols)
        X_ev_f, y_ev_f = prepare_feature_matrix(ev_df, cols)
        est = build_fallback_estimator(winner["model_short"], winner["best_params"], y_tr_f)
        pipe = build_preprocessing_pipeline(est, scale=False)
        pipe.fit(X_tr_f, y_tr_f)
        m_th, _ = evaluate_pipeline_at_threshold(pipe, X_ev_f, y_ev_f, threshold=thresh)
        m_50, _ = evaluate_pipeline_at_threshold(pipe, X_ev_f, y_ev_f, threshold=0.50)
        return {
            "train_rows": int(len(X_tr_f)),
            "eval_rows": int(len(X_ev_f)),
            "feature_count": int(len(cols)),
            "metrics_at_frozen_thresh": m_th,
            "metrics_at_0_50": m_50,
        }

    within_cs_res: dict[str, Any] = {"within_source": {}, "cross_source": {}}
    for src in ("ariyadasa_2021", "compphish_v4"):
        s_tr = pd.read_parquet(os.path.join(splits_dir, f"within_{src}", "train_split.parquet"))
        s_va = pd.read_parquet(os.path.join(splits_dir, f"within_{src}", "val_split.parquet"))
        s_te = pd.read_parquet(os.path.join(splits_dir, f"within_{src}", "test_split.parquet"))
        verify_domain_disjoint_splits(s_tr, s_va, s_te)
        within_cs_res["within_source"][src] = {
            "val": _fit_and_eval_fallback(s_tr, s_va, winner["features"], win_thresh),
            "test": _fit_and_eval_fallback(s_tr, s_te, winner["features"], win_thresh),
        }

    for cs_name in ("ariyadasa_to_compphish", "compphish_to_ariyadasa"):
        c_tr = pd.read_parquet(os.path.join(splits_dir, f"cross_{cs_name}", "train.parquet"))
        c_te = pd.read_parquet(os.path.join(splits_dir, f"cross_{cs_name}", "test.parquet"))
        verify_domain_disjoint_splits(c_tr, None, c_te)
        res_win = _fit_and_eval_fallback(c_tr, c_te, winner["features"], win_thresh)
        within_cs_res["cross_source"][cs_name] = res_win
        m = res_win["metrics_at_frozen_thresh"]
        print(
            f"      Cross-{cs_name:<22} | Rec={m['phishing_recall']:.4f} | FPR={m['fpr']:.4f} | PR-AUC={m['pr_auc']:.4f} | Acc={m['accuracy']:.4f}",
            flush=True,
        )
    _write_json(os.path.join(results_dir, "cross_source_fallback.json"), within_cs_res)

    # 5. Missing-HTML & Empty-DOM Routing Evaluation (Controlled Validation Deep Copies)
    print("\n[5/6] Evaluating missing-HTML and empty-DOM routing policies on validation copies...", flush=True)
    router = Phase3DLiveRouter(
        combined_pipeline=bundle["pipeline"],
        combined_features=bundle["features"],
        combined_threshold=bundle["threshold"],
        fallback_pipeline=win_pipe,
        fallback_features=winner["features"],
        fallback_threshold=win_thresh,
    )

    val_missing_100 = val_df.copy(deep=True)
    val_missing_100["html_available"] = 0.0
    for c in HTML_AND_CONTENT_COLS:
        val_missing_100[c] = np.nan

    rng = np.random.default_rng(RANDOM_SEED)
    val_missing_25 = val_df.copy(deep=True)
    m25 = rng.random(len(val_missing_25)) < 0.25
    val_missing_25.loc[m25, "html_available"] = 0.0
    for c in HTML_AND_CONTENT_COLS:
        val_missing_25.loc[m25, c] = np.nan

    val_empty_dom = val_df.copy(deep=True)
    val_empty_dom["html_available"] = 1.0
    for c in HTML_AND_CONTENT_COLS:
        val_empty_dom[c] = 0.0

    routing_eval = {
        "clean_val_routed_fallback_policy": evaluate_routed_dataframe(router, val_df, y_val, empty_dom_policy="fallback_to_url"),
        "clean_val_routed_mark_uncertain": evaluate_routed_dataframe(router, val_df, y_val, empty_dom_policy="mark_uncertain"),
        "clean_val_routed_insufficient_content": evaluate_routed_dataframe(router, val_df, y_val, empty_dom_policy="insufficient_page_content"),
        "missing_html_100pct_routed": evaluate_routed_dataframe(router, val_missing_100, y_val, empty_dom_policy="fallback_to_url"),
        "missing_html_25pct_routed": evaluate_routed_dataframe(router, val_missing_25, y_val, empty_dom_policy="fallback_to_url"),
        "empty_dom_policy_fallback_to_url": evaluate_routed_dataframe(router, val_empty_dom, y_val, empty_dom_policy="fallback_to_url"),
        "empty_dom_policy_mark_uncertain": evaluate_routed_dataframe(router, val_empty_dom, y_val, empty_dom_policy="mark_uncertain"),
        "empty_dom_policy_insufficient_page_content": evaluate_routed_dataframe(router, val_empty_dom, y_val, empty_dom_policy="insufficient_page_content"),
    }
    _write_json(os.path.join(results_dir, "routing_evaluation.json"), routing_eval)
    for k, v in routing_eval.items():
        em = v["effective_metrics_on_predicted"]
        rec_s = f"{em['phishing_recall']:.4f}" if "phishing_recall" in em else "N/A"
        fpr_s = f"{em['fpr']:.4f}" if "fpr" in em else "N/A"
        print(
            f"      {k:<42} | Cov={v['coverage_rate']:.3f} Unc={v['uncertain_rate']:.3f} | Rec={rec_s} FPR={fpr_s}",
            flush=True,
        )

    # 6. Single Final Evaluation on Frozen Held-Out Test Set + Legacy References
    print("\n[6/6] Evaluating frozen Phase 3D fallback & router ONCE on untouched test_split...", flush=True)
    X_test_f, y_test_f = prepare_feature_matrix(test_df, winner["features"])
    test_fallback_frozen, _ = evaluate_pipeline_at_threshold(win_pipe, X_test_f, y_test_f, threshold=win_thresh)
    test_fallback_0_50, _ = evaluate_pipeline_at_threshold(win_pipe, X_test_f, y_test_f, threshold=0.50)

    test_routed_mark_uncertain = evaluate_routed_dataframe(router, test_df, y_test, empty_dom_policy="mark_uncertain")
    test_routed_fallback = evaluate_routed_dataframe(router, test_df, y_test, empty_dom_policy="fallback_to_url")

    with open(os.path.join(PROJECT_ROOT, "combined_ml", "results", "phase3a_baseline_results.json"), "r", encoding="utf-8") as fh:
        p3a = json.load(fh)
    with open(os.path.join(PROJECT_ROOT, "combined_ml", "results", "phase3b", "final_test_results.json"), "r", encoding="utf-8") as fh:
        p3b = json.load(fh)

    final_payload = {
        "frozen_fallback": {
            "model_short": winner["model_short"],
            "model_name": winner["model_name"],
            "feature_set": winner["feature_set_name"],
            "feature_count": winner["feature_count"],
            "frozen_threshold": win_thresh,
            "best_params": winner["best_params"],
            "val_metrics_at_frozen_threshold": winner["val_metrics_recommended_threshold"],
            "test_metrics_at_frozen_threshold": test_fallback_frozen,
            "test_metrics_at_0_50": test_fallback_0_50,
        },
        "routed_test_evaluation": {
            "empty_dom_policy_mark_uncertain": test_routed_mark_uncertain,
            "empty_dom_policy_fallback_to_url": test_routed_fallback,
        },
        "comparison_references": {
            "phase3a_url_only_val": [r for r in p3a["feature_ablation"] if r["feature_group"] == "A_url_only"],
            "phase3b_combined_lgb_test": p3b["held_out_test_metrics_at_frozen_threshold"],
            "legacy_url11_uci_random_split": p3a["legacy_url11_reference"],
        },
    }
    _write_json(os.path.join(results_dir, "final_test_results.json"), final_payload)

    # Verify SHA-256 hashes of frozen Phase 3B files remained 100% untouched
    for key, orig_hash in initial_hashes.items():
        path = (
            bundle["paths"]["model_path"]
            if key == "selected_phase3b_candidate.joblib"
            else (bundle["paths"]["feat_path"] if key == "selected_features.json" else bundle["paths"]["thresh_path"])
        )
        if compute_file_sha256(path) != orig_hash:
            raise AssertionError(f"Phase 3B artifact {key} modified unexpectedly!")

    _write_json(
        os.path.join(results_dir, "phase3d_artifact_manifest.json"),
        {
            "phase3b_hashes_verified_unchanged": initial_hashes,
            "selected_fallback_model": os.path.relpath(sel_fallback_path, PROJECT_ROOT),
            "fallback_threshold_config": "combined_ml/results/phase3d/fallback_threshold_config.json",
            "final_test_results": "combined_ml/results/phase3d/final_test_results.json",
        },
    )

    print("\n" + "=" * 72, flush=True)
    print(
        f"[FROZEN TEST RESULT - URL FALLBACK] {winner['model_name']} ({winner['feature_set_name']}, th={win_thresh:.2f}) -> "
        f"Acc={test_fallback_frozen['accuracy']:.4f} | Prec={test_fallback_frozen['precision']:.4f} | "
        f"Rec={test_fallback_frozen['phishing_recall']:.4f} | F1={test_fallback_frozen['f1_score']:.4f} | "
        f"ROC-AUC={test_fallback_frozen['roc_auc']:.4f} | PR-AUC={test_fallback_frozen['pr_auc']:.4f} | "
        f"FPR={test_fallback_frozen['fpr']:.4f}",
        flush=True,
    )
    print("=" * 72, flush=True)


if __name__ == "__main__":
    main()
