"""run_phase3c_analysis.py -- Isolated Phase 3C SHAP explainability, robustness & error analysis."""

from __future__ import annotations

import json
import os
import sys
from typing import Any

import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(_HERE))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from combined_ml.explainability.phase3c_robustness import (  # noqa: E402
    explain_local_samples,
    run_cross_source_explainability,
    run_robustness_scenarios,
    run_test_error_analysis,
    save_local_explanation_plot,
    save_robustness_plot,
)
from combined_ml.explainability.phase3c_shap import (  # noqa: E402
    compute_file_sha256,
    extract_phishing_shap,
    load_frozen_phase3b_bundle,
    save_global_shap_plots,
    summarize_global_shap,
)
from combined_ml.training.baseline_preprocess import verify_domain_disjoint_splits  # noqa: E402


def _write_json(path: str, payload: Any) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)


def main() -> None:
    results_dir = os.path.join(PROJECT_ROOT, "combined_ml", "results", "phase3c")
    reports_dir = os.path.join(PROJECT_ROOT, "combined_ml", "reports", "phase3c")
    plots_dir = os.path.join(reports_dir, "plots")
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(plots_dir, exist_ok=True)

    print("=" * 72, flush=True)
    print("PhishGuard AI -- Phase 3C Explainability & Robustness Analysis", flush=True)
    print("=" * 72, flush=True)

    # 1. Load frozen Phase 3B model & verify read-only SHA-256 baseline
    bundle = load_frozen_phase3b_bundle(PROJECT_ROOT)
    pipeline = bundle["pipeline"]
    features = bundle["features"]
    threshold = bundle["threshold"]
    initial_hashes = bundle["hashes"]
    print(
        f"[1/6] Loaded frozen Phase 3B LightGBM | features={len(features)} | "
        f"threshold={threshold:.2f} | phish_idx={bundle['phish_class_index']}",
        flush=True,
    )

    splits_dir = os.path.join(PROJECT_ROOT, "combined_data", "processed", "v2_splits", "combined_grouped")
    train_df = pd.read_parquet(os.path.join(splits_dir, "train_split.parquet"))
    val_df = pd.read_parquet(os.path.join(splits_dir, "val_split.parquet"))
    test_df = pd.read_parquet(os.path.join(splits_dir, "test_split.parquet"))
    verify_domain_disjoint_splits(train_df, val_df, test_df)

    # 2. Step 1 -- Global Explainability across full Validation set (n = 9,455)
    print(f"\n[2/6] Computing global TreeExplainer SHAP values on validation set ({len(val_df):,} rows)...", flush=True)
    X_val = val_df[features].astype(float)
    val_shap = extract_phishing_shap(pipeline, X_val, features, verify_additivity=True)
    global_summary = summarize_global_shap(
        val_shap["shap_values_phish"],
        features,
        X_imputed_df=val_shap["X_imputed_df"],
    )
    global_summary["expected_value_phish"] = round(float(val_shap["expected_value_phish"]), 6)
    global_summary["max_prob_reconstruction_error"] = round(float(val_shap["max_prob_reconstruction_error"]), 8)

    global_plots = save_global_shap_plots(
        val_shap["shap_values_phish"],
        val_shap["X_imputed_df"],
        global_summary,
        plots_dir,
        max_beeswarm_samples=3000,
        random_state=42,
    )
    _write_json(os.path.join(results_dir, "global_shap_summary.json"), global_summary)
    print(
        f"      Additivity max prob diff={global_summary['max_prob_reconstruction_error']:.2e} | "
        + ", ".join(f"{g['category']}={g['share_of_total']*100:.1f}%" for g in global_summary["group_contributions"]),
        flush=True,
    )

    # 3. Step 2 -- Local Explainability on untouched Test samples (TP/FN/TN/FP)
    print("\n[3/6] Generating local SHAP explanations on representative test samples...", flush=True)
    local_res = explain_local_samples(pipeline, test_df, features, threshold, samples_per_quadrant=2)
    local_plot = save_local_explanation_plot(local_res, plots_dir)
    local_res["plot_path"] = os.path.relpath(local_plot, PROJECT_ROOT)
    _write_json(os.path.join(results_dir, "local_explanations.json"), local_res)
    print(f"      Explained {len(local_res['selected_samples'])} representative test samples (2 per TP/FN/TN/FP).", flush=True)

    # 4. Step 3 -- Robustness Analysis on controlled Validation deep copies
    print("\n[4/6] Running robustness evaluation on controlled validation copies...", flush=True)
    robustness_rows = run_robustness_scenarios(pipeline, val_df, features, threshold, random_state=42)
    rob_plot = save_robustness_plot(robustness_rows, plots_dir)
    _write_json(
        os.path.join(results_dir, "robustness_results.json"),
        {"scenarios": robustness_rows, "plot_path": os.path.relpath(rob_plot, PROJECT_ROOT)},
    )
    for r in robustness_rows:
        m = r["metrics"]
        print(
            f"      {r['scenario']:<34} | Acc={m['accuracy']:.4f} | Rec={m['phishing_recall']:.4f} "
            f"| FPR={m['fpr']:.4f} | PR-AUC={m['pr_auc']:.4f} | Flip={r['prediction_flip_rate_vs_clean']:.4f}",
            flush=True,
        )

    # 5. Step 4 -- Post-hoc Held-Out Test Error Analysis (no retuning)
    print("\n[5/6] Analyzing held-out test False Positives & False Negatives...", flush=True)
    error_res = run_test_error_analysis(pipeline, test_df, features, threshold)
    _write_json(os.path.join(results_dir, "error_analysis.json"), error_res)
    print(
        f"      Test errors: FP={error_res['counts']['fp']} | FN={error_res['counts']['fn']} | "
        f"By source: " + ", ".join(f"{s}(FPR={d['fpr']:.4f},FNR={d['fnr']:.4f})" for s, d in error_res["source_error_breakdown"].items()),
        flush=True,
    )

    # 6. Step 5 -- Cross-Source Explainability (Ariyadasa vs CompPhish)
    print("\n[6/6] Running cross-source SHAP explainability comparison (Ariyadasa vs CompPhish)...", flush=True)
    cross_res = run_cross_source_explainability(pipeline, val_df, features, threshold, plots_dir)
    cross_res["plot_path"] = os.path.relpath(cross_res["plot_path"], PROJECT_ROOT)
    _write_json(os.path.join(results_dir, "cross_source_explainability.json"), cross_res)

    # Strict SHA-256 preservation verification after all computations
    for key, orig_hash in initial_hashes.items():
        path = (
            bundle["paths"]["model_path"]
            if key == "selected_phase3b_candidate.joblib"
            else (bundle["paths"]["feat_path"] if key == "selected_features.json" else bundle["paths"]["thresh_path"])
        )
        cur_hash = compute_file_sha256(path)
        if cur_hash != orig_hash:
            raise AssertionError(f"Frozen Phase 3B artifact {key} hash changed during Phase 3C!")

    manifest = {
        "phase3b_hashes_verified_unchanged": initial_hashes,
        "global_plots": {k: os.path.relpath(v, PROJECT_ROOT) for k, v in global_plots.items()},
        "local_plot": local_res["plot_path"],
        "robustness_plot": os.path.relpath(rob_plot, PROJECT_ROOT),
        "cross_source_plot": cross_res["plot_path"],
    }
    _write_json(os.path.join(results_dir, "phase3c_artifact_manifest.json"), manifest)
    print(f"\n[DONE] Phase 3C outputs written to {results_dir} & {plots_dir}", flush=True)


if __name__ == "__main__":
    main()
