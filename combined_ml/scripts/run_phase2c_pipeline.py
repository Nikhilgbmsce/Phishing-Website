"""run_phase2c_pipeline.py -- Phase 2C end-to-end Ariyadasa ingestion, combination, bias audit & splitting."""

from __future__ import annotations

import os
import sys

import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(_HERE))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from combined_ml.adapters.ariyadasa_adapter import build_ariyadasa_manifest  # noqa: E402
from combined_ml.adapters.compphish_adapter import build_compphish_manifest  # noqa: E402
from combined_ml.extraction.offline_extractor import run_offline_feature_extraction  # noqa: E402
from combined_ml.splitting.evaluation_splits_v2 import build_v2_evaluation_splits  # noqa: E402
from combined_ml.validation.bias_and_quality_v2 import generate_v2_quality_and_bias_report  # noqa: E402
from combined_ml.validation.combine_and_dedup import combine_and_deduplicate_v2  # noqa: E402


def _reconstruct_dedup_stats(manifest_dir: str, quarantine_dir: str, clean_df: pd.DataFrame) -> dict:
    raw_df = pd.read_parquet(os.path.join(manifest_dir, "combined_manifest_v2.parquet"))
    q_df = pd.read_parquet(os.path.join(quarantine_dir, "quarantined_samples_v2.parquet"))
    removal_breakdown: dict = {}
    if not q_df.empty:
        for reason, grp in q_df.groupby("quarantine_reason"):
            by_src = {str(k): int(v) for k, v in grp["source_dataset"].value_counts().to_dict().items()}
            removal_breakdown[str(reason)] = {"total": int(len(grp)), **by_src}
    all_rows = pd.concat([clean_df[["source_dataset", "html_status"]], q_df[["source_dataset", "html_status"]]], ignore_index=True)
    html_status_by_source = {
        str(src): {str(k): int(v) for k, v in grp["html_status"].value_counts().to_dict().items()}
        for src, grp in all_rows.groupby("source_dataset")
    }
    return {
        "raw_combined_total": int(len(raw_df)),
        "clean_retained_total": int(len(clean_df)),
        "quarantined_total": int(len(q_df)),
        "max_per_domain": 25,
        "removal_breakdown_by_reason_and_source": removal_breakdown,
        "raw_html_status_counts": {str(k): int(v) for k, v in all_rows["html_status"].value_counts().to_dict().items()},
        "raw_html_status_by_source": html_status_by_source,
    }


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Run Phase 2C combined dataset expansion pipeline")
    parser.add_argument("--from-clean", action="store_true", help="Reuse already-saved v2 clean & quarantine manifests")
    args = parser.parse_args()

    raw_comp = os.path.join(PROJECT_ROOT, "combined_data", "raw", "compphish")
    raw_ari = os.path.join(PROJECT_ROOT, "combined_data", "raw", "ariyadasa_2021")
    manifest_dir = os.path.join(PROJECT_ROOT, "combined_data", "manifests")
    quarantine_dir = os.path.join(PROJECT_ROOT, "combined_data", "quarantine")
    processed_dir = os.path.join(PROJECT_ROOT, "combined_data", "processed")
    reports_dir = os.path.join(PROJECT_ROOT, "combined_data", "reports")

    print("=" * 68, flush=True)
    print("PhishGuard AI -- Phase 2C Combined Dataset Expansion & Bias Audit", flush=True)
    print("=" * 68, flush=True)

    # Load existing Phase 2B CompPhish manifest if present (preserving Phase 2B), or build it
    comp_manifest_parquet = os.path.join(manifest_dir, "compphish_manifest.parquet")
    if os.path.isfile(comp_manifest_parquet):
        comp_df = pd.read_parquet(comp_manifest_parquet)
        comp_stats = {
            "source_file": "compphish_manifest.parquet",
            "total_discovered": int(len(comp_df)),
            "phishing_count": int((comp_df["label"] == 0).sum()),
            "legitimate_count": int((comp_df["label"] == 1).sum()),
            "paired_html_count": int(comp_df["html_path"].notna().sum()),
        }
        print(f"\n[1/5] Loaded existing CompPhish manifest ({len(comp_df):,} records).", flush=True)
    else:
        comp_res = build_compphish_manifest(raw_comp, manifest_dir)
        comp_df = comp_res["manifest_df"]
        comp_stats = {k: v for k, v in comp_res.items() if k != "manifest_df"}
        print(f"\n[1/5] Built CompPhish manifest ({len(comp_df):,} records).", flush=True)

    ari_manifest_parquet = os.path.join(manifest_dir, "ariyadasa_manifest.parquet")
    if os.path.isfile(ari_manifest_parquet):
        ari_df = pd.read_parquet(ari_manifest_parquet)
        ari_stats = {
            "source_file": "index.sql",
            "total_discovered": int(len(ari_df)),
            "phishing_count": int((ari_df["label"] == 0).sum()),
            "legitimate_count": int((ari_df["label"] == 1).sum()),
            "paired_html_count": int(ari_df["html_path"].notna().sum()),
            "valid_timestamp_count": int(ari_df["collection_timestamp"].notna().sum()),
        }
        print(f"\n[2/5] Loaded existing Ariyadasa manifest ({len(ari_df):,} records).", flush=True)
    else:
        print("\n[2/5] Parsing Ariyadasa index.sql & indexing dataset_part_*.zip archives...", flush=True)
        ari_res = build_ariyadasa_manifest(raw_ari, manifest_dir)
        ari_df = ari_res["manifest_df"]
        ari_stats = {k: v for k, v in ari_res.items() if k != "manifest_df"}
        print(
            f"      Ariyadasa discovered={ari_res['total_discovered']:,} "
            f"(Phish={ari_res['phishing_count']:,}, Legit={ari_res['legitimate_count']:,}), "
            f"Paired HTML={ari_res['paired_html_count']:,}, Indexed={ari_res['indexed_html_files']:,}, "
            f"Valid timestamps={ari_res['valid_timestamp_count']:,}",
            flush=True,
        )

    clean_v2_parquet = os.path.join(manifest_dir, "combined_clean_manifest_v2.parquet")
    if args.from_clean and os.path.isfile(clean_v2_parquet):
        clean_df = pd.read_parquet(clean_v2_parquet)
        st2 = _reconstruct_dedup_stats(manifest_dir, quarantine_dir, clean_df)
        print(
            f"\n[3/5] Reused saved clean manifest: Raw={st2['raw_combined_total']:,} -> "
            f"Clean={st2['clean_retained_total']:,}, Quarantined/Removed={st2['quarantined_total']:,}",
            flush=True,
        )
    else:
        print("\n[3/5] Combining manifests, inspecting HTML, deduplicating & quarantining conflicts...", flush=True)
        dedup_res = combine_and_deduplicate_v2(
            compphish_manifest=comp_df,
            ariyadasa_manifest=ari_df,
            manifest_dir=manifest_dir,
            quarantine_dir=quarantine_dir,
            max_per_domain=25,
        )
        clean_df = dedup_res["clean_df"]
        st2 = dedup_res["stats"]
        print(
            f"      Raw={st2['raw_combined_total']:,} -> Clean={st2['clean_retained_total']:,}, "
            f"Quarantined/Removed={st2['quarantined_total']:,}",
            flush=True,
        )

    print("\n[4/5] Running offline 55-feature extraction into combined_features_v2...", flush=True)
    ext_res = run_offline_feature_extraction(
        clean_df,
        processed_dir=processed_dir,
        progress_every=5000,
        output_basename="combined_features_v2",
    )
    print(
        f"      Extracted rows={ext_res['extracted_rows']:,} x {ext_res['feature_count']} features "
        f"(HTML ok={ext_res['parsed_html_success']:,}, parse_err={ext_res['html_parse_failures']:,})",
        flush=True,
    )

    v1_path = os.path.join(processed_dir, "combined_features_v1.parquet")
    v1_df = pd.read_parquet(v1_path) if os.path.isfile(v1_path) else None

    print("\n[5/5] Generating combined_quality_report + evaluation splits...", flush=True)
    q_res = generate_v2_quality_and_bias_report(
        compphish_adapter_stats=comp_stats,
        ariyadasa_adapter_stats=ari_stats,
        dedup_v2_stats=st2,
        extract_v2_stats={k: v for k, v in ext_res.items() if k != "combined_df"},
        combined_v2_df=ext_res["combined_df"],
        v1_df=v1_df,
        reports_dir=reports_dir,
    )
    sp_res = build_v2_evaluation_splits(
        ext_res["combined_df"],
        processed_dir=processed_dir,
        reports_dir=reports_dir,
    )
    comb_sp = sp_res["stats"]["combined_domain_grouped"]["splits"]
    print(
        f"      Combined Grouped Splits -> Train={comb_sp['train']['rows']:,} | "
        f"Val={comb_sp['validation']['rows']:,} | Test={comb_sp['test']['rows']:,} | "
        f"Disjoint={sp_res['stats']['combined_domain_grouped']['domain_disjoint_verified']}",
        flush=True,
    )
    print(f"      Quality Report -> {q_res['json_path']}", flush=True)
    print(f"      Split Stats    -> {sp_res['stats_path']}", flush=True)
    print("=" * 68, flush=True)


if __name__ == "__main__":
    main()
