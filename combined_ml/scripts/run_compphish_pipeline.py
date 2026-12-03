"""run_compphish_pipeline.py -- End-to-end Phase 2B CompPhish collection & offline extraction orchestrator."""

from __future__ import annotations

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(_HERE))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from combined_ml.adapters.compphish_adapter import build_compphish_manifest  # noqa: E402
from combined_ml.extraction.offline_extractor import run_offline_feature_extraction  # noqa: E402
from combined_ml.splitting.domain_splitter import split_by_registrable_domain  # noqa: E402
from combined_ml.validation.deduplicate import validate_and_deduplicate_manifest  # noqa: E402
from combined_ml.validation.quality_report import generate_quality_reports  # noqa: E402


def main() -> None:
    raw_dir = os.path.join(PROJECT_ROOT, "combined_data", "raw", "compphish")
    manifest_dir = os.path.join(PROJECT_ROOT, "combined_data", "manifests")
    quarantine_dir = os.path.join(PROJECT_ROOT, "combined_data", "quarantine")
    processed_dir = os.path.join(PROJECT_ROOT, "combined_data", "processed")
    reports_dir = os.path.join(PROJECT_ROOT, "combined_data", "reports")

    print("=" * 64)
    print("PhishGuard AI -- Phase 2B CompPhish Offline Dataset Pipeline")
    print("=" * 64)

    print("\n[1/5] Building CompPhish manifest & normalizing labels (0=Phish, 1=Legit)...")
    adapter_res = build_compphish_manifest(raw_dir, manifest_dir)
    print(
        f"      Discovered={adapter_res['total_discovered']:,} "
        f"(Phishing={adapter_res['phishing_count']:,}, Legit={adapter_res['legitimate_count']:,}), "
        f"Paired HTML={adapter_res['paired_html_count']:,} "
        f"(HTML files indexed={adapter_res['indexed_html_files']:,})"
    )

    print("\n[2/5] Validating URLs/HTML, quarantining conflicts, deduplicating & capping domains (max=25)...")
    dedup_res = validate_and_deduplicate_manifest(
        adapter_res["manifest_df"],
        manifest_dir=manifest_dir,
        quarantine_dir=quarantine_dir,
        max_per_domain=25,
    )
    print(
        f"      Clean={dedup_res['stats']['clean_samples']:,}, "
        f"Quarantined/Removed={dedup_res['stats']['quarantined_total']:,}, "
        f"Clean HTML Available={dedup_res['stats']['clean_html_available']:,}"
    )

    print("\n[3/5] Running offline 55-feature URL + HTML + Content extraction (Zero Network, Zero JS)...")
    ext_res = run_offline_feature_extraction(
        dedup_res["clean_df"],
        processed_dir=processed_dir,
        progress_every=2000,
    )
    print(
        f"      Extracted rows={ext_res['extracted_rows']:,} x {ext_res['feature_count']} features "
        f"(HTML ok={ext_res['parsed_html_success']:,}, parse_err={ext_res['html_parse_failures']:,})"
    )

    print("\n[4/5] Generating quality_report.json and quality_report.md...")
    q_res = generate_quality_reports(
        adapter_stats={k: v for k, v in adapter_res.items() if k != "manifest_df"},
        dedup_stats=dedup_res["stats"],
        extract_stats={k: v for k, v in ext_res.items() if k != "combined_df"},
        combined_df=ext_res["combined_df"],
        reports_dir=reports_dir,
    )
    print(f"      Saved quality reports -> {q_res['json_path']}")

    print("\n[5/5] Creating reproducible domain-grouped Train/Val/Test splits...")
    split_res = split_by_registrable_domain(
        ext_res["combined_df"],
        processed_dir=processed_dir,
        reports_dir=reports_dir,
    )
    sp = split_res["stats"]["splits"]
    print(
        f"      Train={sp['train']['rows']:,} ({sp['train']['unique_domains']} domains) | "
        f"Val={sp['validation']['rows']:,} ({sp['validation']['unique_domains']} domains) | "
        f"Test={sp['test']['rows']:,} ({sp['test']['unique_domains']} domains) | "
        f"Disjoint={split_res['stats']['domain_disjoint_verified']}"
    )
    print("=" * 64)


if __name__ == "__main__":
    main()
