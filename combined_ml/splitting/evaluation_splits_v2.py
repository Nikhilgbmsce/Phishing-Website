"""evaluation_splits_v2.py -- Domain-grouped, within-source, cross-source, and timestamp audit splits."""

from __future__ import annotations

import json
import os
from typing import Any

import pandas as pd

from combined_ml.adapters.compphish_adapter import save_table
from combined_ml.splitting.domain_splitter import split_by_registrable_domain


def _summary(df: pd.DataFrame) -> dict[str, Any]:
    n = int(len(df))
    p0 = int((df["label"] == 0).sum()) if n else 0
    p1 = int((df["label"] == 1).sum()) if n else 0
    ha = int((df["html_available"] == 1).sum()) if n else 0
    return {
        "rows": n,
        "unique_domains": int(df["registrable_domain"].nunique()) if n else 0,
        "phishing_0": p0,
        "legitimate_1": p1,
        "phishing_pct": round(p0 / max(1, n) * 100.0, 2),
        "html_available_pct": round(ha / max(1, n) * 100.0, 2),
    }


def _assert_disjoint(a: pd.DataFrame, b: pd.DataFrame, name_a: str, name_b: str) -> None:
    da = set(a["registrable_domain"].astype(str))
    db = set(b["registrable_domain"].astype(str))
    assert da.isdisjoint(db), f"Domain overlap detected between {name_a} and {name_b}: {len(da & db)} domains"


def build_v2_evaluation_splits(
    combined_df: pd.DataFrame,
    processed_dir: str,
    reports_dir: str,
    *,
    random_state: int = 42,
) -> dict[str, Any]:
    """
    Build reproducible domain-grouped, within-source, cross-source (domain-disjoint),
    and Ariyadasa within-source chronological validation splits.
    """
    v2_splits_dir = os.path.join(processed_dir, "v2_splits")
    os.makedirs(v2_splits_dir, exist_ok=True)
    os.makedirs(reports_dir, exist_ok=True)

    # 1. Combined domain-grouped stratified split (Train / Val / Test across both datasets)
    comb_res = split_by_registrable_domain(
        combined_df,
        processed_dir=os.path.join(v2_splits_dir, "combined_grouped"),
        reports_dir=os.path.join(v2_splits_dir, "combined_grouped"),
        random_state=random_state,
    )

    # 2. Within-source domain-grouped splits
    within_stats: dict[str, Any] = {}
    for src in sorted(combined_df["source_dataset"].unique()):
        sub = combined_df.loc[combined_df["source_dataset"] == src].copy().reset_index(drop=True)
        if sub["registrable_domain"].nunique() >= 3 and sub["label"].nunique() == 2:
            sub_dir = os.path.join(v2_splits_dir, f"within_{src}")
            res = split_by_registrable_domain(
                sub,
                processed_dir=sub_dir,
                reports_dir=sub_dir,
                random_state=random_state,
            )
            within_stats[str(src)] = res["stats"]

    # 3. Cross-source domain-disjoint evaluation (drop overlapping domains from test side)
    cross_stats: dict[str, Any] = {}
    sources = sorted(combined_df["source_dataset"].unique())
    if len(sources) >= 2 and "ariyadasa_2021" in sources and "compphish_v4" in sources:
        ari = combined_df.loc[combined_df["source_dataset"] == "ariyadasa_2021"].copy()
        cmp = combined_df.loc[combined_df["source_dataset"] == "compphish_v4"].copy()

        ari_doms = set(ari["registrable_domain"].astype(str))
        cmp_doms = set(cmp["registrable_domain"].astype(str))
        overlap_doms = ari_doms & cmp_doms

        # Train Ariyadasa -> Test CompPhish (excluding shared domains)
        cmp_disjoint = cmp.loc[~cmp["registrable_domain"].isin(overlap_doms)].copy().reset_index(drop=True)
        _assert_disjoint(ari, cmp_disjoint, "ariyadasa_train", "compphish_test")
        cs1_dir = os.path.join(v2_splits_dir, "cross_ariyadasa_to_compphish")
        save_table(ari, os.path.join(cs1_dir, "train.parquet"), os.path.join(cs1_dir, "train.csv"))
        save_table(cmp_disjoint, os.path.join(cs1_dir, "test.parquet"), os.path.join(cs1_dir, "test.csv"))

        # Train CompPhish -> Test Ariyadasa (excluding shared domains)
        ari_disjoint = ari.loc[~ari["registrable_domain"].isin(overlap_doms)].copy().reset_index(drop=True)
        _assert_disjoint(cmp, ari_disjoint, "compphish_train", "ariyadasa_test")
        cs2_dir = os.path.join(v2_splits_dir, "cross_compphish_to_ariyadasa")
        save_table(cmp, os.path.join(cs2_dir, "train.parquet"), os.path.join(cs2_dir, "train.csv"))
        save_table(ari_disjoint, os.path.join(cs2_dir, "test.parquet"), os.path.join(cs2_dir, "test.csv"))

        cross_stats = {
            "shared_domains_between_sources": len(overlap_doms),
            "ariyadasa_to_compphish": {
                "train_ariyadasa": _summary(ari),
                "test_compphish_disjoint": _summary(cmp_disjoint),
                "domain_disjoint_verified": True,
                "caveat": "Confounded by cross-source legitimate collection shift (Google/Ebbu2017 vs DataForSEO Top-1000 homepages).",
            },
            "compphish_to_ariyadasa": {
                "train_compphish": _summary(cmp),
                "test_ariyadasa_disjoint": _summary(ari_disjoint),
                "domain_disjoint_verified": True,
                "caveat": "Confounded by cross-source collection shift.",
            },
        }

    # 4. Honest Temporal Assessment & Within-Ariyadasa Chronological Split
    temporal_info: dict[str, Any] = {
        "combined_true_temporal_possible": False,
        "reason": (
            "CompPhish v4 provides only a single dataset-level collection window ('2024-09-01/2025-08-31') "
            "without per-sample crawl timestamps, and differs in legitimate URL collection methodology "
            "(DataForSEO Top-1000 homepages) vs Ariyadasa 2021 (Google keyword search + Ebbu2017). "
            "Therefore, Ariyadasa -> CompPhish is classified accurately as cross-source evaluation rather than pure temporal evaluation."
        ),
    }

    ari_sub = combined_df.loc[combined_df["source_dataset"] == "ariyadasa_2021"].copy()
    ari_ts = pd.to_datetime(ari_sub["collection_timestamp"], errors="coerce", utc=True)
    ari_valid_ts = ari_sub.loc[ari_ts.notna()].assign(_dt=ari_ts.loc[ari_ts.notna()])
    if len(ari_valid_ts) >= 50 and ari_valid_ts["label"].nunique() == 2:
        cutoff = ari_valid_ts["_dt"].quantile(0.80)
        early = ari_valid_ts.loc[ari_valid_ts["_dt"] < cutoff].drop(columns=["_dt"]).copy()
        late = ari_valid_ts.loc[ari_valid_ts["_dt"] >= cutoff].drop(columns=["_dt"]).copy()
        # Enforce strict domain disjointness: drop any late-domain also seen in early train
        early_doms = set(early["registrable_domain"].astype(str))
        late_disjoint = late.loc[~late["registrable_domain"].isin(early_doms)].copy()
        if not early.empty and not late_disjoint.empty and late_disjoint["label"].nunique() == 2:
            _assert_disjoint(early, late_disjoint, "ariyadasa_early", "ariyadasa_late")
            t_dir = os.path.join(v2_splits_dir, "within_ariyadasa_temporal")
            save_table(early, os.path.join(t_dir, "train_early.parquet"), os.path.join(t_dir, "train_early.csv"))
            save_table(late_disjoint, os.path.join(t_dir, "test_late.parquet"), os.path.join(t_dir, "test_late.csv"))
            temporal_info["within_ariyadasa_chronological"] = {
                "feasible": True,
                "cutoff_timestamp_utc": str(cutoff),
                "min_timestamp_utc": str(ari_valid_ts["_dt"].min()),
                "max_timestamp_utc": str(ari_valid_ts["_dt"].max()),
                "train_early": _summary(early),
                "test_late_disjoint": _summary(late_disjoint),
                "domain_disjoint_verified": True,
                "note": "Check class balance carefully—Ariyadasa phishing and legitimate crawls occurred in different date bursts.",
            }

    stats = {
        "combined_domain_grouped": comb_res["stats"],
        "within_source_domain_grouped": within_stats,
        "cross_source_domain_disjoint": cross_stats,
        "temporal_evaluation_audit": temporal_info,
    }
    stats_path = os.path.join(reports_dir, "v2_split_stats.json")
    with open(stats_path, "w", encoding="utf-8") as fh:
        json.dump(stats, fh, indent=2)

    return {"stats": stats, "stats_path": stats_path}
