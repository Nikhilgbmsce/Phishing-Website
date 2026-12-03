"""domain_splitter.py -- Reproducible domain-grouped train/val/test splitting.

Groups strictly by `registrable_domain` (eTLD+1) using StratifiedGroupKFold so pages
from the same domain NEVER appear across different splits.
"""

from __future__ import annotations

import json
import os
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from combined_ml.adapters.compphish_adapter import save_table


def split_by_registrable_domain(
    df: pd.DataFrame,
    processed_dir: str,
    reports_dir: str,
    *,
    n_folds: int = 20,
    val_folds: int = 3,
    test_folds: int = 3,
    random_state: int = 42,
) -> dict[str, Any]:
    """
    Create reproducible domain-grouped train (~70%), validation (~15%), and test (~15%) splits.
    Falls back cleanly if total unique domains < n_folds (e.g., on small test fixtures).
    """
    if df.empty:
        raise ValueError("Cannot split an empty dataset.")

    groups = df["registrable_domain"].astype(str).values
    y = df["label"].astype(int).values
    unique_groups = np.unique(groups)
    if len(unique_groups) < 3:
        raise ValueError(f"Need at least 3 distinct registrable domains to form train/val/test splits (got {len(unique_groups)}).")

    min_class_count = min(int((y == cls_val).sum()) for cls_val in np.unique(y))
    effective_folds = min(n_folds, len(unique_groups), max(3, min_class_count))
    if effective_folds < n_folds:
        # Scale val and test fold counts proportionally for small test datasets
        val_f = max(1, round(effective_folds * 0.15))
        test_f = max(1, round(effective_folds * 0.15))
        if val_f + test_f >= effective_folds:
            val_f, test_f = 1, 1
    else:
        val_f = val_folds
        test_f = test_folds

    sgkf = StratifiedGroupKFold(n_splits=effective_folds, shuffle=True, random_state=random_state)
    fold_ids = np.empty(len(df), dtype=int)
    for fold_idx, (_, val_idx) in enumerate(sgkf.split(np.zeros(len(df)), y, groups)):
        fold_ids[val_idx] = fold_idx

    test_fold_set = set(range(test_f))
    val_fold_set = set(range(test_f, test_f + val_f))

    is_test = np.array([fid in test_fold_set for fid in fold_ids])
    is_val = np.array([fid in val_fold_set for fid in fold_ids])
    is_train = ~(is_test | is_val)

    train_df = df.loc[is_train].copy().reset_index(drop=True)
    val_df = df.loc[is_val].copy().reset_index(drop=True)
    test_df = df.loc[is_test].copy().reset_index(drop=True)

    train_domains = set(train_df["registrable_domain"].astype(str))
    val_domains = set(val_df["registrable_domain"].astype(str))
    test_domains = set(test_df["registrable_domain"].astype(str))

    # Hard anti-leakage verification
    assert train_domains.isdisjoint(val_domains), "Domain leakage detected between train and validation!"
    assert train_domains.isdisjoint(test_domains), "Domain leakage detected between train and test!"
    assert val_domains.isdisjoint(test_domains), "Domain leakage detected between validation and test!"
    assert len(train_df) + len(val_df) + len(test_df) == len(df), "Split row counts do not sum to total!"

    train_paths = save_table(
        train_df,
        os.path.join(processed_dir, "train_split.parquet"),
        os.path.join(processed_dir, "train_split.csv"),
    )
    val_paths = save_table(
        val_df,
        os.path.join(processed_dir, "val_split.parquet"),
        os.path.join(processed_dir, "val_split.csv"),
    )
    test_paths = save_table(
        test_df,
        os.path.join(processed_dir, "test_split.parquet"),
        os.path.join(processed_dir, "test_split.csv"),
    )

    def _split_summary(sub: pd.DataFrame, doms: set[str]) -> dict[str, Any]:
        n = int(len(sub))
        p0 = int((sub["label"] == 0).sum()) if n else 0
        p1 = int((sub["label"] == 1).sum()) if n else 0
        ha = int((sub["html_available"] == 1).sum()) if n else 0
        return {
            "rows": n,
            "fraction_pct": round(n / len(df) * 100.0, 2),
            "unique_domains": len(doms),
            "phishing_0": p0,
            "legitimate_1": p1,
            "phishing_pct": round(p0 / n * 100.0, 2) if n else 0.0,
            "html_available": ha,
            "html_available_pct": round(ha / n * 100.0, 2) if n else 0.0,
        }

    stats = {
        "grouping_key": "registrable_domain",
        "splitter": f"StratifiedGroupKFold(n_splits={effective_folds}, random_state={random_state})",
        "domain_disjoint_verified": True,
        "total_rows": int(len(df)),
        "total_unique_domains": len(unique_groups),
        "splits": {
            "train": _split_summary(train_df, train_domains),
            "validation": _split_summary(val_df, val_domains),
            "test": _split_summary(test_df, test_domains),
        },
        "saved_paths": {
            "train": train_paths,
            "validation": val_paths,
            "test": test_paths,
        },
    }

    os.makedirs(reports_dir, exist_ok=True)
    stats_path = os.path.join(reports_dir, "split_stats.json")
    with open(stats_path, "w", encoding="utf-8") as fh:
        json.dump(stats, fh, indent=2)

    return {
        "train_df": train_df,
        "val_df": val_df,
        "test_df": test_df,
        "stats": stats,
        "stats_path": stats_path,
    }
