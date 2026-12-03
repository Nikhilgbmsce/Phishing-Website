"""baseline_preprocess.py -- Leakage-free feature groups, domain verification & sklearn pipelines."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from combined_ml.extraction.offline_extractor import (
    COMBINED_CORE_FEATURES,
    CONTENT_FEATURE_NAMES,
    HTML_FEATURE_NAMES,
    METADATA_COLUMNS,
)
from combined_ml.preprocessing.url_utils import URL_DOMAIN_FEATURE_NAMES

URL_ONLY_FEATURES: list[str] = URL_DOMAIN_FEATURE_NAMES[:20]
DOMAIN_LEXICAL_FEATURES: list[str] = URL_DOMAIN_FEATURE_NAMES[20:]

FEATURE_GROUPS: dict[str, list[str]] = {
    "A_url_only": list(URL_ONLY_FEATURES),
    "B_url_plus_html": list(URL_ONLY_FEATURES + HTML_FEATURE_NAMES),
    "C_url_html_domain": list(URL_ONLY_FEATURES + HTML_FEATURE_NAMES + DOMAIN_LEXICAL_FEATURES),
    "D_all_55": list(COMBINED_CORE_FEATURES),
}

FORBIDDEN_METADATA_COLUMNS: set[str] = set(METADATA_COLUMNS) | {"raw_url", "source_serial", "source_website_filename"}


def verify_domain_disjoint_splits(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame | None,
    test_df: pd.DataFrame | None,
) -> dict[str, int]:
    """Assert strictly zero registrable_domain overlap between train, val, and test DataFrames."""
    tr_dom = set(train_df["registrable_domain"].astype(str))
    counts = {"train_domains": len(tr_dom)}

    if val_df is not None:
        va_dom = set(val_df["registrable_domain"].astype(str))
        overlap_tv = tr_dom & va_dom
        if overlap_tv:
            raise AssertionError(f"Domain leakage between train and val: {len(overlap_tv)} shared domains")
        counts["val_domains"] = len(va_dom)

    if test_df is not None:
        te_dom = set(test_df["registrable_domain"].astype(str))
        overlap_tt = tr_dom & te_dom
        if overlap_tt:
            raise AssertionError(f"Domain leakage between train and test: {len(overlap_tt)} shared domains")
        counts["test_domains"] = len(te_dom)
        if val_df is not None:
            va_dom = set(val_df["registrable_domain"].astype(str))
            overlap_vt = va_dom & te_dom
            if overlap_vt:
                raise AssertionError(f"Domain leakage between val and test: {len(overlap_vt)} shared domains")

    return counts


def prepare_feature_matrix(
    df: pd.DataFrame,
    feature_names: list[str] | None = None,
) -> tuple[pd.DataFrame, np.ndarray]:
    """
    Extract strictly the ordered numeric schema features (never metadata/source_dataset)
    and binary targets y (0 = Phishing, 1 = Legitimate).
    """
    cols = list(feature_names) if feature_names is not None else list(COMBINED_CORE_FEATURES)
    forbidden_overlap = set(cols) & FORBIDDEN_METADATA_COLUMNS
    if forbidden_overlap:
        raise ValueError(f"Metadata columns cannot enter X: {sorted(forbidden_overlap)}")

    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset missing required feature columns: {missing}")

    y = df["label"].astype(int).values
    bad_y = set(np.unique(y)) - {0, 1}
    if bad_y:
        raise ValueError(f"Unexpected target labels {bad_y}; expected {{0, 1}}.")

    X_df = df[cols].astype(float).copy()
    return X_df, y


def build_preprocessing_pipeline(estimator: Any, *, scale: bool = False) -> Pipeline:
    """
    Build a leakage-free sklearn Pipeline:
    - SimpleImputer(strategy='median') fitted ONLY on training split X_train.
    - Optional StandardScaler() fitted ONLY on training split (used for LogisticRegression).
    """
    steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale:
        steps.append(("scaler", StandardScaler()))
    steps.append(("clf", estimator))
    return Pipeline(steps)
