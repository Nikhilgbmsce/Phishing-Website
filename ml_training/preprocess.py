"""
preprocess.py -- Preprocessing pipeline for phishing detection.

UCI dataset features are already encoded as -1/0/1, so preprocessing performs:
  1. Remap label: -1 -> 0 (phishing=0), 1 -> 1 (legitimate=1)
  2. Stratified train/test split (80/20) BEFORE any train-only checks/imputation
  3. Verify/handle missing values strictly using training statistics (never combined data)
  4. Return ordered feature matrix and labels
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from data_loader import FEATURE_NAMES


def preprocess(df: pd.DataFrame,
               feature_names: list[str] | None = None,
               test_size: float = 0.20,
               random_state: int = 42) -> dict:
    """
    Preprocess the phishing dataset without test data leakage.

    Args:
        df:            Raw DataFrame from data_loader.
        feature_names: Ordered feature subset to select (defaults to all 30 UCI features).
        test_size:     Held-out test fraction.
        random_state:  Reproducibility seed.

    Returns:
        dict with X_train, X_test, y_train, y_test, feature_names
    """
    print("\n" + "=" * 60)
    print("PREPROCESSING")
    print("=" * 60)

    selected_features = list(feature_names) if feature_names is not None else list(FEATURE_NAMES)
    df = df.copy()

    # Remap label: -1 (phishing) -> 0,  1 (legit) -> 1
    y = df["Result"].map({-1: 0, 1: 1}).astype(int)
    print("  [LABEL]  Remapped: -1->0 (Phishing), 1->1 (Legitimate)")

    X = df[selected_features].astype(float)

    print(f"  [SHAPE]  Features: {X.shape[1]}, Samples: {X.shape[0]}")
    print(f"  [DIST]   Phishing={int((y==0).sum())}, Legitimate={int((y==1).sum())}")

    # Stratified split BEFORE any imputation/inspection of feature distributions
    X_train_df, X_test_df, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    train_nans = int(X_train_df.isnull().sum().sum())
    test_nans = int(X_test_df.isnull().sum().sum())
    if train_nans > 0 or test_nans > 0:
        # Compute fill values strictly from X_train_df (zero test leakage)
        train_medians = X_train_df.median()
        X_train_df = X_train_df.fillna(train_medians)
        X_test_df = X_test_df.fillna(train_medians)
        print(f"  [WARN]   Filled NaNs (train={train_nans}, test={test_nans}) using training medians")
    else:
        print("  [CHECK]  No missing values found in train or test splits")

    print(f"  [SPLIT]  Train={len(X_train_df)}, Test={len(X_test_df)} (stratified)")
    print("=" * 60 + "\n")

    return {
        "X_train"      : X_train_df.values,
        "X_test"       : X_test_df.values,
        "y_train"      : y_train.values,
        "y_test"       : y_test.values,
        "feature_names": selected_features,
        "X_train_df"   : X_train_df,
        "X_test_df"    : X_test_df,
    }


if __name__ == "__main__":
    from data_loader import load_data
    df = load_data()
    data = preprocess(df)
    print("X_train:", data["X_train"].shape)
    print("X_test :", data["X_test"].shape)
