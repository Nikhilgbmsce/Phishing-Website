"""
preprocess.py -- Preprocessing pipeline for phishing detection.

UCI dataset features are already encoded as -1/0/1, so preprocessing is minimal:
  1. Remap label: -1 -> 0 (phishing=0), 1 -> 1 (legitimate=1)
  2. Verify no missing values
  3. Stratified train/test split (80/20)
  4. Return feature matrix and labels
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from data_loader import FEATURE_NAMES


def preprocess(df: pd.DataFrame,
               test_size: float = 0.20,
               random_state: int = 42) -> dict:
    """
    Preprocess the phishing dataset.

    Args:
        df:           Raw DataFrame from data_loader.
        test_size:    Validation fraction.
        random_state: Reproducibility seed.

    Returns:
        dict with X_train, X_test, y_train, y_test, feature_names
    """
    print("\n" + "=" * 60)
    print("PREPROCESSING")
    print("=" * 60)

    df = df.copy()

    # Remap label: -1 (phishing) -> 0,  1 (legit) -> 1
    df["Result"] = df["Result"].map({-1: 0, 1: 1})
    print(f"  [LABEL]  Remapped: -1->0 (Phishing), 1->1 (Legitimate)")

    # Ensure features are numeric
    X = df[FEATURE_NAMES].astype(float)
    y = df["Result"].astype(int)

    # Check for NaNs
    nan_count = X.isnull().sum().sum()
    if nan_count > 0:
        X = X.fillna(0)
        print(f"  [WARN]   Filled {nan_count} NaN values with 0")
    else:
        print(f"  [CHECK]  No missing values found")

    print(f"  [SHAPE]  Features: {X.shape[1]}, Samples: {X.shape[0]}")
    print(f"  [DIST]   Phishing={int((y==0).sum())}, Legitimate={int((y==1).sum())}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    print(f"  [SPLIT]  Train={len(X_train)}, Test={len(X_test)} (stratified)")
    print("=" * 60 + "\n")

    return {
        "X_train"      : X_train.values,
        "X_test"       : X_test.values,
        "y_train"      : y_train.values,
        "y_test"       : y_test.values,
        "feature_names": FEATURE_NAMES,
        "X_train_df"   : X_train,
        "X_test_df"    : X_test,
    }


if __name__ == "__main__":
    from data_loader import load_data
    df = load_data()
    data = preprocess(df)
    print("X_train:", data["X_train"].shape)
    print("X_test :", data["X_test"].shape)
