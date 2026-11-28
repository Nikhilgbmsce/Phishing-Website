"""
data_loader.py -- Loads the UCI Phishing Websites dataset.

Dataset: UCI Phishing Websites (11,055 samples, 30 features + 1 label)
Source: https://archive.ics.uci.edu/ml/datasets/phishing+websites

Features are pre-encoded as: -1 (phishing), 0 (suspicious), 1 (legitimate)
Label: -1 = Phishing, 1 = Legitimate  (we remap to 0/1)

If the dataset is not found, a realistic synthetic version is generated.
"""

import os
import numpy as np
import pandas as pd

# Resolve dataset folder relative to this file (ml_training/ -> ../dataset/)
_HERE     = os.path.dirname(os.path.abspath(__file__))
DATA_DIR  = os.path.join(_HERE, '..', 'dataset')
DATA_PATH = os.path.join(DATA_DIR, 'phishing.csv')

# All 30 UCI feature names
FEATURE_NAMES = [
    "having_IP_Address", "URL_Length", "Shortining_Service",
    "having_At_Symbol", "double_slash_redirecting", "Prefix_Suffix",
    "having_Sub_Domain", "SSLfinal_State", "Domain_registeration_length",
    "Favicon", "port", "HTTPS_token", "Request_URL", "URL_of_Anchor",
    "Links_in_tags", "SFH", "Submitting_to_email", "Abnormal_URL",
    "Redirect", "on_mouseover", "RightClick", "popUpWidnow", "Iframe",
    "age_of_domain", "DNSRecord", "web_traffic", "Page_Rank",
    "Google_Index", "Links_pointing_to_page", "Statistical_report",
]


def generate_sample_data(n_samples: int = 11055, seed: int = 42) -> pd.DataFrame:
    """
    Generate synthetic phishing dataset that mirrors UCI distributions.
    Each feature is one of: -1 (phishing indicator), 0 (suspicious), 1 (legitimate)
    """
    rng = np.random.default_rng(seed)

    # Base probabilities for each feature per class
    # Phishing sites tend to have -1 on most features
    phishing_probs = {
        "having_IP_Address"            : [-1, 0.85,  0, 0.05,  1, 0.10],
        "URL_Length"                   : [-1, 0.55,  0, 0.20,  1, 0.25],
        "Shortining_Service"           : [-1, 0.70,  0, 0.05,  1, 0.25],
        "having_At_Symbol"             : [-1, 0.60,  0, 0.05,  1, 0.35],
        "double_slash_redirecting"     : [-1, 0.65,  0, 0.05,  1, 0.30],
        "Prefix_Suffix"                : [-1, 0.75,  0, 0.05,  1, 0.20],
        "having_Sub_Domain"            : [-1, 0.55,  0, 0.25,  1, 0.20],
        "SSLfinal_State"               : [-1, 0.60,  0, 0.15,  1, 0.25],
        "Domain_registeration_length"  : [-1, 0.65,  0, 0.05,  1, 0.30],
        "Favicon"                      : [-1, 0.30,  0, 0.05,  1, 0.65],
        "port"                         : [-1, 0.40,  0, 0.05,  1, 0.55],
        "HTTPS_token"                  : [-1, 0.70,  0, 0.05,  1, 0.25],
        "Request_URL"                  : [-1, 0.55,  0, 0.15,  1, 0.30],
        "URL_of_Anchor"                : [-1, 0.50,  0, 0.25,  1, 0.25],
        "Links_in_tags"                : [-1, 0.45,  0, 0.20,  1, 0.35],
        "SFH"                          : [-1, 0.60,  0, 0.10,  1, 0.30],
        "Submitting_to_email"          : [-1, 0.65,  0, 0.05,  1, 0.30],
        "Abnormal_URL"                 : [-1, 0.70,  0, 0.05,  1, 0.25],
        "Redirect"                     : [-1, 0.25,  0, 0.10,  1, 0.65],
        "on_mouseover"                 : [-1, 0.40,  0, 0.05,  1, 0.55],
        "RightClick"                   : [-1, 0.35,  0, 0.05,  1, 0.60],
        "popUpWidnow"                  : [-1, 0.45,  0, 0.05,  1, 0.50],
        "Iframe"                       : [-1, 0.50,  0, 0.05,  1, 0.45],
        "age_of_domain"                : [-1, 0.60,  0, 0.05,  1, 0.35],
        "DNSRecord"                    : [-1, 0.65,  0, 0.05,  1, 0.30],
        "web_traffic"                  : [-1, 0.55,  0, 0.20,  1, 0.25],
        "Page_Rank"                    : [-1, 0.60,  0, 0.10,  1, 0.30],
        "Google_Index"                 : [-1, 0.40,  0, 0.05,  1, 0.55],
        "Links_pointing_to_page"       : [-1, 0.45,  0, 0.20,  1, 0.35],
        "Statistical_report"           : [-1, 0.65,  0, 0.05,  1, 0.30],
    }
    legit_probs = {
        "having_IP_Address"            : [-1, 0.05,  0, 0.05,  1, 0.90],
        "URL_Length"                   : [-1, 0.10,  0, 0.15,  1, 0.75],
        "Shortining_Service"           : [-1, 0.10,  0, 0.05,  1, 0.85],
        "having_At_Symbol"             : [-1, 0.05,  0, 0.05,  1, 0.90],
        "double_slash_redirecting"     : [-1, 0.10,  0, 0.05,  1, 0.85],
        "Prefix_Suffix"                : [-1, 0.10,  0, 0.05,  1, 0.85],
        "having_Sub_Domain"            : [-1, 0.10,  0, 0.20,  1, 0.70],
        "SSLfinal_State"               : [-1, 0.10,  0, 0.10,  1, 0.80],
        "Domain_registeration_length"  : [-1, 0.15,  0, 0.05,  1, 0.80],
        "Favicon"                      : [-1, 0.05,  0, 0.05,  1, 0.90],
        "port"                         : [-1, 0.10,  0, 0.05,  1, 0.85],
        "HTTPS_token"                  : [-1, 0.10,  0, 0.05,  1, 0.85],
        "Request_URL"                  : [-1, 0.10,  0, 0.10,  1, 0.80],
        "URL_of_Anchor"                : [-1, 0.10,  0, 0.20,  1, 0.70],
        "Links_in_tags"                : [-1, 0.10,  0, 0.15,  1, 0.75],
        "SFH"                          : [-1, 0.10,  0, 0.05,  1, 0.85],
        "Submitting_to_email"          : [-1, 0.05,  0, 0.05,  1, 0.90],
        "Abnormal_URL"                 : [-1, 0.05,  0, 0.05,  1, 0.90],
        "Redirect"                     : [-1, 0.05,  0, 0.05,  1, 0.90],
        "on_mouseover"                 : [-1, 0.05,  0, 0.05,  1, 0.90],
        "RightClick"                   : [-1, 0.05,  0, 0.05,  1, 0.90],
        "popUpWidnow"                  : [-1, 0.05,  0, 0.05,  1, 0.90],
        "Iframe"                       : [-1, 0.10,  0, 0.05,  1, 0.85],
        "age_of_domain"                : [-1, 0.10,  0, 0.05,  1, 0.85],
        "DNSRecord"                    : [-1, 0.10,  0, 0.05,  1, 0.85],
        "web_traffic"                  : [-1, 0.10,  0, 0.10,  1, 0.80],
        "Page_Rank"                    : [-1, 0.10,  0, 0.05,  1, 0.85],
        "Google_Index"                 : [-1, 0.05,  0, 0.05,  1, 0.90],
        "Links_pointing_to_page"       : [-1, 0.10,  0, 0.15,  1, 0.75],
        "Statistical_report"           : [-1, 0.10,  0, 0.05,  1, 0.85],
    }

    n_phish = int(n_samples * 0.444)   # ~44.4% phishing (UCI ratio)
    n_legit = n_samples - n_phish

    rows = []
    for label, n, probs_map in [(-1, n_phish, phishing_probs), (1, n_legit, legit_probs)]:
        data = {}
        for feat in FEATURE_NAMES:
            p = probs_map[feat]
            vals  = [p[0], p[2], p[4]]
            probs = [p[1], p[3], p[5]]
            data[feat] = rng.choice(vals, size=n, p=probs)
        data["Result"] = np.full(n, label)
        rows.append(pd.DataFrame(data))

    df = pd.concat(rows, ignore_index=True)
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)
    return df


def _validate_dataset(df: pd.DataFrame, filepath: str) -> pd.DataFrame:
    """Validate dataset schema, feature values (-1/0/1), and labels (-1/1)."""
    if df.empty:
        raise ValueError(f"Dataset '{filepath}' is empty.")

    # Handle UCI format where columns might be unnamed
    if "Result" not in df.columns and len(df.columns) == 31:
        df.columns = FEATURE_NAMES + ["Result"]

    expected_cols = FEATURE_NAMES + ["Result"]
    missing = [c for c in expected_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset '{filepath}' is missing required columns: {missing}")

    df = df[expected_cols].copy()

    bad_labels = set(df["Result"].dropna().unique()) - {-1, 1}
    if bad_labels:
        raise ValueError(f"Dataset '{filepath}' has invalid Result labels {bad_labels}; expected {{-1, 1}}.")

    for feat in FEATURE_NAMES:
        bad_vals = set(df[feat].dropna().unique()) - {-1, 0, 1}
        if bad_vals:
            raise ValueError(f"Feature '{feat}' in '{filepath}' has invalid values {bad_vals}; expected {{-1, 0, 1}}.")

    return df


def load_real_data(filepath: str = DATA_PATH) -> pd.DataFrame:
    """
    Load and validate the actual UCI Phishing Websites CSV dataset.
    Raises an error if missing or if it matches the synthetic generator.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"Actual UCI dataset not found at '{filepath}'.\n"
            "Normal training requires the real UCI Phishing Websites dataset (11,055 samples, 30 features).\n"
            "Place 'phishing.csv' in 'dataset/' or pass --synthetic explicitly for testing only."
        )

    df = pd.read_csv(filepath)
    df = _validate_dataset(df, filepath)

    if df.equals(generate_sample_data()):
        raise ValueError(
            f"'{filepath}' contains the auto-generated synthetic dataset, not the real UCI dataset. "
            "Replace it with the real UCI Phishing Websites CSV or run with --synthetic for testing only."
        )

    print(f"[INFO] Loaded real UCI dataset '{filepath}' -- {df.shape[0]} rows, {df.shape[1]} cols.")
    return df


def load_data(filepath: str = DATA_PATH, allow_synthetic: bool = False) -> pd.DataFrame:
    """
    Load the phishing dataset.
    By default, loads only the actual UCI dataset and never silently falls back to synthetic data.
    """
    if allow_synthetic:
        print("[WARN] Synthetic testing mode explicitly enabled (--synthetic).")
        print("[WARN] Results from synthetic data MUST NOT be reported as real experimental performance.")
        return generate_sample_data()

    return load_real_data(filepath)


def inspect(df: pd.DataFrame) -> None:
    print("\n" + "=" * 60)
    print("DATASET OVERVIEW")
    print("=" * 60)
    print(f"  Shape   : {df.shape}")
    label_map = {-1: "Phishing", 1: "Legitimate"}
    vc = df["Result"].value_counts()
    print(f"  Labels  :")
    for k, v in vc.items():
        print(f"    {label_map.get(k, k):<12} : {v:>5}  ({v/len(df)*100:.1f}%)")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    df = load_data()
    inspect(df)
    print(df.head())
