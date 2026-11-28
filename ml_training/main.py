"""
main.py -- End-to-end pipeline orchestrator for Phishing Website Detection.

Default mode (`url11`, Option B) trains exclusively on the 11 URL-extractable
UCI features to eliminate training/inference feature mismatch.
Use `--mode full30` to run the full 30-feature UCI benchmark into `ml_model/full30/`.
"""

import argparse
import io
import os
import sys
import time

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

parser = argparse.ArgumentParser(description="PhishGuard AI ML training pipeline")
parser.add_argument(
    "--mode",
    choices=["url11", "full30"],
    default="url11",
    help="url11 = Option B 11 URL-extractable features (default); full30 = 30-feature benchmark.",
)
parser.add_argument(
    "--synthetic",
    action="store_true",
    help="Use synthetic dataset for testing only (never use for real evaluation).",
)
args = parser.parse_args()

from data_loader import FEATURE_NAMES, inspect, load_data
from evaluate import evaluate
from feature_extractor import URL_FEATURE_NAMES
from preprocess import preprocess
from train import ARTIFACTS_DIR, train_all

selected_features = URL_FEATURE_NAMES if args.mode == "url11" else FEATURE_NAMES
target_artifacts = ARTIFACTS_DIR if args.mode == "url11" else os.path.join(ARTIFACTS_DIR, "full30")

print(f"""
+============================================================+
|   PhishGuard AI -- Phishing Website Detection              |
|   Mode: {args.mode:<8} ({len(selected_features)} features)                            |
|   Models: NB | LR | DT | RF | XGBoost | LightGBM | MLP     |
+============================================================+
""")

start = time.time()

print(">> STEP 1 -- Load Data")
df = load_data(allow_synthetic=args.synthetic)
inspect(df)

print(">> STEP 2 -- Preprocess (Stratified Split First, Zero Leakage)")
data = preprocess(df, feature_names=selected_features)

print(">> STEP 3 -- Train & CV-Select Models")
results_dict = train_all(
    data["X_train"],
    data["y_train"],
    data["X_test"],
    data["y_test"],
    feature_names=data["feature_names"],
    artifacts_dir=target_artifacts,
    pipeline_mode=args.mode,
)

print(">> STEP 4 -- Evaluate & Plot")
evaluate(results_dict["all"], data["y_test"], data["feature_names"])

elapsed = time.time() - start
best = results_dict["best"]

print("+============================================================+")
print(f"  [DONE] Pipeline complete in {elapsed:.1f}s")
print(f"  Mode        : {args.mode} ({len(selected_features)} features)")
print(f"  Best model  : {best['name']} ({best['weight']}) [selected by CV]")
print(f"  CV Acc      : {best['cv_acc']*100:.2f}%  |  CV AUC : {best['cv_auc']:.4f}")
print(f"  Test Acc    : {best['test_acc']*100:.2f}%  |  Test AUC: {best['test_auc']:.4f}")
print(f"  Brier Score : {best['brier_score']:.4f}  |  F1     : {best['f1_score']:.4f}")
print(f"  Saved model : {os.path.join(target_artifacts, 'best_model.pkl')}")
print("+============================================================+")
