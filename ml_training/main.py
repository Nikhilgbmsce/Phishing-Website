"""
main.py -- End-to-end pipeline orchestrator for Phishing Website Detection.

Run:  python main.py
"""

import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

import time

print("""
+============================================================+
|   Lightweight ML -- Phishing Website Detection             |
|   Models: Naive Bayes | LR | Decision Tree | RF | MLP     |
+============================================================+
""")

from data_loader import load_data, inspect
from preprocess  import preprocess
from train       import train_all
from evaluate    import evaluate

start = time.time()

# Step 1
print(">> STEP 1 -- Load Data")
df = load_data()
inspect(df)

# Step 2
print(">> STEP 2 -- Preprocess")
data = preprocess(df)

# Step 3
print(">> STEP 3 -- Train Models")
results_dict = train_all(
    data["X_train"], data["y_train"],
    data["X_test"],  data["y_test"],
)

# Step 4
print(">> STEP 4 -- Evaluate & Plot")
evaluate(results_dict["all"], data["y_test"], data["feature_names"])

elapsed = time.time() - start
best    = results_dict["best"]

print("+============================================================+")
print(f"  [DONE] Pipeline complete in {elapsed:.1f}s")
print(f"  Best model  : {best['name']}  ({best['weight']})")
print(f"  Test Acc    : {best['test_acc']*100:.2f}%")
print(f"  Test AUC    : {best['test_auc']:.4f}")
print(f"  Train time  : {best['train_time']:.2f}s")
print(f"  Plots       : ./plots/")
print(f"  Saved model : ./artifacts/best_model.pkl")
print("+============================================================+")
