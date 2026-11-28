"""
evaluate.py -- Comprehensive evaluation and visualization.

Generates in plots/:
  1. model_comparison.png    -- Accuracy + AUC bar chart for all models
  2. confusion_matrix.png    -- Heatmap for best model
  3. roc_curves.png          -- ROC curves for all models
  4. feature_importance.png  -- Feature importance (Decision Tree / Random Forest)
  5. lightweight_radar.png   -- Accuracy vs Speed radar/bubble chart
"""

import os
_HERE     = os.path.dirname(os.path.abspath(__file__))
import matplotlib
matplotlib.use('Agg')
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix, roc_curve, auc,
    classification_report, ConfusionMatrixDisplay
)
from sklearn.tree     import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost          import XGBClassifier
from lightgbm         import LGBMClassifier

PLOTS_DIR = os.path.join(_HERE, 'plots')

# Color palette
COLORS = {
    "Naive Bayes"           : "#06B6D4",  # cyan
    "Logistic Regression"   : "#3B82F6",  # blue
    "Decision Tree"         : "#10B981",  # green
    "Random Forest"         : "#8B5CF6",  # purple
    "XGBoost"               : "#EC4899",  # pink
    "LightGBM"              : "#F97316",  # orange
    "Neural Net (MLP)"      : "#F59E0B",  # amber
    "Neural Network (MLP)"  : "#F59E0B",  # amber
    "Stacking Ensemble"     : "#00D4AA",  # teal
}
WEIGHT_COLORS = {
    "Very Light": "#10B981",
    "Light"     : "#3B82F6",
    "Moderate"  : "#8B5CF6",
    "Heavy"     : "#EF4444",
}


def _save(fig, name):
    os.makedirs(PLOTS_DIR, exist_ok=True)
    path = os.path.join(PLOTS_DIR, name)
    fig.savefig(path, bbox_inches="tight", dpi=150, facecolor=fig.get_facecolor())
    print(f"  [PLOT] Saved -> '{path}'")
    plt.close(fig)


def _dark_style():
    plt.rcParams.update({
        "figure.facecolor" : "#0f1729",
        "axes.facecolor"   : "#1a2540",
        "axes.edgecolor"   : "#2d3f6b",
        "axes.labelcolor"  : "#e2e8f0",
        "xtick.color"      : "#94a3b8",
        "ytick.color"      : "#94a3b8",
        "text.color"       : "#e2e8f0",
        "grid.color"       : "#2d3f6b",
        "grid.linestyle"   : "--",
        "grid.alpha"       : 0.5,
        "font.family"      : "sans-serif",
    })


# ------------------------------------------------------------------
# 1. Model Comparison
# ------------------------------------------------------------------
def plot_model_comparison(results: list) -> None:
    _dark_style()
    names    = [r["name"] for r in results]
    accs     = [r["test_acc"] * 100 for r in results]
    aucs     = [r["test_auc"] * 100 for r in results]
    colors   = [COLORS.get(n, "#64748b") for n in names]

    x     = np.arange(len(names))
    width = 0.35

    fig, ax = plt.subplots(figsize=(11, 5), facecolor="#0f1729")
    ax.set_facecolor("#1a2540")

    bars1 = ax.bar(x - width/2, accs, width, label="Test Accuracy (%)",
                   color=colors, alpha=0.9, edgecolor="white", linewidth=0.4)
    bars2 = ax.bar(x + width/2, aucs, width, label="Test AUC (%)",
                   color=colors, alpha=0.55, edgecolor="white", linewidth=0.4,
                   hatch="//")

    ax.bar_label(bars1, fmt="%.1f%%", padding=4, fontsize=9, color="#e2e8f0")
    ax.bar_label(bars2, fmt="%.1f%%", padding=4, fontsize=9, color="#94a3b8")

    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=9, rotation=10)
    ax.set_ylabel("Score (%)", fontsize=11)
    ax.set_ylim(50, 105)
    ax.set_title("Model Comparison -- Test Accuracy & AUC", fontsize=14,
                 fontweight="bold", color="#00d4aa", pad=14)
    ax.legend(fontsize=9, framealpha=0.2)
    ax.grid(axis="y", alpha=0.4)
    ax.set_axisbelow(True)

    # Weight labels below bars
    for i, r in enumerate(results):
        wc = WEIGHT_COLORS.get(r["weight"], "#64748b")
        ax.text(x[i], 51, r["weight"], ha="center", va="bottom",
                fontsize=7.5, color=wc, style="italic")

    fig.tight_layout()
    _save(fig, "model_comparison.png")


# ------------------------------------------------------------------
# 2. Confusion Matrix
# ------------------------------------------------------------------
def plot_confusion_matrix(results: list, y_test: np.ndarray) -> None:
    _dark_style()
    best  = results[0]
    y_pred = best["y_pred"]
    cm    = confusion_matrix(y_test, y_pred)

    fig, ax = plt.subplots(figsize=(5, 4), facecolor="#0f1729")
    ax.set_facecolor("#1a2540")

    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Phishing", "Legitimate"],
                yticklabels=["Phishing", "Legitimate"],
                ax=ax, linewidths=0.5, linecolor="#0f1729",
                cbar=False, annot_kws={"size": 14, "weight": "bold"})

    ax.set_title(f"Confusion Matrix -- {best['name']}", fontsize=12,
                 fontweight="bold", color="#00d4aa", pad=12)
    ax.set_ylabel("Actual", fontsize=11)
    ax.set_xlabel("Predicted", fontsize=11)
    ax.tick_params(colors="#e2e8f0")
    fig.tight_layout()
    _save(fig, "confusion_matrix.png")

    # Print classification report
    print(f"\n  CLASSIFICATION REPORT -- {best['name']}")
    print("  " + "-" * 50)
    print(classification_report(y_test, y_pred,
                                 target_names=["Phishing", "Legitimate"],
                                 digits=4))


# ------------------------------------------------------------------
# 3. ROC Curves
# ------------------------------------------------------------------
def plot_roc_curves(results: list, y_test: np.ndarray) -> None:
    _dark_style()
    fig, ax = plt.subplots(figsize=(7, 5), facecolor="#0f1729")
    ax.set_facecolor("#1a2540")

    for r in results:
        fpr, tpr, _ = roc_curve(y_test, r["y_prob"])
        roc_auc = auc(fpr, tpr)
        color   = COLORS.get(r["name"], "#64748b")
        ax.plot(fpr, tpr, color=color, lw=2.0,
                label=f"{r['name']} (AUC={roc_auc:.3f})")

    ax.plot([0,1],[0,1], "w--", lw=1, alpha=0.4, label="Random")
    ax.fill_between([0,1],[0,1], alpha=0.04, color="white")
    ax.set_xlim([-0.01, 1.01])
    ax.set_ylim([-0.01, 1.05])
    ax.set_xlabel("False Positive Rate", fontsize=11)
    ax.set_ylabel("True Positive Rate", fontsize=11)
    ax.set_title("ROC Curves -- All Models", fontsize=14,
                 fontweight="bold", color="#00d4aa", pad=12)
    ax.legend(loc="lower right", fontsize=8.5, framealpha=0.15)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    _save(fig, "roc_curves.png")


# ------------------------------------------------------------------
# 4. Feature Importance
# ------------------------------------------------------------------
def plot_feature_importance(results: list, feature_names: list) -> None:
    _dark_style()
    # Pick the highest-ranked tree-based model in results
    tree_model = None
    tree_name  = ""
    for r in results:
        if isinstance(r["model"], (XGBClassifier, LGBMClassifier, RandomForestClassifier, DecisionTreeClassifier)):
            tree_model = r["model"]
            tree_name  = r["name"]
            break
    if tree_model is None:
        print("  [SKIP] No tree-based model for feature importance.")
        return

    importances = tree_model.feature_importances_
    top_k = min(15, len(feature_names))
    idx  = np.argsort(importances)[-top_k:]
    feats = np.array(feature_names)[idx]
    imps  = importances[idx]

    cmap   = plt.get_cmap("cool", len(feats))
    colors = [cmap(i) for i in range(len(feats))]

    fig, ax = plt.subplots(figsize=(8, 6), facecolor="#0f1729")
    ax.set_facecolor("#1a2540")
    bars = ax.barh(feats, imps, color=colors, edgecolor="#0f1729", height=0.7)
    ax.bar_label(bars, fmt="%.4f", padding=4, fontsize=8.5, color="#e2e8f0")
    ax.set_xlabel("Feature Importance", fontsize=11)
    ax.set_title(f"Top {top_k} Features -- {tree_name}", fontsize=13,
                 fontweight="bold", color="#00d4aa", pad=12)
    ax.set_xlim(0, imps.max() * 1.2)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    _save(fig, "feature_importance.png")


# ------------------------------------------------------------------
# 5. Lightweight Bubble Chart (Accuracy vs Speed)
# ------------------------------------------------------------------
def plot_lightweight_chart(results: list) -> None:
    _dark_style()
    fig, ax = plt.subplots(figsize=(8, 5), facecolor="#0f1729")
    ax.set_facecolor("#1a2540")

    for r in results:
        color  = COLORS.get(r["name"], "#64748b")
        size   = 400 / (r["train_time"] + 0.1)  # bigger = faster
        size   = max(80, min(size, 800))
        ax.scatter(r["train_time"], r["test_acc"] * 100,
                   s=size, color=color, alpha=0.85,
                   edgecolors="white", linewidths=0.8, zorder=5)
        ax.annotate(r["short"],
                    (r["train_time"], r["test_acc"] * 100),
                    textcoords="offset points", xytext=(8, 4),
                    fontsize=9, color=color, fontweight="bold")
        ax.annotate(r["name"],
                    (r["train_time"], r["test_acc"] * 100),
                    textcoords="offset points", xytext=(8, -10),
                    fontsize=7.5, color="#94a3b8")

    ax.set_xlabel("Training Time (seconds)  [lower = faster]", fontsize=11)
    ax.set_ylabel("Test Accuracy (%)", fontsize=11)
    ax.set_title("Lightweight Analysis: Accuracy vs Training Speed\n"
                 "(bigger bubble = faster model)", fontsize=12,
                 fontweight="bold", color="#00d4aa", pad=12)
    ax.grid(alpha=0.3)

    # Legend for weight
    patches = [mpatches.Patch(color=c, label=w)
               for w, c in WEIGHT_COLORS.items()]
    ax.legend(handles=patches, title="Model Weight",
              fontsize=8, title_fontsize=9, framealpha=0.2,
              loc="lower right")
    fig.tight_layout()
    _save(fig, "lightweight_chart.png")


# ------------------------------------------------------------------
# Master evaluate
# ------------------------------------------------------------------
def evaluate(results: list, y_test: np.ndarray, feature_names: list) -> None:
    print("\n" + "=" * 60)
    print("EVALUATION")
    print("=" * 60)
    plot_model_comparison(results)
    plot_confusion_matrix(results, y_test)
    plot_roc_curves(results, y_test)
    plot_feature_importance(results, feature_names)
    plot_lightweight_chart(results)
    print(f"\n  [DONE] All plots saved to '{PLOTS_DIR}/'")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    from data_loader import load_data
    from preprocess  import preprocess
    from train       import train_all
    import joblib
    df   = load_data()
    data = preprocess(df)
    res  = train_all(data["X_train"], data["y_train"],
                     data["X_test"],  data["y_test"])
    evaluate(res["all"], data["y_test"], data["feature_names"])
