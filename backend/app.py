"""Flask API for PhishGuard AI phishing detection (React-ready JSON API + legacy HTML UI).

Loads Option B URL-only trained models (11 genuinely extractable URL features) from `ml_model/`:
- GET /          : serves the existing HTML UI (frontend/prototype.html)
- GET /health    : JSON health & configuration check
- GET /models    : genuine CV + held-out test metrics and calibration summary for all 8 models
- POST /predict  : validates URL or 11-feature vector, runs all 8 models + SHAP explanation
"""

import json
import os
import sys

# Project root (backend/ -> ../)
_HERE = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(_HERE)

# Add ml_training to path so we share feature_extractor & schemas
sys.path.insert(0, os.path.join(ROOT_DIR, "ml_training"))

from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS
import joblib
import numpy as np
import shap

from feature_extractor import (
    URL_FEATURE_NAMES,
    build_feature_matrix,
    extract_features_from_url,
)

app = Flask(__name__)
# Enable CORS for React development servers (Vite :5173, CRA :3000) and API consumers
CORS(
    app,
    resources={
        r"/*": {
            "origins": [
                "http://localhost:3000",
                "http://127.0.0.1:3000",
                "http://localhost:5173",
                "http://127.0.0.1:5173",
                "http://localhost:5000",
                "http://127.0.0.1:5000",
            ],
            "methods": ["GET", "POST", "OPTIONS"],
            "allow_headers": ["Content-Type", "Authorization"],
        }
    },
)

MODEL_DIR = os.path.join(ROOT_DIR, "ml_model")
BEST_MODEL_PATH = os.path.join(MODEL_DIR, "best_model.pkl")
ALL_RESULTS_PATH = os.path.join(MODEL_DIR, "all_results.pkl")
STACK_MODEL_PATH = os.path.join(MODEL_DIR, "best_stack.pkl")
METADATA_PATH = os.path.join(MODEL_DIR, "model_metadata.json")
FRONTEND_DIR = os.path.join(ROOT_DIR, "frontend")

# ── Load model metadata & trained models at startup ──────────────────────────
model_metadata: dict = {}
if os.path.exists(METADATA_PATH):
    with open(METADATA_PATH, "r", encoding="utf-8") as fh:
        model_metadata = json.load(fh)

ACTIVE_FEATURES: list[str] = model_metadata.get("feature_names") or list(URL_FEATURE_NAMES)
PIPELINE_MODE: str = model_metadata.get("pipeline_mode", "url11")
DATASET_SAMPLES: int = int(model_metadata.get("total_samples", 11055))
TRAIN_SAMPLES: int = int(model_metadata.get("train_samples", 8844))
TEST_SAMPLES: int = int(model_metadata.get("test_samples", 2211))

primary_model = joblib.load(BEST_MODEL_PATH)
loaded_models: list[dict] = []
best_model_name = model_metadata.get("best_model") or type(primary_model).__name__

if os.path.exists(ALL_RESULTS_PATH):
    all_results = joblib.load(ALL_RESULTS_PATH)
    for idx, entry in enumerate(all_results):
        if "model" not in entry:
            continue
        is_stack = entry.get("short") == "STACK" or "Stacking" in entry.get("name", "")
        is_best = (entry["name"] == best_model_name) if model_metadata else (idx == 0 and not is_stack)
        loaded_models.append({
            "name": entry["name"],
            "short": entry.get("short", entry["name"]),
            "weight": entry.get("weight", "Unknown"),
            "model": entry["model"],
            "cv_acc": float(entry.get("cv_acc", 0.0)),
            "cv_auc": float(entry.get("cv_auc", 0.0)),
            "test_acc": float(entry.get("test_acc", 0.0)),
            "test_auc": float(entry.get("test_auc", 0.0)),
            "brier_score": float(entry.get("brier_score", 0.0)),
            "precision": float(entry.get("precision", 0.0)),
            "recall": float(entry.get("recall", 0.0)),
            "f1_score": float(entry.get("f1_score", 0.0)),
            "train_time": float(entry.get("train_time", 0.0)),
            "is_best": is_best,
            "is_stack": is_stack,
        })

if not loaded_models:
    loaded_models.append({
        "name": best_model_name,
        "short": best_model_name,
        "weight": "Unknown",
        "model": primary_model,
        "cv_acc": 0.0,
        "cv_auc": 0.0,
        "test_acc": 0.0,
        "test_auc": 0.0,
        "brier_score": 0.0,
        "precision": 0.0,
        "recall": 0.0,
        "f1_score": 0.0,
        "train_time": 0.0,
        "is_best": True,
        "is_stack": False,
    })
elif os.path.exists(STACK_MODEL_PATH) and not any(m["is_stack"] for m in loaded_models):
    stack_clf = joblib.load(STACK_MODEL_PATH)
    loaded_models.append({
        "name": "Stacking Ensemble",
        "short": "STACK",
        "weight": "Heavy",
        "model": stack_clf,
        "cv_acc": 0.0,
        "cv_auc": 0.0,
        "test_acc": 0.0,
        "test_auc": 0.0,
        "brier_score": 0.0,
        "precision": 0.0,
        "recall": 0.0,
        "f1_score": 0.0,
        "train_time": 0.0,
        "is_best": False,
        "is_stack": True,
    })


def _predict_class_probs(estimator, X: np.ndarray) -> tuple[float, float, int]:
    """Return (phishing_prob, legitimate_prob, label) using estimator.classes_ safely."""
    proba = estimator.predict_proba(X)[0]
    classes = list(getattr(estimator, "classes_", [0, 1]))
    phish_idx = classes.index(0) if 0 in classes else 0
    legit_idx = classes.index(1) if 1 in classes else 1

    phishing_prob = float(np.clip(proba[phish_idx], 0.0, 1.0))
    if len(proba) == 2 and phish_idx != legit_idx:
        legit_prob = float(1.0 - phishing_prob)
    else:
        legit_prob = float(np.clip(proba[legit_idx], 0.0, 1.0))
    label = 0 if phishing_prob >= 0.5 else 1
    return phishing_prob, legit_prob, label


# ── Build SHAP TreeExplainer once at startup ─────────────────────────────────
explainer = None
SHAP_READY = False
shap_model_name = best_model_name

try:
    explainer = shap.TreeExplainer(primary_model)
    SHAP_READY = True
except Exception:
    for entry in loaded_models:
        if entry["is_stack"]:
            continue
        try:
            explainer = shap.TreeExplainer(entry["model"])
            shap_model_name = entry["name"]
            SHAP_READY = True
            break
        except Exception:
            continue


def _compute_shap(X: np.ndarray, ordered_vals: list[float]) -> tuple[list[dict] | None, float | None]:
    """Compute sorted SHAP feature attributions where positive values push toward Phishing (class 0)."""
    if not SHAP_READY or explainer is None:
        return None, None
    try:
        sv = explainer(X)
        if hasattr(sv, "values"):
            vals = sv.values[0]
            if vals.ndim == 2:
                vals = vals[:, 0]
                bv = float(sv.base_values[0][0])
            else:
                vals = -vals
                bv = -float(sv.base_values[0])
        else:
            raw = explainer.shap_values(X)
            if isinstance(raw, list):
                vals = raw[0][0]
                bv = float(explainer.expected_value[0])
            else:
                vals = -raw[0]
                bv = -float(explainer.expected_value)

        shap_list = [
            {
                "feature": ACTIVE_FEATURES[i],
                "value": ordered_vals[i],
                "shap": float(vals[i]),
            }
            for i in range(len(ACTIVE_FEATURES))
        ]
        shap_list.sort(key=lambda item: abs(item["shap"]), reverse=True)
        return shap_list, float(bv)
    except Exception:
        return None, None


@app.route("/", methods=["GET"])
def index():
    """Serve the existing HTML UI."""
    return send_from_directory(FRONTEND_DIR, "prototype.html")


@app.route("/health", methods=["GET"])
def health_check():
    return jsonify({
        "status": "ok",
        "message": "Phishing detection API is running.",
        "pipeline_mode": PIPELINE_MODE,
        "feature_count": len(ACTIVE_FEATURES),
        "feature_names": ACTIVE_FEATURES,
        "best_model": best_model_name,
        "shap_ready": SHAP_READY,
        "shap_model": shap_model_name if SHAP_READY else None,
        "models_loaded": len(loaded_models),
    }), 200


@app.route("/models", methods=["GET"])
def list_models():
    """Return genuine CV and held-out test metrics for all trained models."""
    return jsonify({
        "pipeline_mode": PIPELINE_MODE,
        "best_model": best_model_name,
        "selection_criterion": model_metadata.get("selection_criterion", "cv_acc"),
        "dataset_samples": DATASET_SAMPLES,
        "train_samples": TRAIN_SAMPLES,
        "test_samples": TEST_SAMPLES,
        "feature_count": len(ACTIVE_FEATURES),
        "feature_names": ACTIVE_FEATURES,
        "models": [
            {
                "name": m["name"],
                "short": m["short"],
                "weight": m["weight"],
                "cv_acc": round(m["cv_acc"], 4),
                "cv_auc": round(m["cv_auc"], 4),
                "test_acc": round(m["test_acc"], 4),
                "test_auc": round(m["test_auc"], 4),
                "brier_score": round(m["brier_score"], 4),
                "precision": round(m["precision"], 4),
                "recall": round(m["recall"], 4),
                "f1_score": round(m["f1_score"], 4),
                "train_time": round(m["train_time"], 3),
                "is_best": m["is_best"],
                "is_stack": m["is_stack"],
            }
            for m in loaded_models
        ],
    }), 200


@app.route("/predict", methods=["POST"])
def predict():
    """
    Accepts either:
      - {"url": "https://..."} for backend 11-feature URL extraction + inference, or
      - JSON mapping of all 11 active feature names -> valid UCI integers.
    Returns canonical JSON for React or legacy HTML consumers.
    """
    data = request.get_json(silent=True)
    if not isinstance(data, dict) or not data:
        return jsonify({"error": "Request body must be a non-empty JSON object."}), 400

    try:
        if "url" in data:
            extracted = extract_features_from_url(data["url"])
            X = extracted["feature_vector"]
            ordered_vals = [float(extracted["features"][f]) for f in ACTIVE_FEATURES]
            feature_values = extracted["features"]
            feature_details = extracted["feature_details"]
            extraction_summary = {
                "mode": "url",
                "pipeline_mode": PIPELINE_MODE,
                "url": extracted["url"],
                "extracted_count": len(ACTIVE_FEATURES),
                "unavailable_count": 0,
                "note": (
                    f"Extracted all {len(ACTIVE_FEATURES)} URL-only features used by the "
                    f"{PIPELINE_MODE} model pipeline (zero placeholder values)."
                ),
            }
        else:
            X = build_feature_matrix(data, feature_names=ACTIVE_FEATURES)
            ordered_vals = [float(X[0, i]) for i in range(len(ACTIVE_FEATURES))]
            feature_values = {f: int(ordered_vals[i]) for i, f in enumerate(ACTIVE_FEATURES)}
            feature_details = [
                {
                    "feature": f,
                    "value": int(ordered_vals[i]),
                    "source": "payload",
                    "note": "Provided directly in JSON feature vector",
                }
                for i, f in enumerate(ACTIVE_FEATURES)
            ]
            extraction_summary = {
                "mode": "feature_vector",
                "pipeline_mode": PIPELINE_MODE,
                "url": None,
                "extracted_count": len(ACTIVE_FEATURES),
                "unavailable_count": 0,
                "note": f"All {len(ACTIVE_FEATURES)} features supplied directly and validated.",
            }
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    if X.shape != (1, len(ACTIVE_FEATURES)):
        return jsonify({"error": f"Unexpected feature vector shape {list(X.shape)}."}), 500

    phishing_prob, legit_prob, label = _predict_class_probs(primary_model, X)

    model_votes = []
    for entry in loaded_models:
        m_phish, m_legit, m_label = _predict_class_probs(entry["model"], X)
        model_votes.append({
            "name": entry["name"],
            "short": entry["short"],
            "weight": entry["weight"],
            "phishing_probability": m_phish,
            "legitimate_probability": m_legit,
            "label": m_label,
            "prediction": "phishing" if m_label == 0 else "legitimate",
            "is_best": entry["is_best"],
            "is_stack": entry["is_stack"],
        })

    shap_values, base_value = _compute_shap(X, ordered_vals)

    return jsonify({
        "pipeline_mode": PIPELINE_MODE,
        "best_model": best_model_name,
        "phishing_probability": phishing_prob,
        "legitimate_probability": legit_prob,
        "label": label,
        "prediction": "phishing" if label == 0 else "legitimate",
        "model_votes": model_votes,
        "shap_values": shap_values,
        "base_value": base_value,
        "shap_model": shap_model_name if SHAP_READY else None,
        "feature_count": len(ACTIVE_FEATURES),
        "features": ACTIVE_FEATURES,
        "feature_values": feature_values,
        "feature_details": feature_details,
        "extraction_summary": extraction_summary,
    }), 200


if __name__ == "__main__":
    port = int(os.getenv("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
