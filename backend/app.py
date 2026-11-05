"""Flask API for phishing detection.
Loads the trained model from `ml_model/best_model.pkl` and exposes:
- GET /          : serves the frontend UI (frontend/prototype.html)
- GET /health    : JSON health check
- POST /predict  : returns prediction + SHAP explanation for supplied features
"""

import sys
import os

# Project root (backend/ -> ../)
_HERE    = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(_HERE)

# Add ml_training to path so we can import data_loader, preprocess etc.
sys.path.insert(0, os.path.join(ROOT_DIR, 'ml_training'))

from flask import Flask, request, jsonify, send_from_directory
import joblib
import numpy as np
import shap

app = Flask(__name__)

# ── Load model at startup ──────────────────────────────────────────
MODEL_PATH   = os.path.join(ROOT_DIR, 'ml_model', 'best_model.pkl')
model        = joblib.load(MODEL_PATH)
FRONTEND_DIR = os.path.join(ROOT_DIR, 'frontend')

# ── Build SHAP explainer once at startup ──────────────────────────
# TreeExplainer works for RandomForest, XGBoost, LightGBM
try:
    explainer = shap.TreeExplainer(model)
    SHAP_READY = True
except Exception:
    explainer  = None
    SHAP_READY = False

# ── Import feature names ───────────────────────────────────────────
from data_loader import FEATURE_NAMES


@app.route('/', methods=['GET'])
def index():
    """Serve the frontend UI."""
    return send_from_directory(FRONTEND_DIR, 'prototype.html')


@app.route('/health', methods=['GET'])
def health_check():
    return jsonify({
        "status"    : "ok",
        "message"   : "Phishing detection API is running.",
        "shap_ready": SHAP_READY
    })


@app.route('/predict', methods=['POST'])
def predict():
    """
    Accepts JSON of feature_name -> value.
    Returns prediction probability, label, and SHAP explanation.
    """
    data = request.get_json(force=True)
    if not data:
        return jsonify({"error": "No JSON payload provided."}), 400

    try:
        ordered_vals = [float(data.get(feat, 0)) for feat in FEATURE_NAMES]
        X = np.array([ordered_vals])
    except Exception as e:
        return jsonify({"error": str(e)}), 400

    # ── Prediction ─────────────────────────────────────────────────
    # model classes: 0 = Phishing, 1 = Legitimate (as remapped in preprocess)
    # predict_proba returns [prob_phishing, prob_legitimate]
    proba = model.predict_proba(X)[0]
    phishing_prob = float(proba[0])          # P(phishing)
    legit_prob    = float(proba[1])          # P(legitimate)
    # Use threshold on phishing probability: if >= 0.5 -> label 0 (phishing), else 1 (legitimate)
    label = 0 if phishing_prob >= 0.5 else 1
    # ── SHAP Explanation ───────────────────────────────────────────
    shap_values = None
    base_value  = None
    if SHAP_READY:
        try:
            sv = explainer(X)
            if hasattr(sv, 'values'):
                vals = sv.values[0]
                # If shape is (features, 2) take class-0 column (phishing)
                if vals.ndim == 2:
                    vals = vals[:, 0]
                    bv   = float(sv.base_values[0][0])
                else:
                    # single-output: negate so positive = more phishing
                    vals = -vals
                    bv   = 1.0 - float(sv.base_values[0])
            else:
                raw = explainer.shap_values(X)
                if isinstance(raw, list):
                    vals = raw[0][0]            # class 0 = phishing
                    bv   = float(explainer.expected_value[0])
                else:
                    vals = -raw[0]
                    bv   = 1.0 - float(explainer.expected_value)

            shap_list = [
                {
                    "feature": FEATURE_NAMES[i],
                    "value"  : ordered_vals[i],
                    "shap"   : float(vals[i])
                }
                for i in range(len(FEATURE_NAMES))
            ]
            shap_list.sort(key=lambda x: abs(x["shap"]), reverse=True)
            shap_values = shap_list
            base_value  = float(bv)
        except Exception as e:
            shap_values = None
            base_value  = None

    return jsonify({
        "probability": phishing_prob,
        "label"      : label,
        "shap_values": shap_values,
        "base_value" : base_value,
        "features"   : FEATURE_NAMES,
    })



if __name__ == '__main__':
    port = int(os.getenv('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=False)
