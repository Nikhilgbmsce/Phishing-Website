"""Flask API for PhishGuard AI phishing detection (Phase 4 Combined + Fallback Router & Legacy Rollback).

Endpoints:
- GET /                 : serves the existing HTML UI (frontend/prototype.html)
- GET /health           : JSON health & router readiness status (zero internal paths exposed)
- GET /models           : production Phase 3B/3D models + preserved Phase 1 legacy 8-model benchmarks
- POST /predict         : SSRF-safe HTML+URL combined inference (55f) with URL-only fallback (23f),
                          incomplete DOM protection, SHAP explanations, and legacy 11-feature mode
- POST /analyze-website : SSRF-safe webpage fetch + HTML phishing indicator extraction
"""

import json
import logging
import os
import sys

# Project root (backend/ -> ../)
_HERE = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(_HERE)

# Add backend, project root, and ml_training to path so modules resolve cleanly from any CWD
for _p in (_HERE, ROOT_DIR, os.path.join(ROOT_DIR, "ml_training")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS
import joblib
import numpy as np
import shap

from combined_ml.preprocessing.url_utils import URL_DOMAIN_FEATURE_NAMES, normalize_canonical_url
from combined_router import ProductionInferenceRouter
from feature_extractor import (
    URL_FEATURE_NAMES,
    build_feature_matrix,
    extract_features_from_url,
)
from website_scanner import scan_and_extract_website

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("phishguard.api")

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 1 * 1024 * 1024  # 1 MB JSON request payload guard

_DEFAULT_CORS_ORIGINS = [
    "http://localhost:3000",
    "http://127.0.0.1:3000",
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:5000",
    "http://127.0.0.1:5000",
]
_env_cors = [o.strip() for o in os.getenv("CORS_ORIGINS", "").split(",") if o.strip()]
_cors_origins = _env_cors if _env_cors else _DEFAULT_CORS_ORIGINS

# Enable CORS for React development servers (Vite :5173, CRA :3000) or configured origins
CORS(
    app,
    resources={
        r"/*": {
            "origins": _cors_origins,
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


# ── Lazy SHAP TreeExplainer for legacy url11 (avoids unused ~20s startup when router active) ──
explainer = None
SHAP_READY = False
shap_model_name = best_model_name
_legacy_shap_attempted = False


def _ensure_legacy_shap_loaded() -> bool:
    """Build SHAP TreeExplainer for preserved url11 primary_model lazily once when needed."""
    global explainer, SHAP_READY, shap_model_name, _legacy_shap_attempted
    if _legacy_shap_attempted:
        return SHAP_READY
    _legacy_shap_attempted = True
    try:
        explainer = shap.TreeExplainer(primary_model)
        SHAP_READY = True
        return True
    except Exception:
        for entry in loaded_models:
            if entry["is_stack"]:
                continue
            try:
                explainer = shap.TreeExplainer(entry["model"])
                shap_model_name = entry["name"]
                SHAP_READY = True
                return True
            except Exception:
                continue
    return False


if os.getenv("PHISHGUARD_PIPELINE_MODE", "").strip().lower() == "url11":
    _ensure_legacy_shap_loaded()


def _compute_shap(X: np.ndarray, ordered_vals: list[float]) -> tuple[list[dict] | None, float | None]:
    """Compute sorted SHAP feature attributions where positive values push toward Phishing (class 0)."""
    _ensure_legacy_shap_loaded()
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


# ── Load Phase 4 Production Inference Router ONCE at startup ──────────────────
inference_router = ProductionInferenceRouter(root_dir=ROOT_DIR)
_URL_DOMAIN_FEATURE_SET = set(URL_DOMAIN_FEATURE_NAMES)


def _get_active_pipeline_mode() -> str:
    """Resolve runtime routing mode, supporting explicit 'url11' rollback override."""
    override = os.getenv("PHISHGUARD_PIPELINE_MODE", "").strip().lower()
    if override == "url11":
        return "url11"
    if inference_router.router_ready:
        return "combined_router"
    return "url11"


def _categorize_routed_feature(feature: str) -> str:
    if feature in _URL_DOMAIN_FEATURE_SET:
        return "url_domain"
    if feature in {
        "has_page_title",
        "title_length",
        "domain_token_in_title",
        "suspicious_keywords_title",
        "suspicious_keywords_body",
        "has_meta_description",
        "visible_text_length",
        "button_count",
        "image_count",
    }:
        return "content"
    return "html_structure"


def _build_routed_feature_details(features: list[str], feature_values: dict) -> list[dict]:
    details = []
    for feat in features:
        cat = _categorize_routed_feature(feat)
        val = feature_values.get(feat)
        details.append(
            {
                "feature": feat,
                "value": val,
                "category": cat,
                "source": "url_lexical" if cat == "url_domain" else ("webpage_content" if cat == "content" else "webpage_html"),
                "note": "Extracted live" if val is not None else "Imputed during inference",
            }
        )
    return details


@app.route("/", methods=["GET"])
def index():
    """Serve the existing HTML UI."""
    return send_from_directory(FRONTEND_DIR, "prototype.html")


@app.route("/health", methods=["GET"])
def health_check():
    mode = _get_active_pipeline_mode()
    if mode == "combined_router":
        feat_count = len(inference_router.combined_features)
        feat_names = inference_router.combined_features
        active_best = inference_router.combined_model_name
        active_shap_ready = inference_router.combined_shap_ready
        active_shap_model = inference_router.combined_model_name if active_shap_ready else None
    else:
        _ensure_legacy_shap_loaded()
        feat_count = len(ACTIVE_FEATURES)
        feat_names = ACTIVE_FEATURES
        active_best = best_model_name
        active_shap_ready = SHAP_READY
        active_shap_model = shap_model_name if SHAP_READY else None

    return jsonify({
        "status": "ok",
        "message": "Phishing detection API is running.",
        "pipeline_mode": mode,
        "model_version": inference_router.model_version,
        "feature_count": feat_count,
        "feature_names": feat_names,
        "best_model": active_best,
        "shap_ready": active_shap_ready,
        "shap_model": active_shap_model,
        "models_loaded": len(loaded_models),
        "html_inspection_ready": True,
        "router_ready": inference_router.router_ready,
        "combined_model_ready": inference_router.combined_ready,
        "fallback_model_ready": inference_router.fallback_ready,
        "combined_shap_ready": inference_router.combined_shap_ready,
        "fallback_shap_ready": inference_router.fallback_shap_ready,
        "combined_feature_count": len(inference_router.combined_features),
        "fallback_feature_count": len(inference_router.fallback_features),
    }), 200


@app.route("/models", methods=["GET"])
def list_models():
    """Return active Phase 4 production models plus strictly separated legacy UCI benchmarks."""
    mode = _get_active_pipeline_mode()
    production_models = [
        {
            "role": "primary_combined",
            "name": inference_router.combined_model_name,
            "model_version": inference_router.model_version,
            "feature_set": inference_router.combined_feature_set,
            "feature_count": len(inference_router.combined_features),
            "threshold": inference_router.combined_threshold,
            "ready": inference_router.combined_ready,
            "shap_ready": inference_router.combined_shap_ready,
            "split_name": "Held-out domain-disjoint test split (n = 9,445)",
            "accuracy": 0.9546,
            "accuracy_pct": 95.46,
            "roc_auc": 0.9866,
            "pr_auc": 0.9656,
            "precision": 0.8836,
            "recall": 0.9246,
            "recall_pct": 92.46,
            "precision_pct": 88.36,
            "f1_score": 0.9037,
            "fpr": 0.0365,
        },
        {
            "role": "url_only_fallback",
            "name": inference_router.fallback_model_name,
            "model_version": inference_router.model_version,
            "feature_set": inference_router.fallback_feature_set,
            "feature_count": len(inference_router.fallback_features),
            "threshold": inference_router.fallback_threshold,
            "ready": inference_router.fallback_ready,
            "shap_ready": inference_router.fallback_shap_ready,
            "split_name": "Held-out domain-disjoint test split (n = 9,445)",
            "accuracy": 0.8831,
            "accuracy_pct": 88.31,
            "roc_auc": 0.9309,
            "pr_auc": 0.8341,
            "precision": 0.7509,
            "recall": 0.7371,
            "recall_pct": 73.71,
            "precision_pct": 75.09,
            "f1_score": 0.7440,
            "fpr": 0.0732,
        },
    ]

    combined_dataset = {
        "name": "Combined CompPhish + Ariyadasa Clean Dataset",
        "total_samples": 62976,
        "train_samples": 44076,
        "val_samples": 9455,
        "test_samples": 9445,
        "phishing_samples": 14517,
        "legitimate_samples": 48459,
        "unique_domains": 40641,
    }
    legacy_uci = {
        "name": "UCI Phishing Websites Dataset (url11)",
        "pipeline_mode": PIPELINE_MODE,
        "best_model": best_model_name,
        "selection_criterion": model_metadata.get("selection_criterion", "cv_acc"),
        "dataset_samples": DATASET_SAMPLES,
        "train_samples": TRAIN_SAMPLES,
        "test_samples": TEST_SAMPLES,
        "feature_count": len(ACTIVE_FEATURES),
    }

    return jsonify({
        "pipeline_mode": mode,
        "model_version": inference_router.model_version,
        "best_model": inference_router.combined_model_name if mode == "combined_router" else best_model_name,
        "selection_criterion": "pr_auc_and_heldout_f1" if mode == "combined_router" else model_metadata.get("selection_criterion", "cv_acc"),
        "dataset_samples": 62976 if mode == "combined_router" else DATASET_SAMPLES,
        "train_samples": 44076 if mode == "combined_router" else TRAIN_SAMPLES,
        "val_samples": 9455 if mode == "combined_router" else 0,
        "test_samples": 9445 if mode == "combined_router" else TEST_SAMPLES,
        "phishing_samples": 14517 if mode == "combined_router" else None,
        "legitimate_samples": 48459 if mode == "combined_router" else None,
        "feature_count": len(inference_router.combined_features) if mode == "combined_router" else len(ACTIVE_FEATURES),
        "feature_names": inference_router.combined_features if mode == "combined_router" else ACTIVE_FEATURES,
        "fallback_feature_count": len(inference_router.fallback_features),
        "combined_dataset": combined_dataset,
        "legacy_uci": legacy_uci,
        "production_models": production_models,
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
      - {"url": "https://..."} (with optional include_html: bool, default True in Phase 4 router mode)
        -> Validates URL, runs SSRF-safe webpage scan when enabled, routes Case A/B/C through
           ProductionInferenceRouter (or preserved url11 pipeline if PHISHGUARD_PIPELINE_MODE='url11').
      - JSON mapping of all 11 legacy UCI active feature names -> valid UCI integers (legacy compatibility).
    Returns canonical JSON with percentage probabilities summing to 100%.
    """
    data = request.get_json(silent=True)
    if not isinstance(data, dict) or not data:
        return jsonify({"error": "Request body must be a non-empty JSON object."}), 400

    active_mode = _get_active_pipeline_mode()

    if "url" in data and active_mode == "combined_router":
        raw_url = data.get("url")
        try:
            norm = normalize_canonical_url(raw_url)
        except ValueError as exc:
            logger.warning("Rejected invalid URL submission on /predict: %s", exc)
            return jsonify({"error": str(exc)}), 400

        should_scan_html = data.get("include_html", True) is not False
        website_report: dict | None = None
        if should_scan_html:
            try:
                website_report = scan_and_extract_website(norm["normalized_url"])
                logger.info(
                    "HTML scan finished: status=%s accessible=%s html_extracted=%s",
                    website_report.get("inspection_status"),
                    website_report.get("website_accessible"),
                    website_report.get("html_extracted"),
                )
            except Exception as exc:
                logger.warning("HTML scanner raised exception; falling back to URL-only model: %s", exc)
                website_report = {
                    "submitted_url": str(raw_url),
                    "website_accessible": False,
                    "html_extracted": False,
                    "inspection_status": "extraction_failed",
                    "status_message": "HTML inspection failed; routed to URL-only fallback model.",
                    "scan_error": "HTML inspection failed unexpectedly.",
                    "scan_errors": ["HTML inspection failed unexpectedly."],
                }
        else:
            logger.info("HTML scan skipped (include_html=false); using URL-only fallback model.")

        routed = inference_router.predict(norm["normalized_url"], website_report)
        routed["submitted_url"] = str(raw_url).strip()

        active_vote = {
            "name": routed["model_name"],
            "short": "LGBM",
            "weight": f"{routed['feature_count']}f ({routed['feature_set']})",
            "phishing_probability": routed["phishing_probability"],
            "legitimate_probability": routed["legitimate_probability"],
            "label": routed["predicted_class"],
            "prediction": routed["prediction"],
            "is_best": True,
            "is_stack": False,
        }

        routed["pipeline_mode"] = active_mode
        routed["best_model"] = routed["model_name"]
        routed["model_votes"] = [active_vote]
        routed["feature_details"] = _build_routed_feature_details(
            routed["features"],
            routed["feature_values"],
        )
        routed["extraction_summary"] = {
            "mode": routed["analysis_mode"],
            "pipeline_mode": active_mode,
            "url": norm["normalized_url"],
            "extracted_count": routed["feature_count"],
            "unavailable_count": 0,
            "note": (
                f"Routed via {routed['analysis_mode']} using {routed['model_name']} "
                f"({routed['feature_count']} features, threshold {routed['threshold']:.2f})."
            ),
        }
        if website_report is not None:
            routed["website_analysis"] = website_report
            routed["html_inspection_evidence"] = website_report

        return jsonify(routed), 200

    # ── Legacy / Rollback 11-Feature Path (url11 or direct 11-feature JSON vector) ──
    try:
        if "url" in data:
            extracted = extract_features_from_url(data["url"])
            X = extracted["feature_vector"]
            ordered_vals = [float(extracted["features"][f]) for f in ACTIVE_FEATURES]
            feature_values = extracted["features"]
            feature_details = extracted["feature_details"]
            submitted_val = str(data["url"]).strip()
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
            submitted_val = None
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
    phish_pct = round(phishing_prob * 100.0, 2)
    legit_pct = round(100.0 - phish_pct, 2)

    model_votes = []
    for entry in loaded_models:
        m_phish, _, m_label = _predict_class_probs(entry["model"], X)
        m_phish_pct = round(m_phish * 100.0, 2)
        m_legit_pct = round(100.0 - m_phish_pct, 2)
        model_votes.append({
            "name": entry["name"],
            "short": entry["short"],
            "weight": entry["weight"],
            "phishing_probability": m_phish_pct,
            "legitimate_probability": m_legit_pct,
            "label": m_label,
            "prediction": "phishing" if m_label == 0 else "legitimate",
            "is_best": entry["is_best"],
            "is_stack": entry["is_stack"],
        })

    shap_values, base_value = _compute_shap(X, ordered_vals)
    shap_status = "success" if shap_values is not None else "failed"

    response_payload = {
        "submitted_url": submitted_val,
        "pipeline_mode": PIPELINE_MODE,
        "best_model": best_model_name,
        "model_name": best_model_name,
        "model_version": "legacy-url11",
        "feature_set": "uci_url_11",
        "threshold": 0.5,
        "analysis_mode": "legacy_url11",
        "html_available": False,
        "uncertain_incomplete_dom": False,
        "uncertainty_status": "legacy_url11",
        "uncertainty_reason": "Running in preserved 11-feature UCI URL legacy/rollback mode.",
        "predicted_class": int(label),
        "predicted_label": "Phishing" if label == 0 else "Legitimate",
        "phishing_probability": phish_pct,
        "legitimate_probability": legit_pct,
        "label": label,
        "prediction": "phishing" if label == 0 else "legitimate",
        "model_votes": model_votes,
        "top_contributing_features": shap_values or [],
        "shap_values": shap_values or [],
        "base_value": round(float(base_value) * 100.0, 2) if base_value is not None else None,
        "shap_model": shap_model_name if SHAP_READY else None,
        "shap_explanation_status": shap_status,
        "feature_count": len(ACTIVE_FEATURES),
        "features": ACTIVE_FEATURES,
        "feature_values": feature_values,
        "feature_details": feature_details,
        "extraction_summary": extraction_summary,
    }

    if "url" in data and bool(data.get("include_html")):
        try:
            report = scan_and_extract_website(data["url"])
            response_payload["website_analysis"] = report
            response_payload["html_inspection_evidence"] = report
        except Exception as exc:
            logger.warning("HTML scanner raised exception in url11 mode: %s", exc)
            err_report = {
                "submitted_url": str(data["url"]),
                "website_accessible": False,
                "html_extracted": False,
                "inspection_status": "extraction_failed",
                "status_message": "HTML inspection failed unexpectedly.",
                "scan_error": "HTML inspection failed unexpectedly.",
                "scan_errors": ["HTML inspection failed unexpectedly."],
            }
            response_payload["website_analysis"] = err_report
            response_payload["html_inspection_evidence"] = err_report

    return jsonify(response_payload), 200


@app.route("/analyze-website", methods=["POST"])
def analyze_website():
    """
    Safely visit an HTTP/HTTPS URL with SSRF & redirect protection, parse its HTML
    (never executing JavaScript), and return structured webpage phishing indicators
    and per-feature explanations.
    """
    data = request.get_json(silent=True)
    if not isinstance(data, dict) or "url" not in data:
        return jsonify({"error": "Request body must be a JSON object containing a 'url' field."}), 400

    report = scan_and_extract_website(data.get("url"))
    return jsonify(report), 200


if __name__ == "__main__":
    port = int(os.getenv("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
