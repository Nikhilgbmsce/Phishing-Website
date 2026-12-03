# PhishGuard AI — API Documentation

Base URL (local development): `http://127.0.0.1:5000`  
Maximum JSON request size: `1 MB`. Internal filesystem paths and stack traces are never exposed in responses.

---

## 1. `GET /health`
Returns service status, active routing mode, model readiness, and SHAP availability.

**Example Response (`200 OK`, `combined_router` mode)**:
```json
{
  "status": "ok",
  "message": "Phishing detection API is running.",
  "pipeline_mode": "combined_router",
  "model_version": "phase4-v1.0",
  "feature_count": 55,
  "feature_names": ["url_length", "hostname_length", "... (55 total)"],
  "best_model": "PhishGuard Combined LightGBM",
  "shap_ready": true,
  "shap_model": "PhishGuard Combined LightGBM",
  "models_loaded": 8,
  "html_inspection_ready": true,
  "router_ready": true,
  "combined_model_ready": true,
  "fallback_model_ready": true,
  "combined_shap_ready": true,
  "fallback_shap_ready": true,
  "combined_feature_count": 55,
  "fallback_feature_count": 23
}
```

---

## 2. `GET /models`
Returns strictly separated evaluation telemetry for:
- `production_models[]`: Phase 3B (`all_55`, `th=0.50`, `95.46%` test acc, `0.9656` PR-AUC) and Phase 3D (`url_domain_23`, `th=0.65`, `88.31%` test acc, `0.8341` PR-AUC) on `combined_dataset` (`62,976` total: `44,076` train / `9,455` val / `9,445` test).
- `legacy_uci` & `models[]`: Preserved 8 legacy classifiers trained on UCI `11,055` rows (`8,844` train / `2,211` random split test).

---

## 3. `POST /predict`

### 3.1 Request Modes
- **URL Inspection + Routed Inference (Default)**:
  ```json
  { "url": "https://example.com", "include_html": true }
  ```
  - `include_html` defaults to `true` in `combined_router` mode. Set `include_html: false` to skip HTML fetching and force Case B (`url_only_fallback`, 23 features).
- **Direct Legacy 11-Feature Vector (Backward Compatibility)**:
  ```json
  { "having_IP_Address": 1, "URL_Length": 1, "...": 1 }
  ```

### 3.2 Canonical Response (`200 OK`)
All class probabilities are percentages (`0.00` to `100.00`) summing to `100%` (`predicted_class`: `0 = Phishing`, `1 = Legitimate`).

```json
{
  "submitted_url": "https://example.org/workspace/docs",
  "predicted_class": 1,
  "predicted_label": "Legitimate",
  "label": 1,
  "prediction": "legitimate",
  "phishing_probability": 6.92,
  "legitimate_probability": 93.08,
  "model_name": "PhishGuard Combined LightGBM",
  "model_version": "phase4-v1.0",
  "feature_set": "all_55",
  "feature_count": 55,
  "threshold": 0.5,
  "analysis_mode": "combined_url_html",
  "html_available": true,
  "uncertain_incomplete_dom": false,
  "uncertainty_status": "confident",
  "uncertainty_reason": null,
  "shap_model": "PhishGuard Combined LightGBM",
  "shap_explanation_status": "success",
  "base_value": 24.31,
  "top_contributing_features": [
    {
      "feature": "total_links",
      "value": 4,
      "shap": -0.6123,
      "direction": "decreases_phishing_risk",
      "explanation": "total links = 4 pushes the prediction toward Legitimate (SHAP -0.6123)."
    }
  ],
  "html_inspection_evidence": {
    "website_accessible": true,
    "html_extracted": true,
    "inspection_status": "success",
    "http_status": 200,
    "page_title": "Example Cloud Docs",
    "html_features": {},
    "content_features": {},
    "security_indicators": []
  }
}
```

### 3.3 Error Responses (`400 Bad Request`)
Returned when JSON body is missing/empty or URL fails syntax/scheme validation (`""`, whitespace, `ftp://`, `javascript:`):
```json
{ "error": "Unsupported URL scheme 'ftp'." }
```
*Note*: Valid HTTP/HTTPS targets that are SSRF-blocked, unreachable, timed out, HTTP `>= 400`, unsupported MIME, or empty HTML return **`200 OK`** via **Case B (`url_only_fallback`)** with `html_available: false` and explanatory `html_inspection_evidence`.

---

## 4. `POST /analyze-website`
Runs standalone SSRF-safe static HTML inspection (`{"url": "https://..."}`) returning accessibility, redirects, 26 HTML feature indicators, content features, and factual security notes.
