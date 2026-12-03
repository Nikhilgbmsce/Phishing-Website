"""combined_router.py -- Production inference router pairing Phase 3B (55f) and Phase 3D (23f) models.

Loads both frozen LightGBM pipelines and their TreeExplainers ONCE at startup.
Zero filesystem paths are exposed in returned API payloads.
"""

from __future__ import annotations

import json
import logging
import os
import sys
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap

logger = logging.getLogger("phishguard.router")

_HERE = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(_HERE)
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from combined_ml.extraction.offline_extractor import COMBINED_CORE_FEATURES  # noqa: E402
from combined_ml.preprocessing.url_utils import (  # noqa: E402
    URL_DOMAIN_FEATURE_NAMES,
    extract_url_and_domain_features,
    normalize_canonical_url,
)

DEFAULT_CONFIG_PATH = os.path.join(_HERE, "router_config.json")


def _build_human_explanation(feature: str, value: float | None, shap_val: float) -> str:
    """Create a concise human-readable directional summary without exaggerating single signals."""
    val_str = "missing (median-imputed)" if value is None else (
        f"{int(value)}" if float(value).is_integer() else f"{value:.3f}"
    )
    direction_phrase = (
        "pushes the prediction toward Phishing"
        if shap_val >= 0
        else "pushes the prediction toward Legitimate"
    )
    clean_name = feature.replace("_", " ")
    return f"{clean_name} = {val_str} {direction_phrase} (SHAP {shap_val:+.4f})."


class ProductionInferenceRouter:
    """Stateful singleton router managing Phase 3B (55f) + Phase 3D (23f) models and SHAP explainers."""

    def __init__(self, root_dir: str = ROOT_DIR, config_path: str = DEFAULT_CONFIG_PATH) -> None:
        self.root_dir = root_dir
        self.config_path = config_path
        self.config = self._load_config(config_path)

        self.model_version: str = str(self.config.get("model_version", "phase4-v1.0"))
        dom_cfg = self.config.get("dom_completeness", {})
        self.min_links = int(dom_cfg.get("min_links", 1))
        self.min_forms = int(dom_cfg.get("min_forms", 1))
        self.min_scripts = int(dom_cfg.get("min_scripts", 1))
        self.min_visible_text_chars = int(dom_cfg.get("min_visible_text_chars", 50))
        self.uncertainty_half_width = float(self.config.get("uncertainty_band_half_width", 0.10))
        self.shap_top_k = int(self.config.get("shap_top_k", 10))

        self.combined_pipeline: Any = None
        self.combined_features: list[str] = list(COMBINED_CORE_FEATURES)
        self.combined_threshold: float = float(
            self.config.get("combined_model", {}).get("default_threshold", 0.50)
        )
        self.combined_model_name: str = str(
            self.config.get("combined_model", {}).get("name", "PhishGuard Combined LightGBM")
        )
        self.combined_feature_set: str = str(
            self.config.get("combined_model", {}).get("feature_set", "all_55")
        )
        self.combined_explainer: Any = None
        self.combined_ready: bool = False
        self.combined_shap_ready: bool = False

        self.fallback_pipeline: Any = None
        self.fallback_features: list[str] = list(URL_DOMAIN_FEATURE_NAMES)
        self.fallback_threshold: float = float(
            self.config.get("fallback_model", {}).get("default_threshold", 0.65)
        )
        self.fallback_model_name: str = str(
            self.config.get("fallback_model", {}).get("name", "PhishGuard URL-Only Fallback LightGBM")
        )
        self.fallback_feature_set: str = str(
            self.config.get("fallback_model", {}).get("feature_set", "url_domain_23")
        )
        self.fallback_explainer: Any = None
        self.fallback_ready: bool = False
        self.fallback_shap_ready: bool = False

        self.load_errors: list[str] = []
        self._load_models_and_explainers()

    @staticmethod
    def _load_config(path: str) -> dict[str, Any]:
        if os.path.isfile(path):
            with open(path, "r", encoding="utf-8") as fh:
                return json.load(fh)
        return {}

    def _resolve_path(self, rel_or_abs: str) -> str:
        if os.path.isabs(rel_or_abs):
            return rel_or_abs
        return os.path.join(self.root_dir, rel_or_abs)

    def _load_models_and_explainers(self) -> None:
        # 1. Load Phase 3B Combined 55-feature LightGBM
        c_cfg = self.config.get("combined_model", {})
        try:
            c_model_path = self._resolve_path(
                c_cfg.get("model_path", "combined_ml/models/phase3b/selected_phase3b_candidate.joblib")
            )
            c_feat_path = self._resolve_path(
                c_cfg.get("features_path", "combined_ml/results/phase3b/selected_features.json")
            )
            c_th_path = self._resolve_path(
                c_cfg.get("threshold_path", "combined_ml/results/phase3b/threshold_config.json")
            )
            if not os.path.isfile(c_model_path):
                raise FileNotFoundError("Combined Phase 3B model artifact is not present.")
            if os.path.isfile(c_feat_path):
                with open(c_feat_path, "r", encoding="utf-8") as fh:
                    self.combined_features = list(json.load(fh)["features"])
            if os.path.isfile(c_th_path):
                with open(c_th_path, "r", encoding="utf-8") as fh:
                    self.combined_threshold = float(json.load(fh)["frozen_threshold"])
            self.combined_pipeline = joblib.load(c_model_path)
            self.combined_ready = True
            logger.info(
                "Loaded combined model (%s, %d features, threshold=%.2f).",
                self.combined_model_name,
                len(self.combined_features),
                self.combined_threshold,
            )
            try:
                self.combined_explainer = shap.TreeExplainer(self.combined_pipeline.named_steps["clf"])
                self.combined_shap_ready = True
            except Exception as exc:
                logger.warning("Combined TreeExplainer unavailable: %s", exc)
        except Exception as exc:
            msg = f"Combined model unavailable: {exc}"
            self.load_errors.append(msg)
            logger.warning(msg)

        # 2. Load Phase 3D Fallback 23-feature LightGBM
        f_cfg = self.config.get("fallback_model", {})
        try:
            f_model_path = self._resolve_path(
                f_cfg.get("model_path", "combined_ml/models/phase3d/selected_fallback_model.joblib")
            )
            f_th_path = self._resolve_path(
                f_cfg.get("config_path", "combined_ml/results/phase3d/fallback_threshold_config.json")
            )
            if not os.path.isfile(f_model_path):
                raise FileNotFoundError("Fallback Phase 3D model artifact is not present.")
            if os.path.isfile(f_th_path):
                with open(f_th_path, "r", encoding="utf-8") as fh:
                    fc = json.load(fh)
                    self.fallback_features = list(fc["fallback_features"])
                    self.fallback_threshold = float(fc["frozen_fallback_threshold"])
            self.fallback_pipeline = joblib.load(f_model_path)
            self.fallback_ready = True
            logger.info(
                "Loaded fallback model (%s, %d features, threshold=%.2f).",
                self.fallback_model_name,
                len(self.fallback_features),
                self.fallback_threshold,
            )
            try:
                self.fallback_explainer = shap.TreeExplainer(self.fallback_pipeline.named_steps["clf"])
                self.fallback_shap_ready = True
            except Exception as exc:
                logger.warning("Fallback TreeExplainer unavailable: %s", exc)
        except Exception as exc:
            msg = f"Fallback model unavailable: {exc}"
            self.load_errors.append(msg)
            logger.warning(msg)

    @property
    def router_ready(self) -> bool:
        return self.combined_ready and self.fallback_ready

    def is_meaningful_dom(self, row_features: dict[str, Any]) -> bool:
        """True only when static HTML was parsed cleanly and exceeds empty/minimal DOM gates."""
        html_avail = row_features.get("html_available", 0)
        if html_avail is None or pd.isna(html_avail) or int(float(html_avail)) != 1:
            return False

        links = float(row_features.get("total_links") or 0.0)
        forms = float(row_features.get("total_forms") or 0.0)
        scripts = float(row_features.get("total_scripts") or 0.0)
        text_len = float(row_features.get("visible_text_length") or 0.0)

        return (
            links >= self.min_links
            or forms >= self.min_forms
            or scripts >= self.min_scripts
            or text_len >= self.min_visible_text_chars
        )

    def build_features_from_scan(
        self,
        raw_url: str,
        website_report: dict[str, Any] | None,
    ) -> dict[str, Any]:
        """
        Assemble the ordered numeric feature dict (23 URL+Domain features always;
        32 HTML+Content features populated from website_report when html_extracted=True).
        """
        norm = normalize_canonical_url(raw_url)
        feats: dict[str, Any] = dict(extract_url_and_domain_features(norm["normalized_url"]))

        http_status = website_report.get("http_status") if website_report else None
        http_ok = http_status is None or int(http_status) < 400
        html_ok = bool(
            website_report
            and website_report.get("html_extracted")
            and isinstance(website_report.get("html_features"), dict)
            and http_ok
        )
        if not html_ok:
            feats["html_available"] = 0
            for col in self.combined_features:
                if col not in feats:
                    feats[col] = np.nan
            return feats

        hf = website_report["html_features"]
        forms = hf.get("forms", {})
        iframes = hf.get("iframes", {})
        links = hf.get("hyperlinks", {})
        scripts = hf.get("scripts", {})
        page_info = hf.get("page_info", {})
        sec_flags = hf.get("security_flags", {})
        content = website_report.get("content_features") or {}

        total_links = int(links.get("total_links", 0))
        ext_links = int(links.get("external_links", 0))
        emp_links = int(links.get("empty_links", 0))

        feats.update(
            {
                "html_available": 1,
                "total_forms": float(forms.get("total_forms", 0)),
                "password_fields": float(forms.get("password_fields", 0)),
                "email_fields": float(forms.get("email_fields", 0)),
                "hidden_fields": float(forms.get("hidden_fields", 0)),
                "external_form_actions": float(forms.get("external_form_actions", 0)),
                "empty_form_actions": float(forms.get("empty_form_actions", 0)),
                "suspicious_form_actions": float(forms.get("suspicious_form_actions", 0)),
                "total_iframes": float(iframes.get("total_iframes", 0)),
                "external_iframes": float(iframes.get("external_iframes", 0)),
                "suspicious_iframes": float(iframes.get("suspicious_iframes", 0)),
                "total_links": float(total_links),
                "external_links": float(ext_links),
                "empty_links": float(emp_links),
                "external_link_ratio": float(round(ext_links / total_links, 6)) if total_links > 0 else 0.0,
                "empty_link_ratio": float(round(emp_links / total_links, 6)) if total_links > 0 else 0.0,
                "total_scripts": float(scripts.get("total_scripts", 0)),
                "external_scripts": float(scripts.get("external_scripts", 0)),
                "inline_scripts": float(scripts.get("inline_scripts", 0)),
                "unrelated_domain_scripts": float(scripts.get("unrelated_domain_scripts", 0)),
                "hidden_elements": float(page_info.get("hidden_elements", 0)),
                "external_resources": float(page_info.get("external_resources", 0)),
                "meta_refresh_redirect": float(int(bool(sec_flags.get("meta_refresh_redirect", False)))),
                "has_page_title": float(content.get("has_page_title", int(bool(website_report.get("page_title"))))),
                "title_length": float(content.get("title_length", len(website_report.get("page_title") or ""))),
                "domain_token_in_title": float(content.get("domain_token_in_title", 0)),
                "suspicious_keywords_title": float(content.get("suspicious_keywords_title", 0)),
                "suspicious_keywords_body": float(content.get("suspicious_keywords_body", 0)),
                "has_meta_description": float(
                    content.get("has_meta_description", int(bool(website_report.get("meta_description"))))
                ),
                "visible_text_length": float(content.get("visible_text_length", 0)),
                "button_count": float(content.get("button_count", page_info.get("button_count", 0))),
                "image_count": float(content.get("image_count", page_info.get("image_count", 0))),
            }
        )
        return feats

    @staticmethod
    def _predict_class0_prob(pipeline: Any, X_df: pd.DataFrame) -> float:
        clf = pipeline.named_steps["clf"]
        classes = list(getattr(clf, "classes_", [0, 1]))
        phish_idx = classes.index(0) if 0 in classes else 0
        proba = pipeline.predict_proba(X_df)[0]
        return float(np.clip(proba[phish_idx], 0.0, 1.0))

    @staticmethod
    def _compute_single_shap(
        pipeline: Any,
        explainer: Any,
        X_raw_df: pd.DataFrame,
        feature_names: list[str],
        p_phish: float,
        top_k: int,
    ) -> tuple[list[dict[str, Any]], float | None, str]:
        """
        Compute single-row SHAP oriented strictly toward Class 0 (Phishing).
        Never raises: returns ([], None, 'failed: ...') if SHAP fails.
        """
        if explainer is None:
            return [], None, "unavailable"
        try:
            X_imp = pipeline.named_steps["imputer"].transform(X_raw_df)
            raw_sv = explainer.shap_values(X_imp)
            raw_ev = explainer.expected_value

            if isinstance(raw_sv, list):
                sv = np.asarray(raw_sv[0][0], dtype=float)
                ev_phish = float(np.asarray(raw_ev, dtype=float).ravel()[0])
            else:
                arr = np.asarray(raw_sv, dtype=float)
                if arr.ndim == 3:
                    phish_idx = list(pipeline.named_steps["clf"].classes_).index(0)
                    sv = arr[0, :, phish_idx]
                    ev_phish = float(np.asarray(raw_ev, dtype=float).ravel()[phish_idx])
                elif arr.ndim == 2:
                    sv_cand = arr[0]
                    ev_scalar = float(np.asarray(raw_ev, dtype=float).ravel()[-1])
                    margin = float(ev_scalar + sv_cand.sum())
                    p_pos = 1.0 / (1.0 + np.exp(-np.clip(margin, -50.0, 50.0)))
                    p_neg = 1.0 / (1.0 + np.exp(np.clip(margin, -50.0, 50.0)))
                    if abs(p_neg - p_phish) <= abs(p_pos - p_phish):
                        sv = -sv_cand
                        ev_phish = -ev_scalar
                    else:
                        sv = sv_cand
                        ev_phish = ev_scalar
                else:
                    raise ValueError(f"Unsupported SHAP output shape {arr.shape}")

            base_prob_pct = round(float(1.0 / (1.0 + np.exp(-np.clip(ev_phish, -50.0, 50.0)))) * 100.0, 2)
            entries: list[dict[str, Any]] = []
            for idx, col in enumerate(feature_names):
                raw_v = X_raw_df.iloc[0][col]
                clean_v = None if pd.isna(raw_v) else round(float(raw_v), 4)
                s_val = float(sv[idx])
                entries.append(
                    {
                        "feature": col,
                        "value": clean_v if clean_v is not None else round(float(X_imp[0, idx]), 4),
                        "shap": round(s_val, 6),
                        "direction": (
                            "increases_phishing_risk" if s_val >= 0 else "decreases_phishing_risk"
                        ),
                        "explanation": _build_human_explanation(col, clean_v, s_val),
                    }
                )
            entries.sort(key=lambda item: abs(item["shap"]), reverse=True)
            return entries[:top_k], base_prob_pct, "success"
        except Exception as exc:
            logger.warning("SHAP computation failed cleanly without aborting prediction: %s", exc)
            return [], None, "failed"

    def predict(
        self,
        raw_url: str,
        website_report: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Run Case A/B/C routed prediction + SHAP attribution for a validated HTTP/HTTPS URL."""
        if not self.router_ready:
            raise RuntimeError("Combined/fallback router models are not loaded.")

        logger.info("Extracting features for URL submission.")
        feats = self.build_features_from_scan(raw_url, website_report)
        html_avail = int(feats.get("html_available", 0)) == 1
        meaningful_dom = self.is_meaningful_dom(feats) if html_avail else False

        if html_avail and meaningful_dom:
            analysis_mode = "combined_url_html"
            pipeline = self.combined_pipeline
            explainer = self.combined_explainer if self.combined_shap_ready else None
            features = self.combined_features
            threshold = self.combined_threshold
            model_name = self.combined_model_name
            feature_set = self.combined_feature_set
            uncertain_incomplete_dom = False
        elif html_avail and not meaningful_dom:
            # Case C: Empty or incomplete DOM -> never classify as phishing merely for 0 DOM links/text;
            # route to URL-only fallback and mark explicitly uncertain.
            analysis_mode = "incomplete_dom_fallback"
            pipeline = self.fallback_pipeline
            explainer = self.fallback_explainer if self.fallback_shap_ready else None
            features = self.fallback_features
            threshold = self.fallback_threshold
            model_name = self.fallback_model_name
            feature_set = self.fallback_feature_set
            uncertain_incomplete_dom = True
        else:
            # Case B: HTML unavailable -> dedicated 23-feature URL-only fallback
            analysis_mode = "url_only_fallback"
            pipeline = self.fallback_pipeline
            explainer = self.fallback_explainer if self.fallback_shap_ready else None
            features = self.fallback_features
            threshold = self.fallback_threshold
            model_name = self.fallback_model_name
            feature_set = self.fallback_feature_set
            uncertain_incomplete_dom = False

        logger.info(
            "Router selected mode=%s model=%s feature_set=%s html_available=%s",
            analysis_mode,
            model_name,
            feature_set,
            html_avail,
        )

        X_df = pd.DataFrame([{col: feats.get(col, np.nan) for col in features}], columns=features).astype(float)
        p_phish = self._predict_class0_prob(pipeline, X_df)
        pred_class = 0 if p_phish >= threshold else 1
        pred_label = "Phishing" if pred_class == 0 else "Legitimate"

        phish_pct = round(p_phish * 100.0, 2)
        legit_pct = round(100.0 - phish_pct, 2)

        low_margin = abs(p_phish - threshold) <= self.uncertainty_half_width
        if uncertain_incomplete_dom:
            uncertainty_status = "uncertain_incomplete_dom"
            uncertainty_reason = (
                "Fetched HTML contained minimal or empty static DOM structure (0 links, forms, and scripts, "
                "and < 50 visible text characters), such as a JavaScript SPA shell or challenge page. "
                "Routed to the URL-only fallback model and marked uncertain so empty pages are not flagged "
                "as phishing solely due to missing static HTML elements."
            )
        elif analysis_mode == "url_only_fallback":
            uncertainty_status = "url_fallback_low_margin" if low_margin else "url_fallback_only"
            uncertainty_reason = (
                "Live webpage HTML could not be inspected; prediction relies exclusively on the 23-feature "
                "URL and hostname fallback classifier."
            )
        elif low_margin:
            uncertainty_status = "low_confidence_margin"
            uncertainty_reason = (
                f"Predicted phishing probability ({phish_pct:.2f}%) lies near the {threshold * 100:.0f}% decision "
                "boundary; inspect SHAP drivers and HTML evidence carefully."
            )
        else:
            uncertainty_status = "confident"
            uncertainty_reason = None

        top_shap, base_prob_pct, shap_status = self._compute_single_shap(
            pipeline=pipeline,
            explainer=explainer,
            X_raw_df=X_df,
            feature_names=features,
            p_phish=p_phish,
            top_k=self.shap_top_k,
        )

        logger.info(
            "Prediction complete: class=%s (phish=%.2f%%, mode=%s, shap=%s)",
            pred_label,
            phish_pct,
            analysis_mode,
            shap_status,
        )

        feature_values_clean = {
            col: (None if pd.isna(X_df.iloc[0][col]) else round(float(X_df.iloc[0][col]), 4))
            for col in features
        }

        return {
            "submitted_url": str(raw_url).strip(),
            "predicted_class": int(pred_class),
            "predicted_label": pred_label,
            "label": int(pred_class),
            "prediction": pred_label.lower(),
            "phishing_probability": phish_pct,
            "legitimate_probability": legit_pct,
            "model_name": model_name,
            "model_version": self.model_version,
            "feature_set": feature_set,
            "feature_count": len(features),
            "features": list(features),
            "feature_values": feature_values_clean,
            "threshold": round(float(threshold), 2),
            "analysis_mode": analysis_mode,
            "html_available": bool(html_avail),
            "uncertain_incomplete_dom": bool(uncertain_incomplete_dom),
            "uncertainty_status": uncertainty_status,
            "uncertainty_reason": uncertainty_reason,
            "top_contributing_features": top_shap,
            "shap_values": top_shap,
            "base_value": base_prob_pct,
            "shap_model": model_name if shap_status == "success" else None,
            "shap_explanation_status": shap_status,
        }
