"""live_router.py -- Experimental missing-HTML & empty-DOM routing readiness engine (Phase 3D).

Not integrated into production backend/app.py. Routes inference cleanly between:
  Case A: Meaningful HTML available -> Frozen Phase 3B 55-feature Combined LightGBM
  Case B: HTML unavailable / fetch failed -> Phase 3D Dedicated URL-Only Fallback
  Case C: HTML fetched but empty/incomplete DOM -> Configurable policy:
          'fallback_to_url' | 'mark_uncertain' | 'insufficient_page_content'
"""

from __future__ import annotations

import json
import os
from typing import Any

import joblib
import numpy as np
import pandas as pd

from combined_ml.explainability.phase3c_shap import predict_phishing_proba
from combined_ml.extraction.offline_extractor import (
    COMBINED_CORE_FEATURES,
    extract_content_features_from_html,
)
from combined_ml.preprocessing.url_utils import (
    extract_url_and_domain_features,
    normalize_canonical_url,
)
from combined_ml.training.phase3b_tuner import evaluate_probabilities
from html_extractor import HTMLExtractionError, extract_html_features

EMPTY_DOM_MIN_TEXT_CHARS = 50
EMPTY_DOM_MIN_LINKS = 1
EMPTY_DOM_MIN_FORMS = 1
EMPTY_DOM_MIN_SCRIPTS = 1


def is_meaningful_dom_row(row: pd.Series | dict[str, Any]) -> bool:
    """
    Determine whether an extracted page has sufficient DOM structure beyond an empty/stub shell.
    Returns False if html_available == 0 or if links==0, forms==0, scripts==0, and visible_text < 50 chars.
    """
    html_avail = row.get("html_available", 0)
    if pd.isna(html_avail) or int(float(html_avail)) != 1:
        return False

    links = float(row.get("total_links", 0) if not pd.isna(row.get("total_links", 0)) else 0.0)
    forms = float(row.get("total_forms", 0) if not pd.isna(row.get("total_forms", 0)) else 0.0)
    scripts = float(row.get("total_scripts", 0) if not pd.isna(row.get("total_scripts", 0)) else 0.0)
    text_len = float(row.get("visible_text_length", 0) if not pd.isna(row.get("visible_text_length", 0)) else 0.0)

    has_structure = (
        links >= EMPTY_DOM_MIN_LINKS
        or forms >= EMPTY_DOM_MIN_FORMS
        or scripts >= EMPTY_DOM_MIN_SCRIPTS
        or text_len >= EMPTY_DOM_MIN_TEXT_CHARS
    )
    return bool(has_structure)


class Phase3DLiveRouter:
    """Dual-model routing engine pairing frozen Phase 3B LightGBM with Phase 3D URL-only fallback."""

    VALID_EMPTY_DOM_POLICIES = {
        "fallback_to_url",
        "mark_uncertain",
        "insufficient_page_content",
    }

    def __init__(
        self,
        combined_pipeline: Any,
        combined_features: list[str],
        combined_threshold: float,
        fallback_pipeline: Any,
        fallback_features: list[str],
        fallback_threshold: float,
        *,
        uncertainty_band_half_width: float = 0.10,
    ) -> None:
        self.combined_pipeline = combined_pipeline
        self.combined_features = list(combined_features)
        self.combined_threshold = float(combined_threshold)
        self.fallback_pipeline = fallback_pipeline
        self.fallback_features = list(fallback_features)
        self.fallback_threshold = float(fallback_threshold)
        self.uncertainty_band_half_width = float(uncertainty_band_half_width)

    @classmethod
    def from_project_root(cls, project_root: str) -> "Phase3DLiveRouter":
        c_model_p = os.path.join(project_root, "combined_ml", "models", "phase3b", "selected_phase3b_candidate.joblib")
        c_feat_p = os.path.join(project_root, "combined_ml", "results", "phase3b", "selected_features.json")
        c_th_p = os.path.join(project_root, "combined_ml", "results", "phase3b", "threshold_config.json")

        f_model_p = os.path.join(project_root, "combined_ml", "models", "phase3d", "selected_fallback_model.joblib")
        f_cfg_p = os.path.join(project_root, "combined_ml", "results", "phase3d", "fallback_threshold_config.json")

        with open(c_feat_p, "r", encoding="utf-8") as fh:
            c_feats = list(json.load(fh)["features"])
        with open(c_th_p, "r", encoding="utf-8") as fh:
            c_thresh = float(json.load(fh)["frozen_threshold"])
        with open(f_cfg_p, "r", encoding="utf-8") as fh:
            f_cfg = json.load(fh)

        return cls(
            combined_pipeline=joblib.load(c_model_p),
            combined_features=c_feats,
            combined_threshold=c_thresh,
            fallback_pipeline=joblib.load(f_model_p),
            fallback_features=list(f_cfg["fallback_features"]),
            fallback_threshold=float(f_cfg["frozen_fallback_threshold"]),
        )

    def extract_single_payload(self, url: str, html_text: str | None = None) -> dict[str, Any]:
        """Extract exact live features from URL and optional static HTML without network I/O."""
        norm = normalize_canonical_url(url)
        row: dict[str, Any] = dict(extract_url_and_domain_features(norm["normalized_url"]))

        if html_text is not None and str(html_text).strip():
            try:
                parsed_html = extract_html_features(str(html_text), final_url=norm["normalized_url"], redirect_chain=None)
                hf = parsed_html["html_features"]
                forms = hf["forms"]
                iframes = hf["iframes"]
                links = hf["hyperlinks"]
                scripts = hf["scripts"]
                page_info = hf["page_info"]
                sec_flags = hf["security_flags"]

                total_links = int(links["total_links"])
                ext_links = int(links["external_links"])
                emp_links = int(links["empty_links"])

                row.update(
                    {
                        "html_available": 1,
                        "total_forms": float(forms["total_forms"]),
                        "password_fields": float(forms["password_fields"]),
                        "email_fields": float(forms["email_fields"]),
                        "hidden_fields": float(forms["hidden_fields"]),
                        "external_form_actions": float(forms["external_form_actions"]),
                        "empty_form_actions": float(forms["empty_form_actions"]),
                        "suspicious_form_actions": float(forms["suspicious_form_actions"]),
                        "total_iframes": float(iframes["total_iframes"]),
                        "external_iframes": float(iframes["external_iframes"]),
                        "suspicious_iframes": float(iframes["suspicious_iframes"]),
                        "total_links": float(total_links),
                        "external_links": float(ext_links),
                        "empty_links": float(emp_links),
                        "external_link_ratio": float(round(ext_links / total_links, 6)) if total_links > 0 else 0.0,
                        "empty_link_ratio": float(round(emp_links / total_links, 6)) if total_links > 0 else 0.0,
                        "total_scripts": float(scripts["total_scripts"]),
                        "external_scripts": float(scripts["external_scripts"]),
                        "inline_scripts": float(scripts["inline_scripts"]),
                        "unrelated_domain_scripts": float(scripts["unrelated_domain_scripts"]),
                        "hidden_elements": float(page_info["hidden_elements"]),
                        "external_resources": float(page_info["external_resources"]),
                        "meta_refresh_redirect": float(int(bool(sec_flags["meta_refresh_redirect"]))),
                    }
                )
                row.update(
                    extract_content_features_from_html(
                        str(html_text),
                        parsed_html["page_title"],
                        parsed_html["meta_description"],
                        page_info,
                        norm["registrable_domain"],
                    )
                )
            except HTMLExtractionError:
                row["html_available"] = 0
        else:
            row["html_available"] = 0

        if int(row.get("html_available", 0)) == 0:
            for col in self.combined_features:
                if col not in row:
                    row[col] = np.nan
        return row

    def route_single(
        self,
        url: str,
        html_text: str | None = None,
        *,
        empty_dom_policy: str = "mark_uncertain",
    ) -> dict[str, Any]:
        """Classify a single URL (+ optional HTML) through Case A / B / C routing."""
        if empty_dom_policy not in self.VALID_EMPTY_DOM_POLICIES:
            raise ValueError(f"Invalid empty_dom_policy: {empty_dom_policy}")

        feats = self.extract_single_payload(url, html_text=html_text)
        df_row = pd.DataFrame([feats])
        batch_out = self.predict_batch(df_row, empty_dom_policy=empty_dom_policy)
        rec = batch_out.iloc[0].to_dict()
        rec["url"] = url
        return rec

    def predict_batch(
        self,
        df: pd.DataFrame,
        *,
        empty_dom_policy: str = "fallback_to_url",
    ) -> pd.DataFrame:
        """
        Route every row through Case A (combined 55f), Case B (missing HTML -> URL fallback),
        or Case C (fetched HTML but empty/incomplete DOM -> configured policy).
        """
        if empty_dom_policy not in self.VALID_EMPTY_DOM_POLICIES:
            raise ValueError(f"Invalid empty_dom_policy: {empty_dom_policy}")

        html_avail = (df["html_available"].fillna(0).astype(float) == 1.0).values
        meaningful = np.array([is_meaningful_dom_row(df.iloc[i]) for i in range(len(df))], dtype=bool)

        case_a = html_avail & meaningful
        case_b = ~html_avail
        case_c = html_avail & (~meaningful)

        X_comb = df[self.combined_features].astype(float)
        X_fall = df[self.fallback_features].astype(float)

        p_comb = predict_phishing_proba(self.combined_pipeline, X_comb)
        p_fall = predict_phishing_proba(self.fallback_pipeline, X_fall)

        n = len(df)
        out_prob = np.zeros(n, dtype=float)
        out_pred = np.ones(n, dtype=int)
        out_case = np.empty(n, dtype=object)
        out_model = np.empty(n, dtype=object)
        out_status = np.empty(n, dtype=object)
        out_uncertain = np.zeros(n, dtype=bool)

        # Case A -> Combined 55-feature LightGBM
        out_case[case_a] = "A_meaningful_html"
        out_model[case_a] = "combined_lgb_55"
        out_prob[case_a] = p_comb[case_a]
        out_pred[case_a] = np.where(p_comb[case_a] >= self.combined_threshold, 0, 1)
        near_c = np.abs(p_comb - self.combined_threshold) <= self.uncertainty_band_half_width
        out_status[case_a] = np.where(near_c[case_a], "uncertain_low_margin", "predicted")
        out_uncertain[case_a] = near_c[case_a]

        # Case B -> Missing HTML -> Dedicated URL-only Fallback
        out_case[case_b] = "B_missing_html"
        out_model[case_b] = "url_fallback"
        out_prob[case_b] = p_fall[case_b]
        out_pred[case_b] = np.where(p_fall[case_b] >= self.fallback_threshold, 0, 1)
        near_f = np.abs(p_fall - self.fallback_threshold) <= self.uncertainty_band_half_width
        out_status[case_b] = np.where(near_f[case_b], "predicted_fallback_uncertain", "predicted_fallback")
        out_uncertain[case_b] = near_f[case_b]

        # Case C -> Empty/Incomplete DOM
        out_case[case_c] = "C_empty_incomplete_dom"
        out_prob[case_c] = p_fall[case_c]
        if empty_dom_policy == "fallback_to_url":
            out_model[case_c] = "url_fallback"
            out_pred[case_c] = np.where(p_fall[case_c] >= self.fallback_threshold, 0, 1)
            out_status[case_c] = np.where(near_f[case_c], "predicted_fallback_uncertain", "predicted_fallback")
            out_uncertain[case_c] = near_f[case_c]
        elif empty_dom_policy == "mark_uncertain":
            out_model[case_c] = "url_fallback_uncertain"
            out_pred[case_c] = np.where(p_fall[case_c] >= self.fallback_threshold, 0, 1)
            out_status[case_c] = "uncertain_incomplete_dom"
            out_uncertain[case_c] = True
        else:  # insufficient_page_content
            out_model[case_c] = "abstained_insufficient_content"
            out_pred[case_c] = -1  # Abstained (neither phishing nor legitimate claim)
            out_status[case_c] = "insufficient_page_content"
            out_uncertain[case_c] = True

        return pd.DataFrame(
            {
                "routing_case": out_case,
                "model_used": out_model,
                "status": out_status,
                "uncertain": out_uncertain,
                "phishing_probability": np.round(out_prob, 6),
                "predicted_class": out_pred,
            },
            index=df.index,
        )


def evaluate_routed_dataframe(
    router: Phase3DLiveRouter,
    df: pd.DataFrame,
    y_true: np.ndarray,
    *,
    empty_dom_policy: str = "fallback_to_url",
) -> dict[str, Any]:
    """Evaluate overall coverage, abstention rate, and effective predictive metrics of a routing policy."""
    routed = router.predict_batch(df, empty_dom_policy=empty_dom_policy)
    abstained = routed["predicted_class"].values == -1
    covered = ~abstained

    case_counts = {str(k): int(v) for k, v in routed["routing_case"].value_counts().to_dict().items()}
    status_counts = {str(k): int(v) for k, v in routed["status"].value_counts().to_dict().items()}

    if covered.any():
        # Score predicted classes directly against applied per-row thresholds via binary decision override:
        # Since threshold may differ between combined (0.50) and fallback, compute confusion/accuracy from predicted_class directly!
        y_phish = (y_true[covered] == 0).astype(int)
        y_pred_phish = (routed.loc[covered, "predicted_class"].values == 0).astype(int)
        # Note: evaluate_probabilities evaluates AUC/PR-AUC on p_phish, while discrete Acc/Prec/Rec/FPR need the per-model thresholded decisions:
        tp = int(((y_phish == 1) & (y_pred_phish == 1)).sum())
        fn = int(((y_phish == 1) & (y_pred_phish == 0)).sum())
        fp = int(((y_phish == 0) & (y_pred_phish == 1)).sum())
        tn = int(((y_phish == 0) & (y_pred_phish == 0)).sum())
        acc = (tp + tn) / len(y_phish)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0
        prob_metrics = evaluate_probabilities(routed.loc[covered, "phishing_probability"].values, y_true[covered], threshold=0.50)
        effective_metrics = {
            "evaluated_samples": int(covered.sum()),
            "accuracy": round(acc, 6),
            "precision": round(prec, 6),
            "phishing_recall": round(rec, 6),
            "f1_score": round(f1, 6),
            "fpr": round(fpr, 6),
            "fnr": round(fnr, 6),
            "roc_auc": prob_metrics["roc_auc"],
            "pr_auc": prob_metrics["pr_auc"],
            "confusion_matrix_phish_pos": {
                "tn_legit_correct": tn,
                "fp_legit_flagged_phish": fp,
                "fn_phish_missed": fn,
                "tp_phish_caught": tp,
            },
        }
    else:
        effective_metrics = {"evaluated_samples": 0}

    return {
        "empty_dom_policy": empty_dom_policy,
        "total_samples": int(len(df)),
        "coverage_rate": round(float(covered.mean()), 6),
        "abstained_count": int(abstained.sum()),
        "uncertain_rate": round(float(routed["uncertain"].mean()), 6),
        "routing_case_counts": case_counts,
        "status_counts": status_counts,
        "effective_metrics_on_predicted": effective_metrics,
    }
