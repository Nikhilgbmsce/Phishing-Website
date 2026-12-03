# PhishGuard AI — HTML Inspection Documentation

## 1. Static Non-JS HTML Inspection Philosophy
PhishGuard AI inspects live webpages **statically** using Python `requests` + `BeautifulSoup` (`html.parser`) without running a headless browser or executing JavaScript (`backend/website_scanner.py`, `backend/html_extractor.py`, `combined_ml/extraction/offline_extractor.py`). This eliminates drive-by JavaScript execution risks, avoids browser container overhead, and guarantees predictable server latency.

---

## 2. Extracted HTML & Content Features (`32` Features Added to `all_55`)

When live HTML is retrieved (`HTTP < 400`, MIME `text/html` or `application/xhtml+xml`, size `<= 2 MB`), the extractor produces two structured feature layers:

### 2.1 HTML Structure & Redirect Features (`23` features)
- **Availability**: `html_available` (`1` when parsed, `0` when fallback/unavailable)
- **Forms (`7`)**: `total_forms`, `password_fields`, `email_fields`, `hidden_fields`, `external_form_actions`, `empty_form_actions`, `suspicious_form_actions` (`mailto:` / `javascript:` actions)
- **Iframes (`3`)**: `total_iframes`, `external_iframes`, `suspicious_iframes` (hidden or zero-dimension iframes)
- **Hyperlinks (`5`)**: `total_links`, `external_links`, `empty_links`, `external_link_ratio`, `empty_link_ratio`
- **Scripts (`4`)**: `total_scripts`, `external_scripts`, `inline_scripts`, `unrelated_domain_scripts`
- **Page & Redirect Signals (`3`)**: `hidden_elements` (`display:none`, `visibility:hidden`, `opacity:0`, `hidden`), `external_resources`, `meta_refresh_redirect`

### 2.2 Webpage Content & Text Features (`9` features)
Computed once in `website_scanner.py` via `extract_content_features_from_html()`:
- `has_page_title`, `title_length`, `domain_token_in_title`
- `suspicious_keywords_title`, `suspicious_keywords_body` (counts credential/urgency vocabulary in `<title>` and visible text)
- `has_meta_description`, `visible_text_length`, `button_count`, `image_count`

---

## 3. Incomplete-DOM Guard (`Case C Routing`) & Evidence vs. SHAP Separation

### 3.1 Three-Case DOM Routing (`backend/router_config.json` & `backend/combined_router.py`)
`ProductionInferenceRouter.is_meaningful_dom()` requires at least one meaningful static DOM indicator:
```text
total_links >= 1 OR total_forms >= 1 OR total_scripts >= 1 OR visible_text_length >= 50
```
- **Case A (`combined_url_html`, 55f, threshold `0.50`)**: `html_available == 1`, `http_status < 400`, and `is_meaningful_dom == True`.
- **Case B (`url_only_fallback`, 23f, threshold `0.65`)**: Unreachable site, timeout, `http_status >= 400`, SSRF block, non-HTML MIME, oversized body, empty body, or `include_html: false`.
- **Case C (`incomplete_dom_fallback`, 23f, threshold `0.65`, `uncertain_incomplete_dom: true`)**: HTTP `200` returned valid HTML, but DOM counts fall below all `dom_completeness` thresholds (e.g., blank JavaScript SPA shell `<div id="root"></div>`). Routing to the 23-feature URL fallback prevents the `78.17%` false-positive burst measured in Phase 3C when empty DOM shells hit the 55-feature classifier.

### 3.2 Separation of HTML Inspection Evidence vs. SHAP Attributions
- **HTML Inspection Evidence Panel (`WebsiteHtmlAnalysis.jsx`)**: Displays raw factual webpage observations (`page_title`, `http_status`, `redirects`, form/script/iframe counts, and non-binding security indicators).
- **SHAP Explanations (`ShapChart.jsx`, `ExplainabilityPage.jsx`)**: Quantifies additive log-odds contribution per active ML model feature toward `P(Phishing)`. Even individual suspicious HTML indicators (such as a login form or external script) are never presented as standalone proof of phishing.

---

## 4. Limitations of Static Inspection
- Dynamically JavaScript-rendered login forms or SPA routes without static fallback HTML are not hydrated on the backend (mitigated safely via Case C uncertainty reporting).
- Bot-protection / WAF interstitials returning HTTP `403` / `503` are intentionally routed to Case B (`url_only_fallback`) rather than classifying generic WAF text as target webpage content.
