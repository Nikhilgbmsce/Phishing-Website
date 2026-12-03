# PhishGuard AI — Architecture Overview

Concise architectural summary. For full module walkthroughs, see Chapter 4, 6, 9, and 11 of [../PHISHGUARD_AI_COMPLETE_PROJECT_GUIDE.md](../PHISHGUARD_AI_COMPLETE_PROJECT_GUIDE.md).

## System Request Flow
```mermaid
flowchart LR
    UI["React 18 SPA (:5173)"] -->|"POST /predict {url, include_html:true}"| API["Flask API (backend/app.py)"]
    API --> VAL["SSRF Guard (url_validator.py)"]
    VAL --> SCAN["Streaming Scanner (website_scanner.py)"]
    SCAN --> EXT["BeautifulSoup + Content Extractors"]
    EXT --> RTR["ProductionInferenceRouter (combined_router.py)"]
    RTR -->|"Case A: Meaningful DOM"| M55["Combined LightGBM (55f, th=0.50)"]
    RTR -->|"Case B: HTML Unavailable / Blocked / >=400"| M23["Fallback LightGBM (23f, th=0.65)"]
    RTR -->|"Case C: Empty/Minimal Static DOM"| M23U["Fallback LightGBM (23f, th=0.65, uncertain=true)"]
    M55 & M23 & M23U --> SHAP["Class-0 SHAP TreeExplainer"]
    SHAP --> UI
```

## Key Architectural Guarantees
1. **Single Unified Scan Call**: `PredictionContext.jsx` calls `POST /predict` with `include_html: true` once per URL submission so HTML evidence, ML probabilities, and SHAP match the exact same page fetch.
2. **Startup Singleton Loading**: Both LightGBM pipelines and both SHAP `TreeExplainer` instances load once at server boot (`router_config.json`); legacy UCI `url11` SHAP initializes lazily when needed.
3. **Strict Evidence Separation**: Static HTML indicators (`WebsiteHtmlAnalysis`) never get mislabeled as ML feature attributions (`ShapChart`).
4. **Defense-in-Depth SSRF Protection**: Scheme filtering, private/loopback/metadata/NAT64/obfuscated IP blocking, DNS lookup check, manual redirect validation (`<= 5` hops), connected-socket peer check, `5s/8s` timeouts, `2 MB` body cap, and zero JS execution.
