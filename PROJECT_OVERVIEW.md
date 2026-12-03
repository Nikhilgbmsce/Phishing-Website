# PhishGuard AI — Project Overview

## 1. Problem Statement
Phishing attacks steal credentials and financial data by impersonating legitimate brands across deceptive URLs and cloned HTML login pages. Traditional security defenses exhibit major operational gaps:

1. **Reactive Blocklists Fail on Zero-Hour Attacks**: URL reputation lists lag behind newly registered phishing domains and ephemeral URLs.
2. **Opaque Black-Box Predictions**: Conventional classifiers output binary labels or probabilities without explaining which URL or webpage signals drove the risk score.
3. **Training/Inference Schema Mismatch in Legacy Datasets**: Many academic phishing models train on all 30 features of the legacy 2015 UCI Phishing Websites dataset (`11,055` rows)—which assumes external WHOIS, DNS age, Alexa traffic rank, PageRank, and live DOM columns—yet fill missing columns with static placeholder integers (`0` or `-1`) during URL-only inference.
4. **Silent Collapse When Live HTML Fails**: Multi-modal phishing classifiers that depend heavily on webpage HTML collapse when live pages time out, block scrapers (`HTTP 403/5xx`), sit behind SSRF-protected internal/invalid destinations, or render blank static DOM shells (e.g., JavaScript SPAs).

## 2. Project Objectives
PhishGuard AI addresses these challenges through six engineering objectives:

1. **Leak-Free Combined Dataset & Schema**: Assemble a large, deduplicated, conflict-free dataset combining modern URL, domain lexical, static HTML structure, redirect, and webpage content features (`62,976` clean samples across `40,641` unique registrable domains) split strictly by domain.
2. **Accurate High-Recall Phishing Detection**: Tune and validate tree-based gradient boosting (`LightGBM`) on all 55 combined features (`95.46%` held-out test accuracy, `0.9656` PR-AUC, `92.46%` phishing recall).
3. **Resilient Two-Model Production Routing**: Pair the 55-feature Combined model with a dedicated 23-feature URL-Only Fallback `LightGBM` (`88.31%` held-out test accuracy, threshold `0.65`) and explicit incomplete-DOM detection so unavailable or blank HTML never causes false accusations.
4. **Transparent Explainable AI (XAI)**: Integrate `shap.TreeExplainer` aligned strictly to Class `0 = Phishing` (`phishing_probability`), with human-readable feature attributions cleanly separated from raw HTML inspection evidence.
5. **Defense-in-Depth SSRF & Fetch Security**: Inspect live target pages safely without executing JavaScript, enforcing strict IP/DNS/redirect/MIME/timeout/size controls.
6. **Academic & Production Readiness**: Preserve the legacy 11-feature UCI (`url11`) pipeline for instant rollback (`PHISHGUARD_PIPELINE_MODE=url11`) and deliver a responsive 5-route React 18 + Flask web application.

## 3. Existing System vs. Proposed System

| Dimension | Existing / Legacy `url11` System | Proposed Phase 4–6 PhishGuard AI System |
| :--- | :--- | :--- |
| **Dataset Scope** | 2015 UCI dataset (`11,055` rows, random 80/20 split, domains can overlap train/test) | Combined CompPhish v4 + Ariyadasa Clean Dataset (`62,976` rows, `40,641` unique domains, strict domain-disjoint split) |
| **Feature Representation** | `11` ternary URL flags (`-1 / 0 / 1`); webpage HTML ignored by ML model | **`55` continuous/binary features** (`23` URL/Domain + `23` HTML Structure/Redirects + `9` Page Content); **`23` URL/Domain** fallback |
| **Primary Model** | `Random Forest` (UCI `url11`, 5-fold CV selected) | **Tuned `LightGBM`** (`all_55`, threshold `0.50`) + **Fallback `LightGBM`** (`url_domain_23`, threshold `0.65`) |
| **HTML Outage Handling** | HTML excluded from ML prediction | Three-regime routing (**Case A** `combined_url_html`, **Case B** `url_only_fallback`, **Case C** `incomplete_dom_fallback` flagged uncertain) |
| **Explainability** | Probability-space SHAP on UCI `11` flags | Startup-cached `TreeExplainer` for BOTH `55f` and `23f` models + category attribution (`URL & Domain`, `HTML Structure`, `Page Content`) |
| **Rollback Compatibility** | Only pipeline available | Preserved intact via `PHISHGUARD_PIPELINE_MODE=url11` and direct 11-feature JSON vector inference |

## 4. Phased Evolution Summary
- **Phase 1 & 1.5**: Built SSRF-safe BeautifulSoup HTML inspector, 5-route React + Vite frontend, and interactive UI verification.
- **Phase 2A–2C**: Designed 55-feature schema; ingested and deduplicated CompPhish (`15,358`) + Ariyadasa (`80,000`) into `62,976` domain-grouped clean samples.
- **Phase 3A–3D**: Benchmarked baselines; tuned **Combined `LightGBM` (`55f`, `th=0.50`)**; analyzed global/local SHAP and robustness; built **URL-Only Fallback `LightGBM` (`23f`, `th=0.65`)** and three-way routing logic.
- **Phase 4–6**: Integrated `ProductionInferenceRouter` into Flask + React, verified 8 E2E failure/routing scenarios (`A–H`), refined Dashboard/Features/Explainability/Home UX, hardened API limits & CORS, and completed comprehensive documentation.
