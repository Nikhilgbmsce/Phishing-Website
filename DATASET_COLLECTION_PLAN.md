# Phase 2A — Dataset Collection, Quality Control & Preprocessing Architecture Plan

This plan defines the exact directory structure, verified download workflow, strict data-quality controls, anti-leakage guarantees, and offline preprocessing architecture for building PhishGuard AI's combined URL + HTML dataset in **Phase 2B**.

---

## 1. Proposed Directory Structure

Keep the legacy UCI files (`dataset/phishing.csv`, `ml_model/*.pkl`, `ml_training/`) completely isolated and untouched while staging combined dataset work inside dedicated versioned folders:

```text
phishing_detection/
├── dataset/                              # UNTOUCHED legacy UCI benchmark (phishing.csv)
├── ml_model/                             # UNTOUCHED production url11 Random Forest + SHAP
├── ml_training/                          # UNTOUCHED url11 training pipeline
├── combined_data/                        # NEW (Phase 2B — gitignored raw HTML archives)
│   ├── raw/                              # Read-only vendor archives (never executed in browser)
│   │   ├── compphish/                    # Mendeley CompPhish (URLs + .txt HTML + metadata)
│   │   ├── ariyadasa_2021/               # Mendeley Ariyadasa (index.sql + archived .html files)
│   │   └── phishpedia_optional/          # Academic-only supplemental brand HTML (if approved)
│   ├── interim/
│   │   ├── manifest.parquet              # Unified normalized index (sample_id, url, domain, label, html_path, timestamp)
│   │   └── deduplicated_manifest.parquet # Post URL/domain/hash dedup + conflict resolution log
│   └── processed/
│       ├── combined_features_v1.parquet  # Verified 55-feature matrix + metadata + splits
│       ├── combined_features_v1.csv      # Portable inspection copy
│       └── quality_report.json           # Missingness, class balance, domain overlap & provenance stats
└── combined_ml/                          # NEW (Phase 2B code — isolated offline pipeline)
    ├── __init__.py
    ├── adapters/                         # Source-specific manifest readers & label normalizers
    │   ├── compphish_adapter.py
    │   └── ariyadasa_adapter.py
    ├── offline_extractor.py              # Reuses feature_extractor + BeautifulSoup html_extractor safely on disk
    ├── quality_checks.py                 # Dedup, label conflicts, missing/invalid HTML, class imbalance checks
    ├── split_manager.py                  # StratifiedGroupKFold (by registrable_domain) + temporal split builder
    └── run_dataset_build.py              # Orchestrator producing processed CSV/Parquet + quality_report.json
```

> [!WARNING]
> **Git & Disk Hygiene:** Add `combined_data/raw/` and large `.parquet` binaries to `.gitignore` so multi-gigabyte raw phishing HTML archives (which contain untrusted third-party HTML/brand assets) are **never committed to GitHub**.

---

## 2. Verified Dataset Acquisition Instructions (Offline / Archive-First)

1. **Primary Source #1 — CompPhish (2024–2025, 15,358 samples, CC BY):**
   - Portal: Mendeley Data — `https://data.mendeley.com/datasets/fmbs4kp9wz` (`DOI: 10.17632/fmbs4kp9wz`).
   - Action: Download the archive ZIP manually or via Mendeley API into `combined_data/raw/compphish/`. Retain citation (*R. Goenka, M. Chawla, N. Tiwari, Data in Brief, 2026*).
   - Contents verified: Raw URLs + `.txt` archived HTML files + metadata.
2. **Primary Source #2 — Ariyadasa et al. Phishing Websites Dataset (2020–2021, ~80K+ indexed samples, CC BY 4.0):**
   - Portal: Mendeley Data — `https://data.mendeley.com/datasets/n96ncsr5g4/1` (`DOI: 10.17632/n96ncsr5g4.1`).
   - Action: Download into `combined_data/raw/ariyadasa_2021/`. Parse `index.sql` in Python using regex/SQLite conversion **strictly as text** (never execute `.sql` blindly on a privileged DB server!) to map `rec_id`, `url`, `website` HTML filename, `result` (`1→0 Phishing, 0→1 Legitimate`), and `created_date`.
3. **Optional Academic Supplement — Phishpedia (~30K phishing HTML + logos):**
   - Portal: `https://github.com/lindsey98/Phishpedia` (academic/non-commercial research only). Use only if commercial redistribution is not required.
4. **Prohibited Actions During Acquisition:**
   - Do **not** scrape live PhishTank/OpenPhish phishing URLs from host OS without an isolated sandboxed VM/container with outbound egress isolation and zero JS execution.
   - Do **not** construct synthetic placeholder HTML samples and mix them into real evaluation splits.

---

## 3. Data-Quality Rules & Leakage Prevention

| Hazard | Detection & Resolution Policy |
| :--- | :--- |
| **Label Inconsistency** | Normalize every adapter immediately into **`0 = Phishing`, `1 = Legitimate`**, storing original label + source in `label_provenance`. |
| **Duplicate URLs** | Normalize URLs (`normalize_url_syntax()` — lowercase scheme/host, drop fragment `#`, standardize default port `:80`/`:443`, keep path/query). Compute canonical URL key; drop exact duplicates keeping the record with valid archived HTML and earliest/most complete metadata. |
| **Conflicting Labels** | If identical normalized URLs or identical `(registrable_domain, path, html_sha256)` appear in both classes (`0` and `1`), **quarantine and drop ALL conflicting copies** and log count in `quality_report.json`. |
| **Duplicate Domains / Template Flooding** | Legitimate crawls and phishing campaigns often generate hundreds of URLs on a single domain (`sites.google.com/...`, `web.app/...`, `github.io/...`). Cap maximum samples per `registrable_domain` (e.g., `max_per_domain = 25` within each class) so one hosting provider cannot dominate model splits. |
| **Train/Test Domain Leakage** | **Mandatory `StratifiedGroupKFold` / `GroupShuffleSplit` grouped by `registrable_domain`.** Every URL from the same `registrable_domain` lands strictly inside EITHER `train` OR `test` (`0%` domain overlap verified by automated assertion!). |
| **Temporal Evaluation Split** | In addition to domain-grouped CV, hold out a **temporal validation set** where Ariyadasa (`2020–2021`) trains and **CompPhish (`2024–2025`)** tests forward-in-time generalization against evolving phishing kits and modern HTML structures. |
| **Missing / Empty / Invalid HTML** | Enforce `MAX_OFFLINE_HTML_BYTES = 5 MB`; treat `0`-byte files, binary/PDF payloads (`%PDF-`, ELF/PE magic bytes), or BeautifulSoup parser failures as `html_status = "missing" | "empty" | "invalid"` with `html_available = 0` and all HTML count features kept as **`NaN`** (never `0`). Audit whether `html_available == 0` correlates spuriously with class label (`0` vs `1`); if strongly imbalanced across classes (`|P(avail|0) - P(avail|1)| > 0.15`), train primary HTML+URL models on verified HTML-present cohorts (`html_available == 1`) plus evaluate robustness under simulated missing-HTML fallback! |
| **Class Imbalance** | Report exact raw class ratio (`count_0 / count_1`). Do **not** oversample/SMOTE before splitting! Apply `class_weight="balanced"` (or `scale_pos_weight`) strictly inside training folds, or stratified downsampling of excess majority-class domains **after** group splitting. |

---

## 4. Proposed Offline Feature Extraction & Preprocessing Pipeline Architecture

```mermaid
flowchart LR
    A["Archived Sources<br/>(CompPhish .txt + Ariyadasa .html + index.sql)"] --> B["Source Adapters<br/>(Normalize Labels: 0=Phish, 1=Legit)"]
    B --> C["Manifest Builder & URL Normalizer<br/>(sample_id, domain, registrable_domain, timestamp)"]
    C --> D["Deduplication & Conflict Quarantine<br/>(Drop URL/Hash Conflicts + Cap Per-Domain)"]
    D --> E["Offline Feature Extractor<br/>(Reuse url11 + BeautifulSoup html_extractor)<br/>No Network · No JS Execution · <=5MB Cap"]
    E --> F["Data Quality Auditor<br/>(quality_report.json: Missingness, Class Ratio, HTML Bias)"]
    F --> G["Leak-Free Splitter<br/>1) Domain-Grouped Stratified 80/20 (registrable_domain)<br/>2) Temporal Holdout (2020-2021 Train -> 2024-2025 Test)"]
    G --> H["Train-Fold-Only Imputation<br/>(NaN-safe for Trees; Train Median Imputer + Indicator for LR/MLP)"]
```

### Offline Pipeline Execution Stages (Phase 2B Blueprint)
1. **Stage 1 — Manifest Ingestion (`adapters/`):** Stream `index.sql` / CompPhish CSV metadata lazily into `manifest.parquet` without reading full HTML blobs into RAM. Map source labels into `{0: Phishing, 1: Legitimate}` and verify paths against path-traversal (`os.path.commonpath`).
2. **Stage 2 — Cleaning & Provenance Deduplication (`quality_checks.py`):** Normalize URLs, compute HTML SHA-256 hashes (where present), resolve URL/hash label conflicts by quarantining ambiguous records, and enforce per-`registrable_domain` sample caps.
3. **Stage 3 — Offline Static Extraction (`offline_extractor.py`):**
   - Extract the `23` deterministic **URL + lexical domain features** (`#1–#20`, `#58–#60`).
   - Open corresponding archived `.html`/`.txt` safely in binary read mode (`<= 5 MB`), reject executable/binary headers, decode (`charset` / `utf-8` `errors="replace"`), pass into refactored pure-HTML helper `extract_html_features(html_text, final_url=url, redirect_chain=None)` to extract the `31` **HTML + content features** (`#33–#54`, `#63–#71`) plus `html_available`.
4. **Stage 4 — Data Quality Audit (`quality_report.json`):** Verify zero label errors (`{0, 1}`), zero invalid URLs, exact `html_available` distribution per class, top domains distribution, and missingness summary.
5. **Stage 5 — Grouped & Temporal Split Export (`split_manager.py`):**
   - Create `train_grouped` / `test_grouped` via `StratifiedGroupKFold(n_splits=5)` grouped by `registrable_domain` (assert `set(train_domains).isdisjoint(test_domains)`).
   - Create `train_temporal` (`<= 2021`) / `test_temporal` (`2024–2025`) when mixing Ariyadasa + CompPhish, ensuring overlapping domains in temporal test are flagged/analyzed transparently.
   - Fit imputers/scalers (if needed for LR/MLP) strictly inside training folds.

---

## 5. Compatibility Plan for Live Inference (`Phase 2C` Preview)

Once a combined model is trained in Phase 2B on this `55`-feature schema:
- **Both paths share the exact same extractor code:** Live Flask scanning (`website_scanner.py` → `html_extractor.py`) already runs BeautifulSoup identically to Stage 3 above.
- **Graceful Degradation:** When a website is SSRF-blocked or inaccessible during live scan (`html_available = 0`), the live inference service can fall back cleanly to the preserved **Phase 1 `url11` Random Forest model** (`best_model.pkl`) OR run a dedicated fallback without fabricating HTML values!
