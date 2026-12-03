# PhishGuard AI — Dataset Documentation

## 1. Combined Production Dataset (`combined_features_v2`)

### 1.1 Data Sources Ingested
PhishGuard AI's Phase 3B (55-feature) and Phase 3D (23-feature) LightGBM models were trained and evaluated on a deduplicated dataset integrating two paired URL+HTML phishing corpora (`combined_data/reports/combined_quality_report.json`):

| Source Dataset | Raw Discovered | Phishing (`0`) | Legitimate (`1`) | Paired HTML Files | Per-Sample Timestamps |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **CompPhish v4** (`compphish_manifest.parquet`) | `15,358` | `7,204` | `8,154` | `15,358` | Source-level normalized |
| **Ariyadasa 2021** (`index.sql`) | `80,000` | `30,000` | `50,000` | `80,000` | `80,000` valid timestamps |
| **Combined Raw Total** | **`95,358`** | `37,204` | `58,154` | **`95,358`** | Full coverage |

### 1.2 Deduplication, Conflict Resolution & Quarantine
To prevent data leakage and near-duplicate memorization, `32,382` records were quarantined into `combined_data/quarantine/`:
- `duplicate_html_sha256`: `19,451` (`17,532` Ariyadasa, `1,919` CompPhish)
- `domain_cap_exceeded_max_25`: `11,509` (capped at max 25 URLs per registrable domain)
- `duplicate_canonical_url`: `880`
- `conflicting_html_label`: `492`
- `invalid_url`: `46`
- `conflicting_url_label`: `4`

### 1.3 Clean Combined Dataset Statistics & Domain-Grouped Splits
- **Total Clean Retained Samples**: **`62,976`** across **`40,641`** unique registrable domains (`0` HTML or URL extraction exceptions)
  - **Phishing (`label = 0`)**: **`14,517`** (`23.05%`)
  - **Legitimate (`label = 1`)**: **`48,459`** (`76.95%`, imbalance ratio `3.34 : 1`)
  - **HTML Available (`html_available = 1`)**: `62,951` (`99.96%`); unavailable (`NaN` before train median imputation): `25` (`0.04%`)
  - **By Source**: Ariyadasa Clean = `52,583` (`11,786` phish / `40,797` legit, `33,934` domains); CompPhish Clean = `10,393` (`2,731` phish / `7,662` legit, `8,671` domains)
- **Strict Domain-Disjoint Splits (`0` overlapping domains across Train / Val / Test)**:
  - **Training (`train_split.parquet`)**: **`44,076`** rows (`~70%`: `10,159` phishing / `33,917` legitimate)
  - **Validation (`val_split.parquet`)**: **`9,455`** rows (`~15%`: `2,182` phishing / `7,273` legitimate)
  - **Held-Out Test (`test_split.parquet`)**: **`9,445`** rows (`~15%`: `2,176` phishing / `7,269` legitimate)

### 1.4 Known Dataset Bias & Distribution Shift
1. **Source Length & Root-Path Skew**: In clean CompPhish, `87.99%` of legitimate URLs are root homepage paths (`median url_length = 24`), whereas Ariyadasa legitimate URLs have `84.27%` interior paths (`median url_length = 52`). Combining Ariyadasa (`52,583` rows) mitigated CompPhish's original root-path artifact, though cross-source transfer evaluations still reveal measurable distribution shift across collections.
2. **High HTML Coverage Bias**: Because `99.96%` of clean training rows have static HTML present, a single 55-feature model cannot learn realistic fallback behavior for missing HTML via imputation alone—justifying the dedicated Phase 3D 23-feature fallback model.

---

## 2. Production Feature Schema (`55` Combined / `23` Fallback)

### 2.1 URL & Domain Lexical Features (`23` features — `url_domain_23`, Zero External Network Calls)
`url_length`, `hostname_length`, `path_length`, `query_length`, `is_https`, `has_ip_address`, `is_shortener`, `has_at_symbol`, `double_slash_redirect`, `hyphen_count_host`, `subdomain_count`, `non_standard_port`, `https_token_in_host`, `has_userinfo_anomaly`, `dot_count_url`, `slash_count_path`, `query_param_count`, `digit_ratio_url`, `special_char_count_url`, `url_shannon_entropy`, `tld_length`, `domain_digit_ratio`, `domain_shannon_entropy`.

### 2.2 HTML Structure & Redirect Features (`23` features — Combined `55f` only)
`html_available`, `total_forms`, `password_fields`, `email_fields`, `hidden_fields`, `external_form_actions`, `empty_form_actions`, `suspicious_form_actions`, `total_iframes`, `external_iframes`, `suspicious_iframes`, `total_links`, `external_links`, `empty_links`, `external_link_ratio`, `empty_link_ratio`, `total_scripts`, `external_scripts`, `inline_scripts`, `unrelated_domain_scripts`, `hidden_elements`, `external_resources`, `meta_refresh_redirect`.

### 2.3 Webpage Content & Text Features (`9` features — Combined `55f` only)
`has_page_title`, `title_length`, `domain_token_in_title`, `suspicious_keywords_title`, `suspicious_keywords_body`, `has_meta_description`, `visible_text_length`, `button_count`, `image_count`.

---

## 3. Preserved Legacy UCI Dataset (`dataset/phishing.csv`)
Retained strictly untouched for legacy benchmark reference (`GET /models` & `/dashboard`) and instant rollback (`PHISHGUARD_PIPELINE_MODE=url11`):
- **Samples**: `11,055` total (`8,844` train / `2,211` test via random 80/20 split, NOT domain-grouped).
- **Schema**: `11` URL-extractable ternary integer flags (`-1` Phishing, `0` Suspicious, `1` Legitimate) selected from the 30-column UCI schema (`having_IP_Address`, `URL_Length`, `Shortining_Service`, `having_At_Symbol`, `double_slash_redirecting`, `Prefix_Suffix`, `having_Sub_Domain`, `SSLfinal_State`, `port`, `HTTPS_token`, `Abnormal_URL`).
- **Non-Comparability**: Legacy UCI metrics cannot be directly compared to the `62,976`-sample domain-disjoint Phase 3B/3D metrics.
