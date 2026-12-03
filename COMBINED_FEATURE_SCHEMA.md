# Phase 2A — Combined URL + HTML + Content Feature Schema

This specification defines the canonical schema for PhishGuard AI's next-generation phishing dataset (`combined_phishing_v1`). All features are designed to align **offline training extraction** (`BeautifulSoup` on archived HTML) with **online inference extraction** (`website_scanner.py` + `html_extractor.py`) so zero training/inference mismatch occurs.

---

## 1. Internal Label & Provenance Convention

> [!IMPORTANT]
> The combined dataset standardizes on **PhishGuard AI's internal binary convention**:
> - **`0` = Phishing**
> - **`1` = Legitimate**
>
> Note that the legacy UCI dataset (`dataset/phishing.csv`) encoded `-1 = Phishing, 1 = Legitimate` (and `Ariyadasa index.sql` uses `1 = Phishing, 0 = Legitimate`). All source adapters in Phase 2B **must** explicitly normalize labels into `{0: Phishing, 1: Legitimate}` at ingestion time and record the original mapping in `label_provenance`.

### Record Metadata Columns (Mandatory — Excluded from Model `X` Matrix)

| Column Name | Data Type | Requirement & Validation Rule | Leakage / Governance Purpose |
| :--- | :--- | :--- | :--- |
| `sample_id` | `string` | Deterministic SHA-256 prefix (`sha256(source + normalized_url + timestamp)[:16]`) | Deduplication & exact lineage tracing |
| `url` | `string` | Validated/normalized `http://` or `https://` URL | Input to URL feature extractor; excluded from `X` |
| `domain` | `string` | Lowercased URL hostname (`parsed.hostname`) | Exact host inspection |
| `registrable_domain` | `string` | eTLD+1 root domain (`_registrable_domain(domain)`) | **Grouping key for `StratifiedGroupKFold` / `GroupShuffleSplit`** |
| `collection_timestamp` | `string` (`ISO-8601 UTC` or `NULL`) | Original capture date when published (`created_date`, dataset collection window) | Enables chronological / out-of-time generalization split |
| `source_dataset` | `string` | e.g., `compphish`, `ariyadasa_2021`, `phishpedia` | Prevents cross-dataset formatting artifacts from leaking labels |
| `label` | `int` | Strictly `0` (Phishing) or `1` (Legitimate) | Training target (`y`) |
| `label_provenance` | `string` | Source feed + verification method (e.g., `phishtank_verified`, `google_index_2021`) | Audit trail for conflicting labels |
| `html_status` | `string` | `available` \| `missing` \| `invalid` \| `empty` | Distinguishes missing HTML from genuine zero HTML element counts |

---

## 2. Combined ML Feature Schema (`X` Matrix Candidates)

### A. URL Features (Deterministic from URL String — Always Available)

Every URL feature builds directly on `ml_training/feature_extractor.py` without external dependencies. Continuous counts supplement legacy binary flags so tree and boosting models achieve finer thresholds without relying on retired UCI cutoffs alone.

| # | Feature Name | Data Type | Extraction Method | Missing-Value Handling | Suitable for ML Training? |
| :-: | :--- | :--- | :--- | :--- | :---: |
| 1 | `url_length` | `int` | `len(normalized_url)` | Required (`>0`); reject invalid URLs | **Yes** |
| 2 | `hostname_length` | `int` | `len(hostname)` | Required (`>0`); reject invalid URLs | **Yes** |
| 3 | `path_length` | `int` | `len(parsed.path or "")` | `0` if empty path (exact true length) | **Yes** |
| 4 | `query_length` | `int` | `len(parsed.query or "")` | `0` if no query string | **Yes** |
| 5 | `is_https` | `int` (`0/1`) | `1` if `scheme == "https"` else `0` (replaces UCI `SSLfinal_State` URL scheme bit) | Non-null (`0`/`1`) | **Yes** |
| 6 | `has_ip_address` | `int` (`0/1`) | `_is_ip_host(hostname)` (IPv4, IPv6, hex, decimal, octal IP) | Non-null (`0`/`1`) | **Yes** |
| 7 | `is_shortener` | `int` (`0/1`) | `bare_host in SHORTENER_DOMAINS` (expanded registry) | Non-null (`0`/`1`) | **Yes** |
| 8 | `has_at_symbol` | `int` (`0/1`) | `1` if `"@"` in URL else `0` | Non-null (`0`/`1`) | **Yes** |
| 9 | `double_slash_redirect` | `int` (`0/1`) | `1` if `url.rfind("//") > proto_offset` else `0` | Non-null (`0`/`1`) | **Yes** |
| 10 | `hyphen_count_host` | `int` | `hostname.count("-")` (generalizes UCI `Prefix_Suffix` without `0`-variance cliff) | `0` if absent | **Yes** |
| 11 | `subdomain_count` | `int` | `max(0, bare_host.count(".") - 1)` when not IP; `-1`? Use `0` for root + rely on `has_ip_address` (`0` = no subdomains, exact count for domain) | `0` if raw IP (`has_ip_address=1` disambiguates) | **Yes** |
| 12 | `non_standard_port` | `int` (`0/1`) | `1` if explicit port outside `{80, 443}` else `0` | Non-null (`0`/`1`) | **Yes** |
| 13 | `https_token_in_host` | `int` (`0/1`) | `1` if `"http"` or `"https"` in `hostname` else `0` | Non-null (`0`/`1`) | **Yes** |
| 14 | `has_userinfo_anomaly` | `int` (`0/1`) | `1` if `has_ip_address` or `username`/`password` in URL else `0` | Non-null (`0`/`1`) | **Yes** |
| 15 | `dot_count_url` | `int` | `normalized_url.count(".")` | Exact count (`>=0`) | **Yes** |
| 16 | `slash_count_path` | `int` | `(parsed.path or "").count("/")` | Exact count (`>=0`) | **Yes** |
| 17 | `query_param_count` | `int` | `len(parse_qs(parsed.query))` | `0` if empty query | **Yes** |
| 18 | `digit_ratio_url` | `float` | `sum(c.isdigit() for c in url) / max(1, len(url))` | `0.0` bounded `[0, 1]` | **Yes** |
| 19 | `special_char_count_url` | `int` | Count of `['?', '=', '&', '%', '_', '-', '~']` in URL | Exact count (`>=0`) | **Yes** |
| 20 | `url_shannon_entropy` | `float` | Character Shannon entropy \(H(url)\) over URL characters | Non-null (`>=0.0`) | **Yes** |
| 21–31 | `uci_url11_*` *(optional parity subset)* | `int` (`-1/0/1`) | Exact `extract_features_from_url(url)` `11` features | Exact UCI mapping | **Optional** (exclude when training alongside #1–#20 to prevent multicollinearity in LR/MLP; useful for ablation vs. `url11`) |

---

### B. HTML Features (Deterministic Offline `BeautifulSoup` Parsing via `html_extractor.py`)

> [!CAUTION]
> **Critical Missingness Rule:** Never fill missing/unextracted HTML records with `0` silently—a genuine empty page with `0` forms is structurally different from a page whose HTML download failed. Every row carries `html_available` (`1` = parsed successfully, `0` = missing/invalid), and missing HTML count fields remain **`NaN`** (handled natively by XGBoost/LightGBM, or imputed using **training-fold medians** inside scikit-learn `Pipeline` / `SimpleImputer(add_indicator=False)` paired with explicit `html_available`).

| # | Feature Name | Data Type | Extraction Method | Missing-Value Handling | Suitable for ML Training? |
| :-: | :--- | :--- | :--- | :--- | :---: |
| 32 | `html_available` | `int` (`0/1`) | `1` if `html_status == "available"` and parsed without error else `0` | Always `0` or `1` | **Yes** |
| 33 | `total_forms` | `float` (nullable int) | `len(soup.find_all("form"))` | `NaN` when `html_available == 0` | **Yes** |
| 34 | `password_fields` | `float` (nullable int) | Count of `<input type="password">` | `NaN` when `html_available == 0` | **Yes** |
| 35 | `email_fields` | `float` (nullable int) | Count of `<input type="email">` | `NaN` when `html_available == 0` | **Yes** |
| 36 | `hidden_fields` | `float` (nullable int) | Count of `<input type="hidden">` | `NaN` when `html_available == 0` | **Yes** |
| 37 | `external_form_actions` | `float` (nullable int) | `<form>` actions resolving off `registrable_domain` | `NaN` when `html_available == 0` | **Yes** |
| 38 | `empty_form_actions` | `float` (nullable int) | `<form>` with missing, `""`, or `#` action | `NaN` when `html_available == 0` | **Yes** |
| 39 | `suspicious_form_actions` | `float` (nullable int) | External, HTTPS→HTTP downgrade with password, `mailto:`, `javascript:`, `about:blank` | `NaN` when `html_available == 0` | **Yes** |
| 40 | `total_iframes` | `float` (nullable int) | `len(soup.find_all("iframe"))` | `NaN` when `html_available == 0` | **Yes** |
| 41 | `external_iframes` | `float` (nullable int) | `<iframe>` `src` pointing off-site | `NaN` when `html_available == 0` | **Yes** |
| 42 | `suspicious_iframes` | `float` (nullable int) | `<iframe>` zero-size, hidden CSS, or `about:blank`/`javascript:` | `NaN` when `html_available == 0` | **Yes** |
| 43 | `total_links` | `float` (nullable int) | `len(soup.find_all("a"))` | `NaN` when `html_available == 0` | **Yes** |
| 44 | `external_links` | `float` (nullable int) | `<a>` links resolving off `registrable_domain` | `NaN` when `html_available == 0` | **Yes** |
| 45 | `empty_links` | `float` (nullable int) | `<a>` with missing, `""`, or `#` href | `NaN` when `html_available == 0` | **Yes** |
| 46 | `external_link_ratio` | `float` (`0..1`) | `external_links / total_links` (`0.0` if `total_links == 0` when HTML parsed) | `NaN` when `html_available == 0` | **Yes** |
| 47 | `empty_link_ratio` | `float` (`0..1`) | `empty_links / total_links` (`0.0` if `total_links == 0` when HTML parsed) | `NaN` when `html_available == 0` | **Yes** |
| 48 | `total_scripts` | `float` (nullable int) | `len(soup.find_all("script"))` | `NaN` when `html_available == 0` | **Yes** |
| 49 | `external_scripts` | `float` (nullable int) | `<script src="...">` count | `NaN` when `html_available == 0` | **Yes** |
| 50 | `inline_scripts` | `float` (nullable int) | `<script>` without `src` | `NaN` when `html_available == 0` | **Yes** |
| 51 | `unrelated_domain_scripts` | `float` (nullable int) | External scripts from different `registrable_domain` | `NaN` when `html_available == 0` | **Yes** |
| 52 | `hidden_elements` | `float` (nullable int) | `[hidden]`, `input[type=hidden]`, CSS `display:none`/`visibility:hidden`/`opacity:0` | `NaN` when `html_available == 0` | **Yes** |
| 53 | `external_resources` | `float` (nullable int) | External `<img>`, `<link>`, `<script>`, `<iframe>`, media sources | `NaN` when `html_available == 0` | **Yes** |
| 54 | `meta_refresh_redirect` | `float` (`0/1`) | `1` if `<meta http-equiv="refresh">` present else `0` | `NaN` when `html_available == 0` | **Yes** |

---

### C. Redirect Features (HTTP Chain vs. Static Archive Availability)

| # | Feature Name | Data Type | Extraction Method | Missing-Value Handling | Suitable for ML Training? |
| :-: | :--- | :--- | :--- | :--- | :---: |
| 55 | `redirect_count` | `float` (nullable int) | Number of HTTP `301/302/303/307/308` hops in crawl log | `NaN` if archive lacks HTTP trace | **Conditional** *(exclude unless ALL sources preserve HTTP redirect traces, otherwise missingness pattern leaks `source_dataset`!)* |
| 56 | `cross_domain_redirect` | `float` (`0/1`) | `1` if any hop crosses `registrable_domain` | `NaN` if archive lacks HTTP trace | **Conditional** *(same provenance leakage rule)* |
| 57 | `final_domain_differs` | `float` (`0/1`) | `1` if `registrable_domain(final_url) != registrable_domain(submitted_url)` | `NaN` if `final_url` unrecorded | **Conditional** *(same provenance leakage rule)* |

---

### D. Domain Intelligence Features

| # | Feature Name | Data Type | Extraction Method | Missing-Value Handling | Suitable for ML Training? |
| :-: | :--- | :--- | :--- | :--- | :---: |
| 58 | `tld_length` | `int` | Length of public/last domain label (e.g. `com` → `3`) | `0` if raw IP host (`has_ip_address=1`) | **Yes** |
| 59 | `domain_digit_ratio` | `float` | Digits in hostname / `hostname_length` | `0.0` bounded `[0, 1]` | **Yes** |
| 60 | `domain_shannon_entropy` | `float` | Character entropy of `hostname` | Non-null (`>=0.0`) | **Yes** |
| 61 | `domain_age_days` | `float` | Days between historical `whois_created_date` and **`collection_timestamp`** | `NaN` when unavailable | **Conditional (Archive-Only Timestamped WHOIS)** — **NEVER** query live WHOIS on historical URLs (causes severe temporal leakage & dead-domain bias) |
| 62 | `domain_reg_length_days` | `float` | Days between `collection_timestamp` and historical `whois_expiry_date` | `NaN` when unavailable | **Conditional** *(same historical constraint)* |
| — | *Google PageRank / Alexa Rank* | — | Discontinued external APIs | Excluded | **No** (excluded permanently due to retirement and distribution drift) |

---

### E. Website Content Features (Static Text & Metadata — Zero JS Execution)

| # | Feature Name | Data Type | Extraction Method | Missing-Value Handling | Suitable for ML Training? |
| :-: | :--- | :--- | :--- | :--- | :---: |
| 63 | `has_page_title` | `float` (`0/1`) | `1` if non-empty `<title>` exists else `0` | `NaN` when `html_available == 0` | **Yes** |
| 64 | `title_length` | `float` (nullable int) | `len(page_title)` (`0` if missing title on parsed HTML) | `NaN` when `html_available == 0` | **Yes** |
| 65 | `domain_token_in_title` | `float` (`0/1`) | `1` if primary domain label (`google`, `github`) appears case-insensitively in `<title>` | `NaN` when `html_available == 0` | **Yes** |
| 66 | `suspicious_keywords_title` | `float` (nullable int) | Count of fixed lexicon tokens in `<title>`: `{"login","signin","verify","update","secure","account","password","confirm","suspend","wallet","billing"}` | `NaN` when `html_available == 0` | **Yes** |
| 67 | `suspicious_keywords_body` | `float` (nullable int) | Bounded keyword occurrences across visible parsed text (`soup.get_text(" ")`, script/style stripped) | `NaN` when `html_available == 0` | **Yes** |
| 68 | `has_meta_description` | `float` (`0/1`) | `1` if `<meta name="description" content="...">` non-empty else `0` | `NaN` when `html_available == 0` | **Yes** |
| 69 | `visible_text_length` | `float` (nullable int) | Character length of visible body text (tags, scripts, styles stripped) | `NaN` when `html_available == 0` | **Yes** |
| 70 | `button_count` | `float` (nullable int) | Count of `<button>` + `<input type="submit\|button\|reset">` | `NaN` when `html_available == 0` | **Yes** |
| 71 | `image_count` | `float` (nullable int) | Count of `<img>` tags | `NaN` when `html_available == 0` | **Yes** |
| — | *Raw `<title>` / raw HTML text blobs* | `string` | Raw text preserved in metadata/staging only, NOT as direct tabular IDs | Excluded from tabular `X` | **No** *(raw strings excluded from Phase 2B tabular classifier to avoid memorizing website names; numerical counts/matches above generalize safely)* |

---

## 3. Summary of Feature Count & Pipeline Guarantees

- **Guaranteed Always-Extractable Features (No external APIs, identical train & live inference paths):**
  - `20` continuous/binary **URL Features** (`#1`–`#20`) + `3` lexical **Domain Features** (`#58`–`#60`) = **`23` URL/Domain features**
  - `1` HTML status flag (`#32`) + `22` **HTML DOM Features** (`#33`–`#54`) + `9` **Content Features** (`#63`–`#71`) = **`32` HTML/Content features**
  - **Total Unified Core ML Schema:** **`55` deterministic features** extractable **identically** by both the offline archive processor and the live Flask `/analyze-website` pipeline!
- **Conditional Features (Redirect `#55`–`#57`, Historical WHOIS `#61`–`#62`):** Kept strictly optional/ablation-only until all chosen dataset splits guarantee uniform timestamped collection.
