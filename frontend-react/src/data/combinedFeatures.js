export const COMBINED_FEATURE_CATEGORIES = [
  'URL & Domain',
  'HTML Structure',
  'Page Content',
];

export const COMBINED_FEATURES = [
  // ── 23 URL & Domain Features (used in BOTH Combined 55f & Fallback 23f) ──
  { name: 'url_length', category: 'URL & Domain', inFallback: true, type: 'Integer', description: 'Total character length of the canonical normalized URL.' },
  { name: 'hostname_length', category: 'URL & Domain', inFallback: true, type: 'Integer', description: 'Character length of the normalized ASCII/IDNA hostname.' },
  { name: 'path_length', category: 'URL & Domain', inFallback: true, type: 'Integer', description: 'Character length of the URL path segment.' },
  { name: 'query_length', category: 'URL & Domain', inFallback: true, type: 'Integer', description: 'Character length of the query string portion.' },
  { name: 'is_https', category: 'URL & Domain', inFallback: true, type: 'Binary (0/1)', description: '1 if the canonical scheme is HTTPS, 0 for plain HTTP.' },
  { name: 'has_ip_address', category: 'URL & Domain', inFallback: true, type: 'Binary (0/1)', description: '1 if the hostname is a direct IPv4/IPv6 literal instead of a domain name.' },
  { name: 'is_shortener', category: 'URL & Domain', inFallback: true, type: 'Binary (0/1)', description: '1 if the hostname matches a known URL-shortening service.' },
  { name: 'has_at_symbol', category: 'URL & Domain', inFallback: true, type: 'Binary (0/1)', description: '1 if the raw URL contains an embedded @ symbol.' },
  { name: 'double_slash_redirect', category: 'URL & Domain', inFallback: true, type: 'Binary (0/1)', description: '1 if // appears after the scheme prefix (path-based redirect trick).' },
  { name: 'hyphen_count_host', category: 'URL & Domain', inFallback: true, type: 'Integer', description: 'Number of hyphen (-) characters in the hostname.' },
  { name: 'subdomain_count', category: 'URL & Domain', inFallback: true, type: 'Integer', description: 'Number of DNS labels beyond the registrable domain + TLD.' },
  { name: 'non_standard_port', category: 'URL & Domain', inFallback: true, type: 'Binary (0/1)', description: '1 if an explicit non-default port (other than 80/443) is specified.' },
  { name: 'https_token_in_host', category: 'URL & Domain', inFallback: true, type: 'Binary (0/1)', description: '1 if "https" appears misleadingly inside the hostname text.' },
  { name: 'has_userinfo_anomaly', category: 'URL & Domain', inFallback: true, type: 'Binary (0/1)', description: '1 if explicit URL username/password userinfo precedes the host.' },
  { name: 'dot_count_url', category: 'URL & Domain', inFallback: true, type: 'Integer', description: 'Total count of dot (.) characters across the normalized URL.' },
  { name: 'slash_count_path', category: 'URL & Domain', inFallback: true, type: 'Integer', description: 'Number of slash (/) path delimiters in the URL path.' },
  { name: 'query_param_count', category: 'URL & Domain', inFallback: true, type: 'Integer', description: 'Total query parameter keys parsed from the URL query string.' },
  { name: 'digit_ratio_url', category: 'URL & Domain', inFallback: true, type: 'Ratio (0–1)', description: 'Proportion of numeric digits out of total URL characters.' },
  { name: 'special_char_count_url', category: 'URL & Domain', inFallback: true, type: 'Integer', description: 'Count of special delimiter characters (? = & % _ - ~) in the URL.' },
  { name: 'url_shannon_entropy', category: 'URL & Domain', inFallback: true, type: 'Float (bits/char)', description: 'Shannon character entropy across the normalized URL string.' },
  { name: 'tld_length', category: 'URL & Domain', inFallback: true, type: 'Integer', description: 'Character length of the top-level domain suffix (zero external DNS).' },
  { name: 'domain_digit_ratio', category: 'URL & Domain', inFallback: true, type: 'Ratio (0–1)', description: 'Fraction of characters in the hostname that are numeric digits.' },
  { name: 'domain_shannon_entropy', category: 'URL & Domain', inFallback: true, type: 'Float (bits/char)', description: 'Shannon character entropy of the hostname label.' },

  // ── 23 HTML Structure & Redirect Features (Combined 55f only) ────────────
  { name: 'html_available', category: 'HTML Structure', inFallback: false, type: 'Binary (0/1)', description: 'Indicates whether static webpage HTML was successfully fetched and parsed.' },
  { name: 'total_forms', category: 'HTML Structure', inFallback: false, type: 'Integer', description: 'Count of HTML <form> elements parsed cleanly without JS execution.' },
  { name: 'password_fields', category: 'HTML Structure', inFallback: false, type: 'Integer', description: 'Count of <input type="password"> credential fields.' },
  { name: 'email_fields', category: 'HTML Structure', inFallback: false, type: 'Integer', description: 'Count of <input type="email"> fields or email-named inputs.' },
  { name: 'hidden_fields', category: 'HTML Structure', inFallback: false, type: 'Integer', description: 'Count of <input type="hidden"> form fields.' },
  { name: 'external_form_actions', category: 'HTML Structure', inFallback: false, type: 'Integer', description: 'Forms submitting to a different registrable domain than the inspected URL.' },
  { name: 'empty_form_actions', category: 'HTML Structure', inFallback: false, type: 'Integer', description: 'Forms with empty, #, or javascript: action attributes.' },
  { name: 'suspicious_form_actions', category: 'HTML Structure', inFallback: false, type: 'Integer', description: 'Forms with mailto: or suspicious data/script URI actions.' },
  { name: 'total_iframes', category: 'HTML Structure', inFallback: false, type: 'Integer', description: 'Total <iframe> elements embedded in the page.' },
  { name: 'external_iframes', category: 'HTML Structure', inFallback: false, type: 'Integer', description: 'Iframes sourcing content from external domains.' },
  { name: 'suspicious_iframes', category: 'HTML Structure', inFallback: false, type: 'Integer', description: 'Zero-dimension or CSS-hidden <iframe> elements.' },
  { name: 'total_links', category: 'HTML Structure', inFallback: false, type: 'Integer', description: 'Total anchor <a href="..."> elements extracted from static HTML.' },
  { name: 'external_links', category: 'HTML Structure', inFallback: false, type: 'Integer', description: 'Hyperlinks targeting domains outside the page registrable domain.' },
  { name: 'empty_links', category: 'HTML Structure', inFallback: false, type: 'Integer', description: 'Hyperlinks using #, javascript:void(0), or empty targets.' },
  { name: 'external_link_ratio', category: 'HTML Structure', inFallback: false, type: 'Ratio (0–1)', description: 'Ratio of external hyperlinks to total hyperlinks.' },
  { name: 'empty_link_ratio', category: 'HTML Structure', inFallback: false, type: 'Ratio (0–1)', description: 'Ratio of empty/placeholder hyperlinks to total hyperlinks.' },
  { name: 'total_scripts', category: 'HTML Structure', inFallback: false, type: 'Integer', description: 'Total <script> elements present in the HTML document.' },
  { name: 'external_scripts', category: 'HTML Structure', inFallback: false, type: 'Integer', description: 'External <script src="..."> elements loaded from outside hosts.' },
  { name: 'inline_scripts', category: 'HTML Structure', inFallback: false, type: 'Integer', description: 'Inline <script> blocks without a src attribute.' },
  { name: 'unrelated_domain_scripts', category: 'HTML Structure', inFallback: false, type: 'Integer', description: 'External scripts hosted on non-matching domains.' },
  { name: 'hidden_elements', category: 'HTML Structure', inFallback: false, type: 'Integer', description: 'HTML elements styled with display:none, visibility:hidden, or hidden attribute.' },
  { name: 'external_resources', category: 'HTML Structure', inFallback: false, type: 'Integer', description: 'External media/stylesheet resources referenced on third-party domains.' },
  { name: 'meta_refresh_redirect', category: 'HTML Structure', inFallback: false, type: 'Binary (0/1)', description: '1 if an HTML <meta http-equiv="refresh"> tag triggers redirect.' },

  // ── 9 Webpage Content Features (Combined 55f only) ───────────────────────
  { name: 'has_page_title', category: 'Page Content', inFallback: false, type: 'Binary (0/1)', description: '1 if a non-empty <title> element is present.' },
  { name: 'title_length', category: 'Page Content', inFallback: false, type: 'Integer', description: 'Character length of the extracted HTML <title>.' },
  { name: 'domain_token_in_title', category: 'Page Content', inFallback: false, type: 'Binary (0/1)', description: '1 if the registrable domain label appears within the page <title>.' },
  { name: 'suspicious_keywords_title', category: 'Page Content', inFallback: false, type: 'Integer', description: 'Count of credential/urgency terms (login, verify, bank, urgent, etc.) in <title>.' },
  { name: 'suspicious_keywords_body', category: 'Page Content', inFallback: false, type: 'Integer', description: 'Count of credential/urgency terms detected in visible page text.' },
  { name: 'has_meta_description', category: 'Page Content', inFallback: false, type: 'Binary (0/1)', description: '1 if a non-empty <meta name="description"> tag exists.' },
  { name: 'visible_text_length', category: 'Page Content', inFallback: false, type: 'Integer', description: 'Character count of cleaned visible text (excluding <script>/<style>).' },
  { name: 'button_count', category: 'Page Content', inFallback: false, type: 'Integer', description: 'Count of <button> and button/submit <input> elements.' },
  { name: 'image_count', category: 'Page Content', inFallback: false, type: 'Integer', description: 'Count of <img> tags present in static HTML.' },
];

export const COMBINED_FEATURE_CATEGORY_MAP = Object.fromEntries(
  COMBINED_FEATURES.map((f) => [f.name, f.category])
);
