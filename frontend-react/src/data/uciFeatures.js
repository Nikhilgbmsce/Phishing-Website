/**
 * Complete catalog of all 30 UCI Phishing Websites dataset features.
 * Exact spellings match `ml_training/data_loader.py` FEATURE_NAMES.
 */

export const FEATURE_CATEGORIES = [
  'Address bar-based features',
  'Domain-based features',
  'HTML and JavaScript-based features',
  'Additional website and reputation-based features',
];

export const UCI_FEATURES = [
  // 1. Address bar-based features (9)
  {
    name: 'having_IP_Address',
    category: 'Address bar-based features',
    urlExtractable: true,
    externalRequirement: 'None (extracted directly from URL hostname)',
    description:
      'Checks whether the hostname is a raw IPv4, IPv6, or hex-encoded IP address instead of a domain name.',
    meaningNeg1: 'Hostname is an IP address (phishing indicator).',
    meaningZero: 'Not used in UCI dataset for this feature.',
    meaningPos1: 'Hostname is a standard domain name.',
  },
  {
    name: 'URL_Length',
    category: 'Address bar-based features',
    urlExtractable: true,
    externalRequirement: 'None (extracted directly from URL character length)',
    description:
      'Measures total URL character length, as phishing URLs frequently pad paths or query strings to hide the true host.',
    meaningNeg1: 'URL length > 75 characters.',
    meaningZero: 'URL length between 54 and 75 characters.',
    meaningPos1: 'URL length < 54 characters.',
  },
  {
    name: 'Shortining_Service',
    category: 'Address bar-based features',
    urlExtractable: true,
    externalRequirement: 'None (checked against known URL shortener domains)',
    description:
      'Detects whether the URL uses a link shortener (such as bit.ly or tinyurl.com) that masks the final destination.',
    meaningNeg1: 'Host matches a known URL shortening service.',
    meaningZero: 'Not used in UCI dataset for this feature.',
    meaningPos1: 'Direct destination domain (not a shortener).',
  },
  {
    name: 'having_At_Symbol',
    category: 'Address bar-based features',
    urlExtractable: true,
    externalRequirement: 'None (extracted directly from URL string)',
    description:
      'Checks for the "@" character in the URL, which browsers interpret as userinfo before the real host.',
    meaningNeg1: 'URL contains "@" symbol.',
    meaningZero: 'Not used in UCI dataset for this feature.',
    meaningPos1: 'URL does not contain "@" symbol.',
  },
  {
    name: 'double_slash_redirecting',
    category: 'Address bar-based features',
    urlExtractable: true,
    externalRequirement: 'None (extracted from URL path position)',
    description:
      'Detects an extra "//" sequence after the protocol prefix, commonly used to redirect victims.',
    meaningNeg1: '"//" appears after the protocol prefix.',
    meaningZero: 'Not used in UCI dataset for this feature.',
    meaningPos1: 'No unexpected "//" redirection in URL path.',
  },
  {
    name: 'Prefix_Suffix',
    category: 'Address bar-based features',
    urlExtractable: true,
    externalRequirement: 'None (extracted from URL hostname)',
    description:
      'Checks whether the domain name contains hyphens ("-"), often used to impersonate legitimate brands.',
    meaningNeg1: 'Domain includes "-" prefix/suffix separator.',
    meaningZero: 'Not used in UCI dataset for this feature.',
    meaningPos1: 'Domain does not contain "-".',
  },
  {
    name: 'having_Sub_Domain',
    category: 'Address bar-based features',
    urlExtractable: true,
    externalRequirement: 'None (computed from domain label dots)',
    description:
      'Counts subdomain levels (excluding leading www.) to spot deeply nested lookalike hostnames.',
    meaningNeg1: '3 or more domain dots (multi-level subdomains).',
    meaningZero: '2 domain dots (single extra subdomain).',
    meaningPos1: '1 domain dot (standard root domain).',
  },
  {
    name: 'port',
    category: 'Address bar-based features',
    urlExtractable: true,
    externalRequirement: 'None (parsed from URL port field)',
    description:
      'Inspects whether the URL explicitly specifies a non-standard port outside standard HTTP (80) or HTTPS (443).',
    meaningNeg1: 'Explicit non-standard port specified.',
    meaningZero: 'Not used in UCI dataset for this feature.',
    meaningPos1: 'Default or standard web port (80/443).',
  },
  {
    name: 'HTTPS_token',
    category: 'Address bar-based features',
    urlExtractable: true,
    externalRequirement: 'None (inspected within URL hostname)',
    description:
      'Checks whether deceptive tokens like "http" or "https" are embedded inside the domain name itself.',
    meaningNeg1: '"http" or "https" token appears inside the hostname.',
    meaningZero: 'Not used in UCI dataset for this feature.',
    meaningPos1: 'No protocol token embedded inside the hostname.',
  },

  // 2. Domain-based features (5)
  {
    name: 'SSLfinal_State',
    category: 'Domain-based features',
    urlExtractable: true,
    externalRequirement: 'URL scheme extracted directly; live TLS issuer/age optional external check',
    description:
      'Evaluates HTTPS usage and certificate trustworthiness. In URL-only mode, reflects http (-1) vs https (1).',
    meaningNeg1: 'No HTTPS (plain HTTP) or untrusted certificate.',
    meaningZero: 'HTTPS with untrusted/short-lived certificate.',
    meaningPos1: 'HTTPS connection with valid certificate.',
  },
  {
    name: 'Abnormal_URL',
    category: 'Domain-based features',
    urlExtractable: true,
    externalRequirement: 'Structural IP/userinfo check from URL; WHOIS identity check is external',
    description:
      'Flags structurally abnormal hostnames (such as IP hosts or credentialed URLs) or WHOIS host mismatches.',
    meaningNeg1: 'Abnormal hostname structure or WHOIS mismatch.',
    meaningZero: 'Not used in UCI dataset for this feature.',
    meaningPos1: 'Structurally normal hostname.',
  },
  {
    name: 'Domain_registeration_length',
    category: 'Domain-based features',
    urlExtractable: false,
    externalRequirement: 'WHOIS domain expiration lookup required',
    description:
      'Measures how long the domain is registered for, since disposable phishing domains are typically registered for 1 year or less.',
    meaningNeg1: 'Domain expires in <= 1 year.',
    meaningZero: 'Not used in UCI dataset for this feature.',
    meaningPos1: 'Domain registered for > 1 year.',
  },
  {
    name: 'age_of_domain',
    category: 'Domain-based features',
    urlExtractable: false,
    externalRequirement: 'WHOIS domain creation date lookup required',
    description:
      'Checks how long the domain has existed; phishing sites tend to operate on newly registered domains.',
    meaningNeg1: 'Domain age < 6 months.',
    meaningZero: 'Not used in UCI dataset for this feature.',
    meaningPos1: 'Domain age >= 6 months.',
  },
  {
    name: 'DNSRecord',
    category: 'Domain-based features',
    urlExtractable: false,
    externalRequirement: 'Live DNS A/MX/NS record query required',
    description:
      'Verifies whether an active, valid DNS record exists for the hostname.',
    meaningNeg1: 'No DNS record found for domain.',
    meaningZero: 'Not used in UCI dataset for this feature.',
    meaningPos1: 'Valid DNS record exists.',
  },

  // 3. HTML and JavaScript-based features (11)
  {
    name: 'Favicon',
    category: 'HTML and JavaScript-based features',
    urlExtractable: false,
    externalRequirement: 'Live webpage HTML fetch & DOM inspection required',
    description:
      'Checks if the page favicon is loaded from an external domain rather than the site own origin.',
    meaningNeg1: 'Favicon loaded from external domain.',
    meaningZero: 'Not used in UCI dataset for this feature.',
    meaningPos1: 'Favicon served from same domain.',
  },
  {
    name: 'Request_URL',
    category: 'HTML and JavaScript-based features',
    urlExtractable: false,
    externalRequirement: 'Live webpage HTML fetch & external media URL ratio required',
    description:
      'Calculates the percentage of images, videos, and scripts loaded from external third-party domains.',
    meaningNeg1: '>= 61% of page assets loaded from external domains.',
    meaningZero: '22% to 61% external assets (suspicious).',
    meaningPos1: '< 22% external assets.',
  },
  {
    name: 'URL_of_Anchor',
    category: 'HTML and JavaScript-based features',
    urlExtractable: false,
    externalRequirement: 'Live webpage HTML DOM <a> tag inspection required',
    description:
      'Measures how many anchor links point to external domains or void targets (#, javascript:void).',
    meaningNeg1: '> 67% unsafe or external anchor links.',
    meaningZero: '31% to 67% unsafe or external anchor links.',
    meaningPos1: '< 31% unsafe or external anchor links.',
  },
  {
    name: 'Links_in_tags',
    category: 'HTML and JavaScript-based features',
    urlExtractable: false,
    externalRequirement: 'Live webpage HTML <meta>, <script>, and <link> inspection required',
    description:
      'Checks the ratio of external domain URLs embedded inside meta, script, and link tags.',
    meaningNeg1: '> 81% links in tags point externally.',
    meaningZero: '17% to 81% links in tags point externally.',
    meaningPos1: '< 17% links in tags point externally.',
  },
  {
    name: 'SFH',
    category: 'HTML and JavaScript-based features',
    urlExtractable: false,
    externalRequirement: 'Live webpage HTML <form action> inspection required',
    description:
      'Server Form Handler checks if login or credential forms submit to "about:blank", empty strings, or external domains.',
    meaningNeg1: 'Form action is empty or "about:blank".',
    meaningZero: 'Form submits to a different external domain.',
    meaningPos1: 'Form submits to the same domain.',
  },
  {
    name: 'Submitting_to_email',
    category: 'HTML and JavaScript-based features',
    urlExtractable: false,
    externalRequirement: 'Live webpage HTML/JS form handler inspection required',
    description:
      'Detects whether form submissions use mailto: or client-side email forwarding instead of a secure backend.',
    meaningNeg1: 'Uses mailto: or email submission.',
    meaningZero: 'Not used in UCI dataset for this feature.',
    meaningPos1: 'Submits via standard server endpoint.',
  },
  {
    name: 'Redirect',
    category: 'HTML and JavaScript-based features',
    urlExtractable: false,
    externalRequirement: 'Live HTTP redirect chain tracking required',
    description:
      'Counts how many times the webpage automatically redirects the browser before landing.',
    meaningNeg1: '4 or more redirects.',
    meaningZero: '2 to 3 redirects.',
    meaningPos1: '<= 1 redirect.',
  },
  {
    name: 'on_mouseover',
    category: 'HTML and JavaScript-based features',
    urlExtractable: false,
    externalRequirement: 'Live HTML/JavaScript event listener inspection required',
    description:
      'Detects JavaScript onMouseOver handlers used to spoof or hide the destination link in the browser status bar.',
    meaningNeg1: 'onMouseOver alters the status bar.',
    meaningZero: 'Not used in UCI dataset for this feature.',
    meaningPos1: 'No deceptive status bar manipulation.',
  },
  {
    name: 'RightClick',
    category: 'HTML and JavaScript-based features',
    urlExtractable: false,
    externalRequirement: 'Live HTML/JavaScript DOM inspection required',
    description:
      'Checks if JavaScript disables right-click context menus to prevent users from viewing page source.',
    meaningNeg1: 'Right-click disabled via script.',
    meaningZero: 'Not used in UCI dataset for this feature.',
    meaningPos1: 'Right-click enabled normally.',
  },
  {
    name: 'popUpWidnow',
    category: 'HTML and JavaScript-based features',
    urlExtractable: false,
    externalRequirement: 'Live HTML/JavaScript popup inspection required',
    description:
      'Checks whether the page triggers popup windows asking users to enter personal or financial credentials.',
    meaningNeg1: 'Popup window contains text input fields.',
    meaningZero: 'Not used in UCI dataset for this feature.',
    meaningPos1: 'No credential-prompting popups.',
  },
  {
    name: 'Iframe',
    category: 'HTML and JavaScript-based features',
    urlExtractable: false,
    externalRequirement: 'Live webpage HTML <iframe> inspection required',
    description:
      'Detects invisible or borderless <iframe> elements used to overlay fake login forms on top of legitimate sites.',
    meaningNeg1: 'Hidden or external <iframe> redirection used.',
    meaningZero: 'Not used in UCI dataset for this feature.',
    meaningPos1: 'No deceptive <iframe> elements.',
  },

  // 4. Additional website and reputation-based features (5)
  {
    name: 'web_traffic',
    category: 'Additional website and reputation-based features',
    urlExtractable: false,
    externalRequirement: 'External web traffic ranking API required (Alexa retired)',
    description:
      'Measures site popularity rank; legitimate brands attract sustained high traffic compared to short-lived phishing sites.',
    meaningNeg1: 'Not ranked in traffic database.',
    meaningZero: 'Ranked > 100,000.',
    meaningPos1: 'Ranked within top 100,000 websites.',
  },
  {
    name: 'Page_Rank',
    category: 'Additional website and reputation-based features',
    urlExtractable: false,
    externalRequirement: 'External search PageRank API required (discontinued by Google)',
    description:
      'Historical link-authority metric reflecting how widely trusted domains link to the site.',
    meaningNeg1: 'PageRank < 0.2.',
    meaningZero: 'Not used in UCI dataset for this feature.',
    meaningPos1: 'PageRank >= 0.2.',
  },
  {
    name: 'Google_Index',
    category: 'Additional website and reputation-based features',
    urlExtractable: false,
    externalRequirement: 'External search engine index query required',
    description:
      'Checks whether the URL is indexed by Google Search, as short-lived phishing pages are rarely indexed.',
    meaningNeg1: 'Page is not indexed by Google.',
    meaningZero: 'Not used in UCI dataset for this feature.',
    meaningPos1: 'Page is indexed by Google.',
  },
  {
    name: 'Links_pointing_to_page',
    category: 'Additional website and reputation-based features',
    urlExtractable: false,
    externalRequirement: 'External backlink crawler / search API required',
    description:
      'Counts external inbound backlinks pointing to the webpage.',
    meaningNeg1: '0 inbound links.',
    meaningZero: '1 to 2 inbound links.',
    meaningPos1: '> 2 inbound links.',
  },
  {
    name: 'Statistical_report',
    category: 'Additional website and reputation-based features',
    urlExtractable: false,
    externalRequirement: 'External threat-intelligence feeds (PhishTank / StopBadware) required',
    description:
      'Checks whether the host or IP appears on published phishing blocklists and statistical threat reports.',
    meaningNeg1: 'Host/IP matched in phishing blocklist.',
    meaningZero: 'Not used in UCI dataset for this feature.',
    meaningPos1: 'Not listed in phishing threat reports.',
  },
];
