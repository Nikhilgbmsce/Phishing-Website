# PhishGuard AI — Security Documentation

## 1. Threat Model & Design Principles
Because PhishGuard AI accepts user-submitted URLs and optionally fetches target webpages over HTTP/HTTPS, the primary backend security risks are **Server-Side Request Forgery (SSRF)**, **DNS Rebinding**, **Redirect Pivoting**, **Arbitrary File/Binary Download DoS**, **Server-Side Script Execution**, **Oversized JSON Payload DoS**, and **Internal Path Disclosure**.

Every protection is enforced identically in `backend/url_validator.py`, `backend/website_scanner.py`, and `backend/app.py`.

---

## 2. Implemented Controls

### 2.1 URL Validation & SSRF Defense (`backend/url_validator.py`)
- **Strict Scheme Allowlist**: Rejects everything except `http://` and `https://` (`file://`, `ftp://`, `javascript:`, `gopher://`, etc.).
- **Syntax, Length & Control Guards**: Caps raw URL length at `2,048` characters; blocks whitespace, control characters, malformed ports (`1..65535`), invalid IDNA/Punycode hostnames, and embedded credentials (`user:pass@host`).
- **Hostname & Suffix Blocklist**: Explicitly blocks `localhost`, `localhost.localdomain`, `ip6-localhost`, `ip6-loopback`, cloud metadata hostnames (`metadata.google.internal`, `metadata.goog`, `metadata.azure.internal`, `instance-data.ec2.internal`), and suffixes (`.localhost`, `.local`, `.internal`, `.intranet`, `.corp`, `.home`, `.lan`, `.arpa`).
- **Obfuscated IP Detection (`_parse_obfuscated_ip`)**: Detects decimal integers (`2130706433`), hexadecimal literals (`0x7f000001`), octal/hex dotted segments (`0177.0.0.1`), and abbreviated dotted IPv4 forms (`127.1`).
- **Reserved & Non-Public IP Space (`is_blocked_ip`)**: Unwraps IPv4-mapped IPv6 and RFC 6052 NAT64 (`64:ff9b::/96`), then blocks loopback (`127/8`, `::1`), RFC 1918 private space (`10/8`, `172.16/12`, `192.168/16`), cloud metadata/link-local (`169.254/16`, `fe80::/10`), CGNAT (`100.64/10`), `0.0.0.0/8`, multicast, TEST-NET blocks, and non-global reserved ranges.
- **Pre-Request DNS Validation**: Calls `socket.getaddrinfo` and rejects the target if *any* returned A/AAAA record resolves to a blocked IP.

### 2.2 Fetch, Redirect, MIME & Resource Controls (`backend/website_scanner.py`)
- **Manual Redirect Hop Validation**: Disables `allow_redirects` (`allow_redirects=False`) and re-runs `validate_target_url(next_url, resolve_dns=True)` on every HTTP `301/302/303/307/308` `Location` target up to `MAX_REDIRECTS = 5`.
- **Connected Socket Peer Verification (`_verify_socket_peer_ip`)**: Re-checks the connected socket's `getpeername()` address against `is_blocked_ip` to close responses immediately if DNS rebinding occurs.
- **Explicit Timeouts & Streaming Ceilings**: Enforces `CONNECT_TIMEOUT = 5.0s`, `READ_TIMEOUT = 8.0s`, and streams chunks up to `MAX_RESPONSE_BYTES = 2 MB` (`2,097,152` bytes).
- **MIME & Extension Filtering**: Rejects executable/archive extensions (`.exe`, `.msi`, `.zip`, `.pdf`, `.ps1`, etc.) and restricts parsing strictly to `text/html` or `application/xhtml+xml`.
- **Zero JS Execution**: Never invokes a headless browser or evaluates `<script>` elements.

### 2.3 API & Frontend Security (`backend/app.py` & `frontend-react/`)
- **JSON Request Size Limit**: `app.config["MAX_CONTENT_LENGTH"] = 1 MB` (`1,048,576` bytes).
- **CORS Allowlist**: Explicit allowed origins configurable via `CORS_ORIGINS` env var (defaulting strictly to local dev/preview origins).
- **Error Sanitization & Zero Path Leakage**: `/health`, `/models`, `/predict`, and `/analyze-website` never expose `root_dir`, model file paths, `router_config.json` paths, or raw Python stack traces. Unexpected HTML scanner errors log internally and return sanitized user messages.
- **No Unhandled UI Crashes**: React escapes JSX strings natively (zero `dangerouslySetInnerHTML`) and wraps routes in `RouteErrorBoundary`.

---

## 3. Identified Residual Weaknesses & Hardening Recommendations
1. **Sub-Connection DNS TOCTOU**: Because `requests` performs its own TCP lookup after `validate_target_url`, `_verify_socket_peer_ip` verifies the socket IP immediately after `connect()` completes (preventing response body reads) rather than pinning the exact pre-validated IP prior to TCP SYN/TLS ClientHello. *Recommendation*: Pin `socket.getaddrinfo` per connection via custom `urllib3` pool adapter if strict pre-SYN DNS pinning is required in multi-tenant cloud deployments.
2. **Blocking OS DNS Lookups**: Python's standard `socket.getaddrinfo` blocks until the OS DNS resolver times out. *Recommendation*: Place the API behind an isolated egress proxy or non-privileged worker pool in production.
3. **Rate Limiting & Authentication**: No API key auth or per-IP rate limiting is enforced in this academic build. *Recommendation*: Add Nginx / Flask-Limiter rate limits before public internet exposure.
4. **TLS Certificate Bypass Check**: Outbound HTTP fetch enforces `verify=True` cleanly, and TLS errors safely trigger Case B `url_only_fallback`.
