"""url_validator.py -- URL normalization and SSRF defense for PhishGuard AI.

Validates user-supplied and redirect URLs before any outbound HTTP connection is opened:
- Allows only http:// and https:// schemes.
- Blocks localhost, internal domains, private IPv4/IPv6 ranges, loopback,
  link-local / cloud metadata addresses (e.g., 169.254.169.254), multicast,
  carrier-grade NAT (100.64.0.0/10), unspecified (0.0.0.0, ::), and reserved IPs.
- Detects obfuscated IP representations (decimal integer, hex, dotted octal/hex).
- Resolves DNS records via socket.getaddrinfo and rejects any target resolving to
  non-public IP space.
"""

from __future__ import annotations

import ipaddress
import re
import socket
from typing import Any
from urllib.parse import urlparse, urlunparse


class URLValidationError(ValueError):
    """Raised when a URL fails syntax, scheme, DNS, or SSRF validation."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


_MAX_URL_LENGTH = 2048

_BLOCKED_HOSTNAMES = {
    "localhost",
    "localhost.localdomain",
    "ip6-localhost",
    "ip6-loopback",
    "broadcasthost",
    "metadata",
    "metadata.google.internal",
    "metadata.goog",
    "metadata.azure.internal",
    "instance-data",
    "instance-data.ec2.internal",
}

_BLOCKED_HOST_SUFFIXES = (
    ".localhost",
    ".local",
    ".internal",
    ".intranet",
    ".corp",
    ".home",
    ".lan",
    ".arpa",
)

# Special / reserved IPv4 & IPv6 blocks beyond standard private/loopback checks.
_SPECIAL_NETWORKS = (
    ipaddress.ip_network("0.0.0.0/8"),       # "This network"
    ipaddress.ip_network("10.0.0.0/8"),      # RFC 1918
    ipaddress.ip_network("100.64.0.0/10"),   # CGNAT (RFC 6598)
    ipaddress.ip_network("127.0.0.0/8"),     # Loopback
    ipaddress.ip_network("169.254.0.0/16"),  # Link-local / Cloud metadata
    ipaddress.ip_network("172.16.0.0/12"),   # RFC 1918
    ipaddress.ip_network("192.0.0.0/24"),    # IETF Protocol Assignments
    ipaddress.ip_network("192.0.2.0/24"),    # TEST-NET-1
    ipaddress.ip_network("192.168.0.0/16"),  # RFC 1918
    ipaddress.ip_network("198.18.0.0/15"),   # Benchmarking
    ipaddress.ip_network("198.51.100.0/24"), # TEST-NET-2
    ipaddress.ip_network("203.0.113.0/24"),  # TEST-NET-3
    ipaddress.ip_network("224.0.0.0/4"),     # Multicast
    ipaddress.ip_network("240.0.0.0/4"),     # Reserved / Broadcast
    ipaddress.ip_network("::/128"),          # Unspecified IPv6
    ipaddress.ip_network("::1/128"),         # Loopback IPv6
    ipaddress.ip_network("100::/64"),        # Discard-Only
    ipaddress.ip_network("fc00::/7"),        # Unique local IPv6
    ipaddress.ip_network("fe80::/10"),       # Link-local IPv6
    ipaddress.ip_network("ff00::/8"),        # Multicast IPv6
    ipaddress.ip_network("2001:db8::/32"),   # Documentation IPv6
)

_HOST_LABEL_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$", re.IGNORECASE)
_INT_OR_HEX_RE = re.compile(r"^(?:0x[0-9a-f]+|\d+)$", re.IGNORECASE)
_DOTTED_PART_RE = re.compile(r"^(?:0x[0-9a-f]+|0[0-7]*|[1-9]\d*|0)$", re.IGNORECASE)
_NAT64_WELL_KNOWN_PREFIX = ipaddress.ip_network("64:ff9b::/96")


def _parse_obfuscated_ip(hostname: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    """Detect standard IPv4/IPv6 as well as integer, hex, or octal-encoded IPv4 strings."""
    cleaned = hostname.strip().strip("[]").rstrip(".")
    if not cleaned:
        return None

    # Strip IPv6 zone identifier (e.g., fe80::1%eth0)
    if "%" in cleaned:
        cleaned = cleaned.split("%", 1)[0]

    try:
        return ipaddress.ip_address(cleaned)
    except ValueError:
        pass

    # Single integer or hex IPv4 (e.g., 2130706433 or 0x7f000001)
    if _INT_OR_HEX_RE.match(cleaned):
        try:
            val = int(cleaned, 16) if cleaned.lower().startswith("0x") else int(cleaned, 10)
            if 0 <= val <= 0xFFFFFFFF:
                return ipaddress.IPv4Address(val)
        except ValueError:
            return None

    # Dotted IPv4 with hex or octal segments (e.g., 0177.0.0.1 or 0x7f.0.0.1)
    parts = cleaned.split(".")
    if 2 <= len(parts) <= 4 and all(_DOTTED_PART_RE.match(p) for p in parts):
        try:
            nums: list[int] = []
            for p in parts:
                if p.lower().startswith("0x"):
                    nums.append(int(p, 16))
                elif len(p) > 1 and p.startswith("0"):
                    nums.append(int(p, 8))
                else:
                    nums.append(int(p, 10))
            if len(nums) == 4 and all(0 <= n <= 255 for n in nums):
                return ipaddress.IPv4Address(bytes(nums))
            # Handle abbreviated dotted IPv4 forms (e.g., 127.1 -> 127.0.0.1)
            if len(nums) == 2 and 0 <= nums[0] <= 255 and 0 <= nums[1] <= 0xFFFFFF:
                val = (nums[0] << 24) | nums[1]
                return ipaddress.IPv4Address(val)
            if len(nums) == 3 and 0 <= nums[0] <= 255 and 0 <= nums[1] <= 255 and 0 <= nums[2] <= 0xFFFF:
                val = (nums[0] << 24) | (nums[1] << 16) | nums[2]
                return ipaddress.IPv4Address(val)
        except ValueError:
            return None

    return None


def is_blocked_ip(ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address) -> tuple[bool, str | None]:
    """Return (blocked, reason) if an IP address is loopback, private, metadata, or non-public."""
    candidates: list[ipaddress.IPv4Address | ipaddress.IPv6Address] = [ip_obj]
    if isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj.ipv4_mapped is not None:
        candidates.append(ip_obj.ipv4_mapped)

    for candidate in candidates:
        # Unwrap RFC 6052 Well-Known NAT64 prefix (64:ff9b::/96) used on DNS64 networks
        # so public IPv4 destinations (e.g. github.com) work while internal IPv4 targets remain blocked.
        if isinstance(candidate, ipaddress.IPv6Address) and candidate in _NAT64_WELL_KNOWN_PREFIX:
            embedded_v4 = ipaddress.IPv4Address(int(candidate) & 0xFFFFFFFF)
            v4_blocked, v4_reason = is_blocked_ip(embedded_v4)
            if v4_blocked:
                return True, f"Blocked NAT64 target ({candidate} -> {embedded_v4}): {v4_reason}"
            continue

        ip_str = str(candidate)
        if candidate == ipaddress.ip_address("169.254.169.254"):
            return True, f"Blocked cloud metadata endpoint IP ({ip_str})."
        if candidate.is_loopback:
            return True, f"Blocked loopback IP address ({ip_str})."
        if candidate.is_link_local:
            return True, f"Blocked link-local / metadata IP address ({ip_str})."
        if candidate.is_private:
            return True, f"Blocked private network IP address ({ip_str})."
        if candidate.is_unspecified:
            return True, f"Blocked unspecified IP address ({ip_str})."
        if candidate.is_multicast:
            return True, f"Blocked multicast IP address ({ip_str})."
        if any(candidate in net for net in _SPECIAL_NETWORKS):
            return True, f"Blocked special/internal network IP address ({ip_str})."
        if candidate.is_reserved or not candidate.is_global:
            return True, f"Blocked reserved or non-public IP address ({ip_str})."

    return False, None


def normalize_url_syntax(raw_url: str) -> tuple[str, Any]:
    """Validate basic HTTP/HTTPS URL syntax and return (normalized_url, parsed)."""
    if not isinstance(raw_url, str):
        raise URLValidationError("invalid_url", "URL must be a string.")

    cleaned = raw_url.strip()
    if not cleaned:
        raise URLValidationError("invalid_url", "URL cannot be empty.")
    if len(cleaned) > _MAX_URL_LENGTH:
        raise URLValidationError("invalid_url", f"URL exceeds maximum length of {_MAX_URL_LENGTH} characters.")
    if any(ch.isspace() or ord(ch) < 32 for ch in cleaned):
        raise URLValidationError("invalid_url", "URL must not contain whitespace or control characters.")

    parsed = urlparse(cleaned)
    scheme = (parsed.scheme or "").lower()
    if scheme not in {"http", "https"}:
        raise URLValidationError(
            "unsupported_scheme",
            "Only http:// and https:// URLs are allowed for website inspection.",
        )

    if parsed.username is not None or parsed.password is not None:
        raise URLValidationError(
            "ssrf_blocked",
            "URLs containing embedded user credentials (@) are blocked during active webpage scanning.",
        )

    raw_host = parsed.hostname
    if not raw_host:
        raise URLValidationError("invalid_url", "URL must include a valid hostname.")

    try:
        port_num = parsed.port
    except ValueError as exc:
        raise URLValidationError("invalid_url", "URL contains an invalid port number.") from exc

    if port_num is not None and not (1 <= port_num <= 65535):
        raise URLValidationError("invalid_url", "URL port must be between 1 and 65535.")

    hostname = raw_host.lower().rstrip(".")
    # Normalize IDN domains to ASCII Punycode if needed
    ip_literal = _parse_obfuscated_ip(hostname)
    if ip_literal is None:
        try:
            hostname_ascii = hostname.encode("idna").decode("ascii").lower()
        except UnicodeError as exc:
            raise URLValidationError("invalid_url", "URL hostname failed international domain encoding.") from exc
        if "." not in hostname_ascii and hostname_ascii not in _BLOCKED_HOSTNAMES:
            raise URLValidationError("invalid_url", "URL hostname must be a valid public domain name or IP.")
        labels = hostname_ascii.split(".")
        if any(not _HOST_LABEL_RE.match(lbl) for lbl in labels):
            raise URLValidationError("invalid_url", "URL hostname contains invalid domain characters.")
        normalized_host = hostname_ascii
    else:
        normalized_host = f"[{ip_literal}]" if isinstance(ip_literal, ipaddress.IPv6Address) else str(ip_literal)

    default_port = 80 if scheme == "http" else 443
    netloc = normalized_host if (port_num is None or port_num == default_port) else f"{normalized_host}:{port_num}"
    path = parsed.path or "/"
    normalized = urlunparse((scheme, netloc, path, "", parsed.query, ""))
    return normalized, urlparse(normalized)


def validate_target_url(raw_url: str, *, resolve_dns: bool = True) -> dict[str, Any]:
    """
    Validate and normalize a URL for outbound HTTP inspection with strict SSRF checks.

    Returns dict:
        {
          "normalized_url": str,
          "scheme": str,
          "hostname": str,
          "port": int,
          "resolved_ips": list[str],
        }
    Raises URLValidationError if syntax, scheme, hostname, IP range, or DNS fails.
    """
    normalized_url, parsed = normalize_url_syntax(raw_url)
    scheme = parsed.scheme.lower()
    hostname = (parsed.hostname or "").lower()
    port = parsed.port or (443 if scheme == "https" else 80)

    # 1. Explicit hostname blocklist (localhost, .internal, cloud metadata)
    if hostname in _BLOCKED_HOSTNAMES or any(hostname.endswith(sfx) for sfx in _BLOCKED_HOST_SUFFIXES):
        raise URLValidationError(
            "ssrf_blocked",
            f"Target host '{hostname}' is blocked due to internal/localhost SSRF protection.",
        )

    # 2. Direct IP literal / obfuscated IP check
    ip_literal = _parse_obfuscated_ip(hostname)
    if ip_literal is not None:
        blocked, reason = is_blocked_ip(ip_literal)
        if blocked:
            raise URLValidationError("ssrf_blocked", reason or f"Blocked target IP '{ip_literal}'.")
        return {
            "normalized_url": normalized_url,
            "scheme": scheme,
            "hostname": hostname,
            "port": port,
            "resolved_ips": [str(ip_literal)],
        }

    # 3. DNS resolution validation (every A/AAAA record must be public)
    resolved_ips: list[str] = []
    if resolve_dns:
        try:
            addr_infos = socket.getaddrinfo(hostname, port, type=socket.SOCK_STREAM)
        except socket.gaierror as exc:
            raise URLValidationError(
                "dns_failed",
                f"DNS resolution failed for '{hostname}': {exc}",
            ) from exc

        seen: set[str] = set()
        for info in addr_infos:
            sockaddr = info[4]
            if not sockaddr:
                continue
            raw_ip = sockaddr[0].split("%", 1)[0]
            try:
                ip_obj = ipaddress.ip_address(raw_ip)
            except ValueError as exc:
                raise URLValidationError("ssrf_blocked", f"Resolved invalid IP address '{raw_ip}'.") from exc

            blocked, reason = is_blocked_ip(ip_obj)
            if blocked:
                raise URLValidationError(
                    "ssrf_blocked",
                    f"Hostname '{hostname}' resolved to blocked internal IP ({raw_ip}). {reason or ''}".strip(),
                )
            ip_str = str(ip_obj)
            if ip_str not in seen:
                seen.add(ip_str)
                resolved_ips.append(ip_str)

        if not resolved_ips:
            raise URLValidationError("dns_failed", f"No routable IP addresses found for '{hostname}'.")

    return {
        "normalized_url": normalized_url,
        "scheme": scheme,
        "hostname": hostname,
        "port": port,
        "resolved_ips": resolved_ips,
    }
