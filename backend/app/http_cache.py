"""RFC 9110 ETag, If-None-Match, and 304 Not Modified helpers for read endpoints."""

from __future__ import annotations

import hashlib

from fastapi import Response


def compute_etag(payload: bytes) -> str:
    """Return a strong quoted ETag derived from ``SHA-256(payload)``."""
    digest = hashlib.sha256(payload).hexdigest()[:32]
    return f'"{digest}"'


def _strip_weak_prefix(tag: str) -> str:
    """Strip an optional case-sensitive ``W/`` weak indicator (RFC 9110 §8.8.3)."""
    if tag.startswith("W/"):
        return tag[2:]
    return tag


def parse_if_none_match(header: str) -> list[str]:
    """Parse an ``If-None-Match`` header into individual entity-tag tokens or ``*``."""
    if not isinstance(header, str):
        return []
    tokens: list[str] = []
    i = 0
    n = len(header)
    while i < n:
        # Skip whitespace and list separators.
        while i < n and header[i] in " \t,":
            i += 1
        if i >= n:
            break
        if header[i] == "*":
            # Wildcard token is valid when standing alone or separated by comma/whitespace.
            j = i + 1
            while j < n and header[j] in " \t":
                j += 1
            if j == n or header[j] == ",":
                tokens.append("*")
                i = j + 1
                continue
        start = i
        if header[i : i + 2] == "W/":
            i += 2
        if i < n and header[i] == '"':
            i += 1
            while i < n:
                ch = header[i]
                if ch == "\\" and i + 1 < n:
                    i += 2
                    continue
                if ch == '"':
                    i += 1
                    break
                i += 1
            token = header[start:i].strip()
            # Ensure trailing chars up to comma/end are whitespace only.
            j = i
            while j < n and header[j] in " \t":
                j += 1
            if j == n or header[j] == ",":
                if token.endswith('"') and len(token) >= 2:
                    tokens.append(token)
                i = j + 1
                continue
        # Skip malformed token up to next comma.
        comma = header.find(",", i)
        if comma == -1:
            break
        i = comma + 1
    return tokens


def if_none_match_matches(header: str | None, current_etag: str) -> bool:
    """Evaluate ``If-None-Match`` using RFC 9110 §13.1.2 weak comparison."""
    if not header or not current_etag:
        return False
    stripped_header = header.strip()
    if not stripped_header:
        return False
    current_opaque = _strip_weak_prefix(current_etag.strip())
    if not (len(current_opaque) >= 2 and current_opaque[0] == '"' and current_opaque[-1] == '"'):
        return False
    try:
        for token in parse_if_none_match(stripped_header):
            if token == "*":
                return True
            if _strip_weak_prefix(token) == current_opaque:
                return True
    except (TypeError, ValueError):
        return False
    return False


def not_modified_response(
    *,
    etag: str,
    cache_control: str,
    vary: str | None = None,
) -> Response:
    """Build an empty ``304 Not Modified`` response with RFC 9110 validators.

    Omits ``Content-Encoding`` and body so clients never attempt to decompress
    an empty payload.
    """
    headers: dict[str, str] = {
        "ETag": etag,
        "Cache-Control": cache_control,
    }
    if vary is not None:
        headers["Vary"] = vary
    return Response(status_code=304, headers=headers)
