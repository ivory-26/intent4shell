"""Opt-in API-key generation, keyed hashing, parsing, and request extraction.

Uses the ``ifk_<prefix>_<secret>`` format with >=256-bit random secrets from
``secrets``. Only ``key_prefix`` and ``HMAC-SHA256(pepper, secret)`` are stored.
"""

from __future__ import annotations

import hashlib
import hmac
import re
import secrets
from dataclasses import dataclass

from fastapi import Request

KEY_PREFIX_TAG = "ifk"
_KEY_PATTERN = re.compile(r"^ifk_([0-9a-f]{12})_([A-Za-z0-9_-]{43,})$")

# Public endpoints intentionally kept anonymous even when AUTH_ENABLED=true.
PUBLIC_AUTH_PATHS: frozenset[str] = frozenset(
    {
        "/healthz",
        "/readyz",
        "/docs",
        "/openapi.json",
    }
)


@dataclass(frozen=True)
class ParsedApiKey:
    prefix: str
    secret: str


def generate_api_key() -> tuple[str, str, str]:
    """Generate ``(full_key, prefix, secret)`` with a 256-bit random secret."""
    prefix = secrets.token_hex(6)  # 12 hex chars
    secret = secrets.token_urlsafe(32)  # 256 bits -> 43 base64url chars
    return f"{KEY_PREFIX_TAG}_{prefix}_{secret}", prefix, secret


def hash_api_key_secret(secret: str, pepper: str) -> str:
    """Compute keyed ``HMAC-SHA256(pepper, secret)`` hex digest."""
    if not pepper:
        raise ValueError("API_KEY_PEPPER must be non-empty")
    return hmac.new(
        pepper.encode("utf-8"),
        secret.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()


def verify_api_key_hash(secret: str, stored_hash: str, pepper: str) -> bool:
    """Constant-time verification of a key secret against its stored HMAC digest."""
    if not pepper or not secret or not stored_hash:
        return False
    expected = hash_api_key_secret(secret, pepper)
    return hmac.compare_digest(
        expected.encode("utf-8"),
        stored_hash.encode("utf-8"),
    )


def parse_api_key(raw_key: str | None) -> ParsedApiKey | None:
    """Parse ``ifk_<prefix>_<secret>`` strictly; return ``None`` on malformed inputs."""
    if not raw_key or not isinstance(raw_key, str):
        return None
    try:
        candidate = raw_key.strip()
        if not candidate.isascii():
            return None
        match = _KEY_PATTERN.match(candidate)
    except (TypeError, ValueError):
        return None
    if match is None:
        return None
    return ParsedApiKey(prefix=match.group(1), secret=match.group(2))


def extract_api_key(request: Request) -> str | None:
    """Extract an API key from ``X-API-Key`` or ``Authorization: Bearer <key>``."""
    try:
        header_key = request.headers.get("X-API-Key")
        if isinstance(header_key, str) and header_key.strip():
            return header_key.strip()
        auth = request.headers.get("Authorization", "")
        if isinstance(auth, str):
            auth_stripped = auth.strip()
            if auth_stripped.lower().startswith("bearer "):
                token = auth_stripped[7:].strip()
                if token:
                    return token
    except (TypeError, ValueError, UnicodeError):
        return None
    return None


def is_public_path(path: str, method: str) -> bool:
    """Return True for CORS preflights and intentionally public endpoints."""
    if method.upper() == "OPTIONS":
        return True
    if path in PUBLIC_AUTH_PATHS:
        return True
    return path.startswith("/docs/")
