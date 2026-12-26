"""Opt-in, bounded, privacy-safe LRU+TTL response cache for /v1/route and /v1/compare.

Keys are keyed ``HMAC-SHA256`` digests over exact input text, model name,
model version, effective ``policy_version``, contract version, and runtime mode.
Raw input text is never stored in cache keys, values, repr output, or logs.

``runtime_used`` semantics on cache hits:
    Hit responses preserve the stored decision's ``runtime_used`` value, reflecting
    the runtime that produced the cached inference result.
"""

from __future__ import annotations

import copy
import hashlib
import hmac
import json
import secrets
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class _CacheEntry:
    payload: dict[str, Any]
    expires_at: float


def resolve_cache_secret(
    *,
    response_cache_secret: str | None,
    text_hash_salt: str | None,
) -> tuple[bytes, str]:
    """Resolve cache HMAC key with explicit precedence.

    1. ``RESPONSE_CACHE_SECRET`` (dedicated secret)
    2. ``TEXT_HASH_SALT`` (shared server salt)
    3. Ephemeral per-process random 256-bit secret
    """
    if response_cache_secret:
        return response_cache_secret.encode("utf-8"), "response_cache_secret"
    if text_hash_salt:
        return text_hash_salt.encode("utf-8"), "text_hash_salt"
    return secrets.token_bytes(32), "ephemeral"


def should_bypass_cache(cache_control: str | None) -> bool:
    """Return ``True`` when request ``Cache-Control`` contains ``no-store``."""
    if not cache_control:
        return False
    for raw_directive in cache_control.split(","):
        token = raw_directive.split("=", 1)[0].strip().lower()
        if token == "no-store":
            return True
    return False


class ResponseCache:
    """Thread-safe bounded LRU + TTL cache storing deep-copied decision payloads."""

    def __init__(
        self,
        *,
        enabled: bool,
        max_entries: int,
        ttl_seconds: float,
        secret: bytes,
        secret_source: str = "ephemeral",
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if max_entries < 1:
            raise ValueError("max_entries must be >= 1")
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be > 0")
        self._enabled = bool(enabled)
        self._max_entries = int(max_entries)
        self._ttl_seconds = float(ttl_seconds)
        self._secret = bytes(secret)
        self._secret_source = secret_source
        self._clock = clock
        self._lock = threading.Lock()
        self._entries: OrderedDict[str, _CacheEntry] = OrderedDict()
        self._epoch = 0

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def epoch(self) -> int:
        with self._lock:
            return self._epoch

    def invalidate(self) -> None:
        """Clear all cached entries and advance epoch so in-flight writes cannot repopulate."""
        with self._lock:
            self._epoch += 1
            self._entries.clear()

    @property
    def secret_source(self) -> str:
        return self._secret_source

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    def __repr__(self) -> str:
        with self._lock:
            size = len(self._entries)
        return (
            f"ResponseCache(enabled={self._enabled}, size={size}, "
            f"max_entries={self._max_entries}, ttl_seconds={self._ttl_seconds}, "
            f"secret_source={self._secret_source!r})"
        )

    def _hash_parts(self, parts: list[str]) -> str:
        """Compute an unambiguous keyed ``HMAC-SHA256`` digest without losing text fidelity."""
        try:
            canonical = json.dumps(parts, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        except (TypeError, ValueError) as exc:
            raise ValueError("Failed to serialize cache key parts as UTF-8 JSON") from exc
        return hmac.new(self._secret, canonical, hashlib.sha256).hexdigest()

    def build_route_key(
        self,
        *,
        contract_version: str,
        model: str,
        model_version: str,
        policy_version: str,
        runtime_mode: str,
        text: str,
    ) -> str:
        return self._hash_parts(
            ["route", contract_version, model, model_version, policy_version, runtime_mode, text]
        )

    def build_compare_key(
        self,
        *,
        contract_version: str,
        baseline_model_version: str,
        baseline_policy_version: str,
        tuned_model_version: str,
        tuned_policy_version: str,
        runtime_mode: str,
        text: str,
    ) -> str:
        return self._hash_parts(
            [
                "compare",
                contract_version,
                baseline_model_version,
                baseline_policy_version,
                tuned_model_version,
                tuned_policy_version,
                runtime_mode,
                text,
            ]
        )

    def get(self, key: str) -> dict[str, Any] | None:
        """Return a deep copy of the cached payload, or ``None`` on miss/expiry."""
        if not self._enabled:
            return None
        now = self._clock()
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return None
            if now >= entry.expires_at:
                del self._entries[key]
                return None
            self._entries.move_to_end(key)
            return copy.deepcopy(entry.payload)

    def set(
        self,
        key: str,
        payload: dict[str, Any],
        *,
        expected_epoch: int | None = None,
    ) -> int:
        """Store a deep copy of ``payload`` and return the number of LRU evictions."""
        if not self._enabled:
            return 0
        now = self._clock()
        expires_at = now + self._ttl_seconds
        stored = copy.deepcopy(payload)
        evictions = 0
        with self._lock:
            if expected_epoch is not None and self._epoch != expected_epoch:
                return 0
            # Bounded cleanup from the oldest end so set() stays O(1) even at max_entries=100k.
            checked = 0
            while self._entries and checked < 8:
                oldest_key, oldest_entry = next(iter(self._entries.items()))
                if now >= oldest_entry.expires_at:
                    del self._entries[oldest_key]
                    checked += 1
                else:
                    break
            if key in self._entries:
                del self._entries[key]
            self._entries[key] = _CacheEntry(payload=stored, expires_at=expires_at)
            while len(self._entries) > self._max_entries:
                self._entries.popitem(last=False)
                evictions += 1
        return evictions
