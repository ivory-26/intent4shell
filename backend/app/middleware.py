"""Rate limiting, in-flight concurrency caps, body caps, and HTTP security headers.

Note: token buckets are strictly in-process (single worker / Modal ``max_containers=1``)
and reset on process restart. No external Redis/store is used.
"""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass
from typing import Literal

from fastapi import Request, Response

RateLimitScope = Literal["none", "client", "ip", "global"]


@dataclass(frozen=True)
class RateLimitDecision:
    allowed: bool
    retry_after: int
    scope: RateLimitScope
    limit: int
    remaining: int
    reset_seconds: int


class TokenBucket:
    """Thread-safe monotonic token bucket rate limiter."""

    def __init__(self, rate_per_sec: float, burst: int) -> None:
        self.rate = max(0.01, float(rate_per_sec))
        self.capacity = max(1.0, float(burst))
        self.tokens = self.capacity
        self.last_refill = time.monotonic()

    def _refill(self) -> None:
        now = time.monotonic()
        elapsed = max(0.0, now - self.last_refill)
        self.last_refill = now
        self.tokens = min(self.capacity, self.tokens + elapsed * self.rate)

    def quota(self) -> tuple[int, int, int]:
        """Return ``(limit, remaining, reset_seconds)`` after refilling.

        ``reset_seconds`` is seconds until the bucket is fully refilled (0 when full).
        On ``429`` rejections, callers report seconds until the next token is available.
        """
        self._refill()
        limit = int(self.capacity)
        remaining = max(0, int(math.floor(self.tokens)))
        if self.tokens >= self.capacity:
            reset_seconds = 0
        else:
            reset_seconds = max(1, int(math.ceil((self.capacity - self.tokens) / self.rate)))
        return limit, remaining, reset_seconds

    def peek(self) -> tuple[bool, int, int, int, int]:
        """Inspect availability without consuming a token."""
        self._refill()
        limit = int(self.capacity)
        if self.tokens >= 1.0:
            remaining = max(0, int(math.floor(self.tokens)))
            reset_seconds = (
                0
                if self.tokens >= self.capacity
                else max(1, int(math.ceil((self.capacity - self.tokens) / self.rate)))
            )
            return True, 0, limit, remaining, reset_seconds
        needed = 1.0 - self.tokens
        retry_after = max(1, int(math.ceil(needed / self.rate)))
        return False, retry_after, limit, 0, retry_after

    def allow(self) -> tuple[bool, int]:
        self._refill()
        if self.tokens >= 1.0:
            self.tokens -= 1.0
            return True, 0
        needed = 1.0 - self.tokens
        retry_after = max(1, int(math.ceil(needed / self.rate)))
        return False, retry_after

    def refund(self) -> None:
        self.tokens = min(self.capacity, self.tokens + 1.0)


def apply_rate_limit_headers(response: Response, decision: RateLimitDecision) -> None:
    """Attach standard ``RateLimit-*`` headers (and ``Retry-After`` on rejections).

    Never includes API keys or raw client identifiers.
    """
    if decision.scope == "none":
        return
    response.headers["RateLimit-Limit"] = str(decision.limit)
    response.headers["RateLimit-Remaining"] = str(decision.remaining)
    response.headers["RateLimit-Reset"] = str(decision.reset_seconds)
    if not decision.allowed:
        response.headers["Retry-After"] = str(max(1, decision.retry_after))


class RateLimiter:
    """In-process composite per-client, per-IP, and global token buckets.

    Both IP and client bucket maps are strictly bounded via oldest-entry eviction.
    """

    def __init__(
        self,
        *,
        enabled: bool = True,
        per_ip_rps: float = 10.0,
        per_ip_burst: int = 20,
        global_rps: float = 50.0,
        global_burst: int = 100,
        client_rps: float = 10.0,
        client_burst: int = 20,
        admin_rps: float = 25.0,
        admin_burst: int = 50,
        viewer_rps: float = 5.0,
        viewer_burst: int = 10,
        max_ips: int = 4096,
        max_clients: int = 4096,
    ) -> None:
        self.enabled = enabled
        self._per_ip_rps = per_ip_rps
        self._per_ip_burst = per_ip_burst
        self._client_tiers: dict[str, tuple[float, int]] = {
            "admin": (admin_rps, admin_burst),
            "member": (client_rps, client_burst),
            "viewer": (viewer_rps, viewer_burst),
        }
        self._default_client_tier: tuple[float, int] = (client_rps, client_burst)
        self._max_ips = max(64, int(max_ips))
        self._max_clients = max(64, int(max_clients))
        self._global = TokenBucket(global_rps, global_burst)
        self._per_ip: dict[str, TokenBucket] = {}
        self._per_client: dict[str, TokenBucket] = {}
        self._lock = threading.Lock()

    def _get_or_create_ip_bucket(self, key: str) -> TokenBucket:
        bucket = self._per_ip.get(key)
        if bucket is None:
            if len(self._per_ip) >= self._max_ips:
                oldest_key = min(self._per_ip, key=lambda k: self._per_ip[k].last_refill)
                self._per_ip.pop(oldest_key, None)
            bucket = TokenBucket(self._per_ip_rps, self._per_ip_burst)
            self._per_ip[key] = bucket
        return bucket

    def _get_or_create_client_bucket(self, client_id: str, role: str | None) -> TokenBucket:
        rps, burst = self._client_tiers.get(role or "", self._default_client_tier)
        target_rate = max(0.01, float(rps))
        target_capacity = max(1.0, float(burst))
        bucket = self._per_client.get(client_id)
        if bucket is None:
            if len(self._per_client) >= self._max_clients:
                oldest_key = min(
                    self._per_client, key=lambda k: self._per_client[k].last_refill
                )
                self._per_client.pop(oldest_key, None)
            bucket = TokenBucket(rps, burst)
            self._per_client[client_id] = bucket
        elif bucket.rate != target_rate or bucket.capacity != target_capacity:
            # Re-apply role tier immediately if the client's role changed.
            bucket.rate = target_rate
            bucket.capacity = target_capacity
            bucket.tokens = min(bucket.tokens, target_capacity)
        return bucket

    def peek_ip_and_global(self, client_ip: str) -> RateLimitDecision:
        """Non-consuming pre-auth check against IP and global buckets."""
        if not self.enabled:
            return RateLimitDecision(True, 0, "none", 0, 0, 0)
        ip_key = client_ip or "unknown"
        with self._lock:
            ip_bucket = self._per_ip.get(ip_key)
            if ip_bucket is not None:
                ip_ok, ip_retry, ip_lim, ip_rem, ip_rst = ip_bucket.peek()
                if not ip_ok:
                    return RateLimitDecision(False, ip_retry, "ip", ip_lim, 0, ip_retry)
            else:
                ip_lim, ip_rem, ip_rst = self._per_ip_burst, self._per_ip_burst, 0
            g_ok, g_retry, g_lim, _, _ = self._global.peek()
            if not g_ok:
                return RateLimitDecision(False, g_retry, "global", g_lim, 0, g_retry)
            return RateLimitDecision(True, 0, "ip", ip_lim, ip_rem, ip_rst)

    def check(
        self,
        client_ip: str,
        *,
        client_id: str | None = None,
        role: str | None = None,
    ) -> RateLimitDecision:
        """Atomically enforce role-tiered client (or anonymous IP) and global buckets.

        Authenticated callers are enforced against ``per_client -> global`` so role tiers
        bind independently without exhausting a shared NAT/IP bucket; anonymous and
        unauthenticated callers are enforced against ``per_ip -> global``.
        """
        if not self.enabled:
            return RateLimitDecision(True, 0, "none", 0, 0, 0)
        ip_key = client_ip or "unknown"
        with self._lock:
            if client_id:
                client_bucket = self._get_or_create_client_bucket(client_id, role)
                c_ok, c_retry = client_bucket.allow()
                if not c_ok:
                    c_lim, _, _ = client_bucket.quota()
                    return RateLimitDecision(False, c_retry, "client", c_lim, 0, c_retry)

                g_ok, g_retry = self._global.allow()
                if not g_ok:
                    client_bucket.refund()
                    g_lim, _, _ = self._global.quota()
                    return RateLimitDecision(False, g_retry, "global", g_lim, 0, g_retry)

                c_lim, c_rem, c_rst = client_bucket.quota()
                return RateLimitDecision(True, 0, "client", c_lim, c_rem, c_rst)

            ip_bucket = self._get_or_create_ip_bucket(ip_key)
            ip_ok, ip_retry = ip_bucket.allow()
            if not ip_ok:
                ip_lim, _, _ = ip_bucket.quota()
                return RateLimitDecision(False, ip_retry, "ip", ip_lim, 0, ip_retry)

            g_ok, g_retry = self._global.allow()
            if not g_ok:
                ip_bucket.refund()
                g_lim, _, _ = self._global.quota()
                return RateLimitDecision(False, g_retry, "global", g_lim, 0, g_retry)

            ip_lim, ip_rem, ip_rst = ip_bucket.quota()
            return RateLimitDecision(True, 0, "ip", ip_lim, ip_rem, ip_rst)

    def allow(self, client_ip: str) -> tuple[bool, int]:
        decision = self.check(client_ip)
        return decision.allowed, decision.retry_after


class InFlightLimiter:
    """Bounded non-blocking concurrency counter rejecting overflow with 503."""

    def __init__(self, max_in_flight: int = 32) -> None:
        self.max_in_flight = max(1, int(max_in_flight))
        self._current = 0
        self._lock = threading.Lock()

    def acquire(self) -> bool:
        with self._lock:
            if self._current >= self.max_in_flight:
                return False
            self._current += 1
            return True

    def release(self) -> None:
        with self._lock:
            if self._current > 0:
                self._current -= 1


def extract_client_ip(request: Request, *, trust_proxy: bool = False) -> str:
    """Extract client IP safely; use rightmost XFF hop only when proxy headers are trusted."""
    if trust_proxy:
        forwarded = request.headers.get("X-Forwarded-For", "").strip()
        if forwarded:
            hops = [part.strip() for part in forwarded.split(",") if part.strip()]
            if hops:
                return hops[-1]
    if request.client and request.client.host:
        return request.client.host
    return "unknown"


def apply_security_headers(response: Response, *, path: str) -> None:
    """Attach baseline hardening headers to API responses."""
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
    if not (path == "/docs" or path.startswith("/docs/")):
        response.headers.setdefault(
            "Content-Security-Policy",
            "default-src 'none'; frame-ancestors 'none'",
        )


async def read_body_capped(request: Request, max_bytes: int) -> bytes | None:
    """Stream request body up to ``max_bytes``; return ``None`` if exceeded."""
    content_length = request.headers.get("content-length")
    if content_length is not None:
        try:
            if int(content_length) > max_bytes:
                return None
        except ValueError:
            pass
    chunks: list[bytes] = []
    total = 0
    async for chunk in request.stream():
        total += len(chunk)
        if total > max_bytes:
            return None
        chunks.append(chunk)
    return b"".join(chunks)


def replay_request(request: Request, body: bytes) -> Request:
    """Build a Request that replays bounded body bytes without mutating private attrs."""
    sent = False

    async def _receive() -> dict[str, object]:
        nonlocal sent
        if not sent:
            sent = True
            return {"type": "http.request", "body": body, "more_body": False}
        return {"type": "http.disconnect"}

    return Request(request.scope, receive=_receive)


class JsonBodyLimitMiddleware:
    """Pure ASGI middleware enforcing a streaming byte cap on small JSON routes."""

    def __init__(self, app: object, *, paths: frozenset[tuple[str, str]], max_bytes: int) -> None:
        self.app = app
        self.paths = paths
        self.max_bytes = max_bytes

    async def __call__(self, scope: dict[str, object], receive: object, send: object) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)  # type: ignore[misc]
            return
        method = str(scope.get("method", ""))
        path = str(scope.get("path", ""))
        if (method, path) not in self.paths:
            await self.app(scope, receive, send)  # type: ignore[misc]
            return

        headers = {
            k.decode("latin-1").lower(): v.decode("latin-1")
            for k, v in (scope.get("headers") or [])  # type: ignore[union-attr]
        }
        cl = headers.get("content-length")
        if cl is not None:
            try:
                if int(cl) > self.max_bytes:
                    await self._send_413(scope, send)
                    return
            except ValueError:
                pass

        chunks: list[bytes] = []
        total = 0
        more_body = True
        while more_body:
            message = await receive()  # type: ignore[misc]
            if message.get("type") != "http.request":
                break
            body_part = message.get("body", b"")
            total += len(body_part)
            if total > self.max_bytes:
                await self._send_413(scope, send)
                return
            chunks.append(body_part)
            more_body = bool(message.get("more_body", False))

        full_body = b"".join(chunks)
        sent = False

        async def _replay_receive() -> dict[str, object]:
            nonlocal sent
            if not sent:
                sent = True
                return {"type": "http.request", "body": full_body, "more_body": False}
            return {"type": "http.disconnect"}

        await self.app(scope, _replay_receive, send)  # type: ignore[misc]

    async def _send_413(self, scope: dict[str, object], send: object) -> None:
        import json

        from backend.app.telemetry import generate_request_id, get_request_id

        rid = get_request_id() or generate_request_id()
        payload = json.dumps(
            {
                "error": {
                    "code": "PAYLOAD_TOO_LARGE",
                    "message": f"JSON payload exceeds limit of {self.max_bytes} bytes.",
                    "details": {},
                    "request_id": rid,
                }
            }
        ).encode("utf-8")
        await send(  # type: ignore[misc]
            {
                "type": "http.response.start",
                "status": 413,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(payload)).encode("latin-1")),
                    (b"x-request-id", rid.encode("latin-1")),
                ],
            }
        )
        await send({"type": "http.response.body", "body": payload})  # type: ignore[misc]
