"""Rate limiting, in-flight concurrency caps, body caps, and HTTP security headers."""

from __future__ import annotations

import math
import threading
import time
from fastapi import Request, Response


class TokenBucket:
    """Thread-safe monotonic token bucket rate limiter."""

    def __init__(self, rate_per_sec: float, burst: int) -> None:
        self.rate = max(0.01, float(rate_per_sec))
        self.capacity = max(1.0, float(burst))
        self.tokens = self.capacity
        self.last_refill = time.monotonic()

    def allow(self) -> tuple[bool, int]:
        now = time.monotonic()
        elapsed = max(0.0, now - self.last_refill)
        self.last_refill = now
        self.tokens = min(self.capacity, self.tokens + elapsed * self.rate)
        if self.tokens >= 1.0:
            self.tokens -= 1.0
            return True, 0
        needed = 1.0 - self.tokens
        retry_after = max(1, int(math.ceil(needed / self.rate)))
        return False, retry_after


class RateLimiter:
    """In-process per-IP and global token buckets with bounded IP table size."""

    def __init__(
        self,
        *,
        enabled: bool = True,
        per_ip_rps: float = 10.0,
        per_ip_burst: int = 20,
        global_rps: float = 50.0,
        global_burst: int = 100,
        max_ips: int = 4096,
    ) -> None:
        self.enabled = enabled
        self._per_ip_rps = per_ip_rps
        self._per_ip_burst = per_ip_burst
        self._max_ips = max(64, int(max_ips))
        self._global = TokenBucket(global_rps, global_burst)
        self._per_ip: dict[str, TokenBucket] = {}
        self._lock = threading.Lock()

    def allow(self, client_ip: str) -> tuple[bool, int]:
        if not self.enabled:
            return True, 0
        key = client_ip or "unknown"
        with self._lock:
            bucket = self._per_ip.get(key)
            if bucket is None:
                if len(self._per_ip) >= self._max_ips:
                    # Evict the oldest entry to keep memory strictly bounded.
                    oldest_key = min(self._per_ip, key=lambda k: self._per_ip[k].last_refill)
                    self._per_ip.pop(oldest_key, None)
                bucket = TokenBucket(self._per_ip_rps, self._per_ip_burst)
                self._per_ip[key] = bucket
            # Check per-IP bucket first so an abusive client cannot drain global tokens.
            ip_ok, ip_retry = bucket.allow()
            if not ip_ok:
                return False, ip_retry
            g_ok, g_retry = self._global.allow()
            if not g_ok:
                # Refund the per-IP token since the request was rejected globally.
                bucket.tokens = min(bucket.capacity, bucket.tokens + 1.0)
                return False, g_retry
            return True, 0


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
