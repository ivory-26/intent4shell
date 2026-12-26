"""Tests for opt-in bounded LRU+TTL response cache on /v1/route and /v1/compare."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.app.config import Settings
from backend.app.main import create_app
from backend.app.response_cache import (
    ResponseCache,
    resolve_cache_secret,
    should_bypass_cache,
)
from backend.app.schemas import CompareResponse, RouteResponse
from backend.app.telemetry import _JsonLogFormatter


def _cache_settings(stub_settings: Settings, **overrides: object) -> Settings:
    data: dict[str, object] = {
        "response_cache_enabled": True,
        "response_cache_max_entries": 64,
        "response_cache_ttl_seconds": 300.0,
        "response_cache_secret": "unit-test-cache-secret-value-32b",
    }
    data.update(overrides)
    return stub_settings.model_copy(update=data)


def test_response_cache_config_defaults_validation_and_secret_precedence() -> None:
    defaults = Settings.from_env({})
    assert defaults.response_cache_enabled is False
    assert defaults.response_cache_max_entries == 1024
    assert defaults.response_cache_ttl_seconds == 300.0
    assert defaults.response_cache_secret is None

    with pytest.raises(ValueError):
        Settings.from_env({"RESPONSE_CACHE_MAX_ENTRIES": "0"})
    with pytest.raises(ValueError):
        Settings.from_env({"RESPONSE_CACHE_TTL_SECONDS": "0"})

    s1, src1 = resolve_cache_secret(
        response_cache_secret="dedicated",
        text_hash_salt="salt",
    )
    assert s1 == b"dedicated" and src1 == "response_cache_secret"

    s2, src2 = resolve_cache_secret(response_cache_secret=None, text_hash_salt="salt")
    assert s2 == b"salt" and src2 == "text_hash_salt"

    s3, src3 = resolve_cache_secret(response_cache_secret=None, text_hash_salt=None)
    assert len(s3) == 32 and src3 == "ephemeral"

    assert should_bypass_cache("no-store") is True
    assert should_bypass_cache("max-age=0, No-Store") is True
    assert should_bypass_cache("no-cache") is False
    assert should_bypass_cache(None) is False


def test_cache_disabled_leaves_behavior_unchanged(stub_settings: Settings) -> None:
    assert stub_settings.response_cache_enabled is False
    with TestClient(create_app(stub_settings)) as client:
        r1 = client.post("/v1/route", json={"text": "my card is blocked", "model": "tuned"})
        assert r1.status_code == 200
        assert "x-cache" not in r1.headers
        r2 = client.post("/v1/route", json={"text": "my card is blocked", "model": "tuned"})
        assert r2.status_code == 200
        assert "x-cache" not in r2.headers


def test_route_cache_hit_miss_fresh_ids_feedback_and_isolation(
    stub_settings: Settings,
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "cache_route.db"
    cfg = _cache_settings(
        stub_settings,
        feedback_storage="sqlite",
        sqlite_path=db_path,
        cors_origins=("http://localhost:5173",),
    )
    app = create_app(cfg)
    with TestClient(app) as client:
        engine = app.state.engine
        orig_predict = engine.predict_logits
        calls: list[tuple[str, list[str]]] = []

        def _counting_predict(texts: list[str], model: str = "tuned") -> object:
            calls.append((model, list(texts)))
            return orig_predict(texts, model=model)

        engine.predict_logits = _counting_predict  # type: ignore[method-assign]

        # First call -> MISS.
        r1 = client.post(
            "/v1/route",
            json={"text": "my card was swallowed", "model": "tuned"},
            headers={"Origin": "http://localhost:5173"},
        )
        assert r1.status_code == 200
        assert r1.headers["x-cache"] == "MISS"
        assert "x-cache" in r1.headers.get("access-control-expose-headers", "").lower()
        body1 = RouteResponse.model_validate(r1.json())
        assert len(calls) == 1

        # Identical second call -> HIT, zero new inference, fresh request_id.
        r2 = client.post(
            "/v1/route",
            json={"text": "my card was swallowed", "model": "tuned"},
        )
        assert r2.status_code == 200
        assert r2.headers["x-cache"] == "HIT"
        body2 = RouteResponse.model_validate(r2.json())
        assert len(calls) == 1
        assert body2.request_id != body1.request_id
        assert body2.latency_ms != body1.latency_ms
        assert body2.latency_ms >= 0.0
        assert r2.headers["x-request-id"] == body2.request_id
        assert body2.predicted_intent == body1.predicted_intent
        assert body2.action == body1.action
        assert body2.risk_tier == body1.risk_tier
        assert body2.queue == body1.queue
        assert body2.signals == body1.signals
        assert body2.reason_codes == body1.reason_codes
        assert body2.runtime_used == body1.runtime_used

        # Feedback works on the cache-hit request_id (row persisted).
        fb = client.post(
            "/v1/feedback",
            json={"request_id": body2.request_id, "feedback_type": "confirm"},
        )
        assert fb.status_code in (200, 201)

        # No lossy text normalization: casing and trailing space miss.
        r_case = client.post(
            "/v1/route",
            json={"text": "My card was swallowed", "model": "tuned"},
        )
        assert r_case.headers["x-cache"] == "MISS"
        r_ws = client.post(
            "/v1/route",
            json={"text": "my card was swallowed ", "model": "tuned"},
        )
        assert r_ws.headers["x-cache"] == "MISS"

        # Model isolation.
        r_base = client.post(
            "/v1/route",
            json={"text": "my card was swallowed", "model": "baseline"},
        )
        assert r_base.headers["x-cache"] == "MISS"

        # Cache-Control: no-store bypasses lookup and storage.
        before = len(calls)
        r_bypass = client.post(
            "/v1/route",
            json={"text": "my card was swallowed", "model": "tuned"},
            headers={"Cache-Control": "no-store"},
        )
        assert r_bypass.status_code == 200
        assert r_bypass.headers["x-cache"] == "BYPASS"
        assert len(calls) == before + 1

        # Policy overlay PUT rotates policy_version -> MISS; DELETE resets -> MISS.
        assert (
            client.put(
                "/v1/policy",
                json={"model": "tuned", "tier_thresholds": {"HIGH": {"auto_min_p1": 0.92}}},
            ).status_code
            == 200
        )
        r_after_put = client.post(
            "/v1/route",
            json={"text": "my card was swallowed", "model": "tuned"},
        )
        assert r_after_put.headers["x-cache"] == "MISS"

        assert client.delete("/v1/policy?model=tuned").status_code == 204
        r_after_del = client.post(
            "/v1/route",
            json={"text": "my card was swallowed", "model": "tuned"},
        )
        assert r_after_del.headers["x-cache"] == "MISS"

        # Non-2xx validation error is not cached.
        r_bad = client.post("/v1/route", json={"text": "   ", "model": "tuned"})
        assert r_bad.status_code == 422
        assert "x-cache" not in r_bad.headers

        # CORS preflight allows Cache-Control so browsers can send no-store cross-origin.
        r_preflight = client.options(
            "/v1/route",
            headers={
                "Origin": "http://localhost:5173",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "Content-Type, Cache-Control",
            },
        )
        assert r_preflight.status_code == 200
        assert "cache-control" in r_preflight.headers.get("access-control-allow-headers", "").lower()

        # Metrics track hit/miss/bypass with low-cardinality labels and no raw text.
        metrics_body = client.get("/metrics").text
        assert 'intentfit_response_cache_requests_total{endpoint="route",result="hit"}' in metrics_body
        assert 'intentfit_response_cache_requests_total{endpoint="route",result="miss"}' in metrics_body
        assert 'intentfit_response_cache_requests_total{endpoint="route",result="bypass"}' in metrics_body
        assert "my card was swallowed" not in metrics_body


def test_compare_cache_hit_policy_invalidation_and_tuned_only_feedback(
    stub_settings: Settings,
    tmp_path: Path,
) -> None:
    cfg = _cache_settings(
        stub_settings,
        feedback_storage="sqlite",
        sqlite_path=tmp_path / "cache_compare.db",
    )
    app = create_app(cfg)
    with TestClient(app) as client:
        engine = app.state.engine
        orig_predict = engine.predict_logits
        calls = 0

        def _counting_predict(texts: list[str], model: str = "tuned") -> object:
            nonlocal calls
            calls += 1
            return orig_predict(texts, model=model)

        engine.predict_logits = _counting_predict  # type: ignore[method-assign]

        r1 = client.post("/v1/compare", json={"text": "transfer failed yesterday"})
        assert r1.status_code == 200
        assert r1.headers["x-cache"] == "MISS"
        c1 = CompareResponse.model_validate(r1.json())
        assert calls == 2

        r2 = client.post("/v1/compare", json={"text": "transfer failed yesterday"})
        assert r2.status_code == 200
        assert r2.headers["x-cache"] == "HIT"
        c2 = CompareResponse.model_validate(r2.json())
        assert calls == 2
        assert c2.tuned.request_id != c1.tuned.request_id
        assert c2.baseline.request_id != c1.baseline.request_id
        assert c2.tuned.latency_ms != c1.tuned.latency_ms
        assert c2.baseline.latency_ms != c1.baseline.latency_ms
        assert c2.baseline.latency_ms == c2.tuned.latency_ms
        assert c2.baseline.latency_ms >= 0.0
        assert c2.delta_flags == c1.delta_flags

        # Feedback works on tuned hit request_id, not baseline.
        assert (
            client.post(
                "/v1/feedback",
                json={"request_id": c2.tuned.request_id, "feedback_type": "confirm"},
            ).status_code
            in (200, 201)
        )
        assert (
            client.post(
                "/v1/feedback",
                json={"request_id": c2.baseline.request_id, "feedback_type": "confirm"},
            ).status_code
            == 404
        )

        # Mutating baseline policy invalidates compare cache.
        assert (
            client.put(
                "/v1/policy",
                json={"model": "baseline", "tier_thresholds": {"LOW": {"auto_min_p1": 0.75}}},
            ).status_code
            == 200
        )
        r3 = client.post("/v1/compare", json={"text": "transfer failed yesterday"})
        assert r3.headers["x-cache"] == "MISS"
        assert calls == 4

        # Cache-Control: no-store bypasses compare cache.
        r4 = client.post(
            "/v1/compare",
            json={"text": "transfer failed yesterday"},
            headers={"Cache-Control": "no-store"},
        )
        assert r4.headers["x-cache"] == "BYPASS"
        assert calls == 6

        # DB contains no raw text.
        raw_db = (tmp_path / "cache_compare.db").read_bytes()
        assert b"transfer failed yesterday" not in raw_db


def test_response_cache_lru_ttl_and_privacy_hygiene(
    stub_settings: Settings,
) -> None:
    now = [100.0]
    cache = ResponseCache(
        enabled=True,
        max_entries=2,
        ttl_seconds=10.0,
        secret=b"unit-test-hmac-key",
        secret_source="response_cache_secret",
        clock=lambda: now[0],
    )
    k1 = cache.build_route_key(
        contract_version="1.1.0",
        model="tuned",
        model_version="v1",
        policy_version="p1",
        runtime_mode="stub",
        text="PRIVATE_USER_PHRASE_ONE",
    )
    k2 = cache.build_route_key(
        contract_version="1.1.0",
        model="tuned",
        model_version="v1",
        policy_version="p1",
        runtime_mode="stub",
        text="PRIVATE_USER_PHRASE_TWO",
    )
    k3 = cache.build_route_key(
        contract_version="1.1.0",
        model="tuned",
        model_version="v1",
        policy_version="p1",
        runtime_mode="stub",
        text="PRIVATE_USER_PHRASE_THREE",
    )

    assert cache.set(k1, {"v": 1}) == 0
    assert cache.set(k2, {"v": 2}) == 0
    # Touch k1 so k2 becomes least-recently-used.
    assert cache.get(k1) == {"v": 1}
    assert cache.set(k3, {"v": 3}) == 1
    assert len(cache) == 2
    assert cache.get(k2) is None
    assert cache.get(k1) == {"v": 1}
    assert cache.get(k3) == {"v": 3}

    # TTL expiry.
    now[0] += 11.0
    assert cache.get(k1) is None
    assert cache.get(k3) is None

    # Invalidate advances epoch and blocks stale in-flight writes.
    stale_epoch = cache.epoch
    cache.invalidate()
    assert cache.epoch == stale_epoch + 1
    assert cache.set(k1, {"v": 99}, expected_epoch=stale_epoch) == 0
    assert cache.get(k1) is None

    # Repr never leaks text or secret.
    cache_repr = repr(cache)
    assert "PRIVATE_USER_PHRASE" not in cache_repr
    assert "unit-test-hmac-key" not in cache_repr

    # Structured log formatter strips response_cache_secret.
    formatter = _JsonLogFormatter()
    rec = logging.LogRecord(
        name="intentfit.backend",
        level=logging.INFO,
        pathname="x.py",
        lineno=1,
        msg="cache.test",
        args=(),
        exc_info=None,
    )
    rec.fields = {"cache_status": "hit", "response_cache_secret": "REDACTED_CACHE_KEY_VALUE"}
    logged = json.loads(formatter.format(rec))
    assert logged["cache_status"] == "hit"
    assert "response_cache_secret" not in logged

    # App-level eviction counter increments when LRU bound is hit.
    # Attach a handler directly because intentfit.backend sets propagate=False.
    evict_cfg = _cache_settings(stub_settings, response_cache_max_entries=1)
    captured_logs: list[str] = []

    class _ListHandler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            captured_logs.append(formatter.format(record))

    handler = _ListHandler()
    backend_logger = logging.getLogger("intentfit.backend")
    backend_logger.addHandler(handler)
    try:
        with TestClient(create_app(evict_cfg)) as client:
            client.post("/v1/route", json={"text": "PRIVATE_FIRST_TEXT", "model": "tuned"})
            client.post("/v1/route", json={"text": "PRIVATE_SECOND_TEXT", "model": "tuned"})
            metrics_body = client.get("/metrics").text
    finally:
        backend_logger.removeHandler(handler)

    assert "intentfit_response_cache_evictions_total 1.0" in metrics_body
    assert len(captured_logs) > 0
    combined_logs = "\n".join(captured_logs)
    assert "PRIVATE_FIRST_TEXT" not in combined_logs
    assert "PRIVATE_SECOND_TEXT" not in combined_logs
