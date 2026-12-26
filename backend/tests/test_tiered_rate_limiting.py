"""Tests for composite per-client tiered rate limiting, quota headers, and bounded maps."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from backend.app.clients_store import ApiClientStore
from backend.app.config import Settings
from backend.app.main import create_app
from backend.app.middleware import RateLimiter, apply_rate_limit_headers
from backend.app.schemas import ErrorEnvelope
from fastapi import Response

PEPPER = "unit-test-rl-pepper-value-32byte"


def test_composite_rate_limiter_isolation_refunds_tiers_and_bounds() -> None:
    # Per-client isolation on shared IP: exhausting client A does not drain IP/global or block B.
    limiter = RateLimiter(
        enabled=True,
        per_ip_rps=0.001,
        per_ip_burst=4,
        global_rps=0.001,
        global_burst=4,
        client_rps=0.001,
        client_burst=2,
        admin_rps=0.001,
        admin_burst=3,
        viewer_rps=0.001,
        viewer_burst=1,
    )
    a1 = limiter.check("10.0.0.1", client_id="cli_a", role="member")
    a2 = limiter.check("10.0.0.1", client_id="cli_a", role="member")
    a3 = limiter.check("10.0.0.1", client_id="cli_a", role="member")
    assert (a1.allowed, a1.limit, a1.remaining) == (True, 2, 1)
    assert (a2.allowed, a2.limit, a2.remaining) == (True, 2, 0)
    assert (a3.allowed, a3.scope, a3.remaining) == (False, "client", 0)
    assert a3.retry_after >= 1

    # Client B on same IP still succeeds with its own full burst=2 (IP still has 2 tokens).
    b1 = limiter.check("10.0.0.1", client_id="cli_b", role="member")
    assert (b1.allowed, b1.limit, b1.remaining) == (True, 2, 1)

    # Viewer tier has burst=1; second request rejected with scope=client.
    v1 = limiter.check("10.0.0.2", client_id="cli_v", role="viewer")
    v2 = limiter.check("10.0.0.2", client_id="cli_v", role="viewer")
    assert (v1.allowed, v1.limit) == (True, 1)
    assert (v2.allowed, v2.scope) == (False, "client")

    # Role change immediately updates the existing client bucket tier.
    role_limiter = RateLimiter(
        enabled=True,
        per_ip_rps=0.001,
        per_ip_burst=10,
        global_rps=0.001,
        global_burst=10,
        client_rps=0.001,
        client_burst=3,
        viewer_rps=0.001,
        viewer_burst=1,
    )
    first = role_limiter.check("10.0.0.3", client_id="cli_r", role="member")
    assert (first.allowed, first.limit, first.remaining) == (True, 3, 2)
    downgraded = role_limiter.check("10.0.0.3", client_id="cli_r", role="viewer")
    assert (downgraded.allowed, downgraded.limit, downgraded.remaining) == (True, 1, 0)

    # Refund test: global rejection refunds both client and IP tokens atomically.
    g_limiter = RateLimiter(
        enabled=True,
        per_ip_rps=0.001,
        per_ip_burst=5,
        global_rps=0.001,
        global_burst=1,
        client_rps=0.001,
        client_burst=5,
    )
    assert g_limiter.check("10.0.0.1", client_id="cli_x", role="member").allowed is True
    g_rej = g_limiter.check("10.0.0.2", client_id="cli_y", role="member")
    assert (g_rej.allowed, g_rej.scope) == (False, "global")
    # cli_y's client token and 10.0.0.2's IP token must have been refunded to full capacity (5).
    assert g_limiter._per_client["cli_y"].tokens == 5.0

    # Refund test: global rejection refunds anonymous IP token atomically.
    ip_limiter = RateLimiter(
        enabled=True,
        per_ip_rps=0.001,
        per_ip_burst=5,
        global_rps=0.001,
        global_burst=1,
    )
    assert ip_limiter.check("10.0.0.9").allowed is True
    ip_rej = ip_limiter.check("10.0.0.10")
    assert (ip_rej.allowed, ip_rej.scope) == (False, "global")
    assert ip_limiter._per_ip["10.0.0.10"].tokens == 5.0

    # Bounded bucket maps evict oldest entries.
    bounded = RateLimiter(enabled=True, max_ips=64, max_clients=64)
    for i in range(100):
        bounded.check(f"10.0.1.{i}")
        bounded.check(f"10.0.1.{i}", client_id=f"cli_{i}", role="member")
    assert len(bounded._per_ip) == 64
    assert len(bounded._per_client) == 64

    # Disabled limiter emits no headers.
    off = RateLimiter(enabled=False)
    off_dec = off.check("10.0.0.1", client_id="cli_a", role="member")
    assert (off_dec.allowed, off_dec.scope) == (True, "none")
    resp = Response()
    apply_rate_limit_headers(resp, off_dec)
    assert "RateLimit-Limit" not in resp.headers


def test_http_per_client_rate_limiting_headers_cors_and_metrics(
    stub_settings: Settings,
    tmp_path: Path,
) -> None:
    cfg = stub_settings.model_copy(
        update={
            "feedback_storage": "sqlite",
            "sqlite_path": tmp_path / "rl.db",
            "auth_enabled": True,
            "api_key_pepper": PEPPER,
            "rate_limit_enabled": True,
            "rate_limit_per_ip_rps": 0.001,
            "rate_limit_per_ip_burst": 10,
            "rate_limit_global_rps": 0.001,
            "rate_limit_global_burst": 20,
            "rate_limit_client_rps": 0.001,
            "rate_limit_client_burst": 2,
            "rate_limit_admin_rps": 0.001,
            "rate_limit_admin_burst": 5,
            "cors_origins": ("http://localhost:5173",),
        }
    )
    app = create_app(cfg)
    with TestClient(app) as client:
        cstore: ApiClientStore = app.state.client_store
        rec_a, key_a = cstore.create_client(name="Client A", role="member", pepper=PEPPER)
        rec_b, key_b = cstore.create_client(name="Client B", role="member", pepper=PEPPER)
        rec_adm, key_adm = cstore.create_client(name="Admin", role="admin", pepper=PEPPER)

        # Client A succeeds twice, then hits 429 with scope=client.
        r1 = client.post(
            "/v1/route",
            json={"text": "card lost"},
            headers={"X-API-Key": key_a, "Origin": "http://localhost:5173"},
        )
        assert r1.status_code == 200
        assert r1.headers["ratelimit-limit"] == "2"
        assert r1.headers["ratelimit-remaining"] == "1"
        assert "ratelimit-reset" in r1.headers
        exposed = r1.headers.get("access-control-expose-headers", "").lower()
        for hdr in ("ratelimit-limit", "ratelimit-remaining", "ratelimit-reset", "retry-after"):
            assert hdr in exposed

        r2 = client.post("/v1/route", json={"text": "card lost"}, headers={"X-API-Key": key_a})
        assert r2.status_code == 200
        assert r2.headers["ratelimit-remaining"] == "0"

        r3 = client.post("/v1/route", json={"text": "card lost"}, headers={"X-API-Key": key_a})
        assert r3.status_code == 429
        assert r3.headers["ratelimit-limit"] == "2"
        assert r3.headers["ratelimit-remaining"] == "0"
        assert int(r3.headers["retry-after"]) >= 1
        assert ErrorEnvelope.model_validate(r3.json()).error.code == "RATE_LIMITED"
        # No raw API key or client_id leaked in headers or body.
        assert key_a not in r3.text
        assert rec_a.client_id not in r3.text
        for hval in r3.headers.values():
            assert key_a not in hval
            assert rec_a.client_id not in hval

        # Client B on the same IP is unaffected!
        rb = client.post("/v1/route", json={"text": "card lost"}, headers={"X-API-Key": key_b})
        assert rb.status_code == 200
        assert rb.headers["ratelimit-remaining"] == "1"

        # Metrics track low-cardinality rejections with no client IDs.
        metrics_text = client.get("/metrics", headers={"X-API-Key": key_adm}).text
        assert 'intentfit_rate_limit_rejections_total{role="member",scope="client"} 1.0' in metrics_text
        assert rec_a.client_id not in metrics_text
        assert rec_b.client_id not in metrics_text
        assert rec_adm.client_id not in metrics_text


def test_auth_disabled_rate_limit_headers_and_benchmark_disable(stub_settings: Settings) -> None:
    cfg = stub_settings.model_copy(
        update={
            "rate_limit_enabled": True,
            "rate_limit_per_ip_rps": 0.001,
            "rate_limit_per_ip_burst": 1,
            "rate_limit_global_rps": 0.001,
            "rate_limit_global_burst": 10,
        }
    )
    with TestClient(create_app(cfg)) as client:
        ok = client.post("/v1/route", json={"text": "card lost"})
        assert ok.status_code == 200
        assert ok.headers["ratelimit-limit"] == "1"
        assert ok.headers["ratelimit-remaining"] == "0"

        blocked = client.post("/v1/route", json={"text": "card lost"})
        assert blocked.status_code == 429
        assert "retry-after" in blocked.headers
        assert blocked.headers["ratelimit-remaining"] == "0"

        # X-Forwarded-For must NOT bypass IP limit when TRUST_PROXY_HEADERS=false.
        xff_blocked = client.post(
            "/v1/route",
            json={"text": "card lost"},
            headers={"X-Forwarded-For": "203.0.113.99"},
        )
        assert xff_blocked.status_code == 429

        metrics_text = client.get("/metrics").text
        assert 'intentfit_rate_limit_rejections_total{role="anonymous",scope="ip"} 2.0' in metrics_text

    # Benchmark mode disables limits and omits RateLimit-* headers.
    bench_cfg = stub_settings.model_copy(update={"rate_limit_enabled": False})
    with TestClient(create_app(bench_cfg)) as client_bench:
        r = client_bench.post("/v1/route", json={"text": "card lost"})
        assert r.status_code == 200
        assert "ratelimit-limit" not in r.headers


def test_default_settings_role_tiers_bind_independently(
    stub_settings: Settings,
    tmp_path: Path,
) -> None:
    """Verify shipped defaults enforce admin (50) > member (20) > viewer (10) independently."""
    cfg = stub_settings.model_copy(
        update={
            "feedback_storage": "sqlite",
            "sqlite_path": tmp_path / "rl_defaults.db",
            "auth_enabled": True,
            "api_key_pepper": PEPPER,
            "rate_limit_enabled": True,
        }
    )
    app = create_app(cfg)
    with TestClient(app) as client:
        cstore: ApiClientStore = app.state.client_store
        _, key_viewer = cstore.create_client(name="V", role="viewer", pepper=PEPPER)
        _, key_member_a = cstore.create_client(name="MA", role="member", pepper=PEPPER)
        _, key_member_b = cstore.create_client(name="MB", role="member", pepper=PEPPER)
        _, key_admin = cstore.create_client(name="A", role="admin", pepper=PEPPER)

        rv = client.get("/v1/policy", headers={"X-API-Key": key_viewer})
        assert rv.status_code == 200
        assert rv.headers["ratelimit-limit"] == "10"

        # Exhaust member A's full default burst (20) on the shared IP.
        r_over = None
        for _ in range(30):
            r = client.post("/v1/route", json={"text": "card lost"}, headers={"X-API-Key": key_member_a})
            if r.status_code == 429:
                r_over = r
                break
            assert r.status_code == 200
            assert r.headers["ratelimit-limit"] == "20"
        assert r_over is not None
        assert r_over.status_code == 429
        assert r_over.headers["ratelimit-limit"] == "20"
        assert r_over.headers["ratelimit-remaining"] == "0"

        # Member B on the SAME shared IP still gets full default member quota (20).
        rb = client.post("/v1/route", json={"text": "card lost"}, headers={"X-API-Key": key_member_b})
        assert rb.status_code == 200
        assert rb.headers["ratelimit-limit"] == "20"
        assert int(rb.headers["ratelimit-remaining"]) >= 18

        # Admin default quota (50) > member (20) > viewer (10).
        ra = client.post("/v1/route", json={"text": "card lost"}, headers={"X-API-Key": key_admin})
        assert ra.status_code == 200
        assert ra.headers["ratelimit-limit"] == "50"
        assert int(ra.headers["ratelimit-remaining"]) >= 48
