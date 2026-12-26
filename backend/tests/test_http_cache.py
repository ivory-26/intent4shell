"""Tests for HTTP conditional-GET caching (ETag, If-None-Match, 304, Cache-Control)."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from backend.app.config import Settings
from backend.app.http_cache import (
    compute_etag,
    if_none_match_matches,
    parse_if_none_match,
)
from backend.app.main import create_app
from backend.app.schemas import ErrorEnvelope, PolicyResponse


def _write_sample_report(artifacts_dir: Path) -> bytes:
    reports_dir = artifacts_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    raw = json.dumps({"provenance": "illustrative", "accuracy": 0.91}).encode("utf-8")
    (reports_dir / "eval_summary.json").write_bytes(raw)
    return raw


def test_http_cache_etag_parser_and_weak_comparison() -> None:
    tag = compute_etag(b'{"a":1}')
    assert tag.startswith('"') and tag.endswith('"')
    assert tag == compute_etag(b'{"a":1}')
    assert tag != compute_etag(b'{"a":2}')

    assert parse_if_none_match("*") == ["*"]
    assert parse_if_none_match(f'W/"abc", "def,ghi", {tag}') == [
        'W/"abc"',
        '"def,ghi"',
        tag,
    ]
    assert parse_if_none_match('invalid, "ok", *bad, W/"w1"') == ['"ok"', 'W/"w1"']

    assert if_none_match_matches(tag, tag) is True
    assert if_none_match_matches(f"W/{tag}", tag) is True
    assert if_none_match_matches(tag, f"W/{tag}") is True
    assert if_none_match_matches(f'"other", W/{tag}', tag) is True
    assert if_none_match_matches("*", tag) is True
    assert if_none_match_matches(tag.upper(), tag) is False  # opaque-tag is case-sensitive
    assert if_none_match_matches('"stale"', tag) is False
    assert if_none_match_matches("", tag) is False
    assert if_none_match_matches(None, tag) is False


def test_report_etag_304_raw_and_gzip_variants_and_cache_control(
    stub_settings: Settings,
) -> None:
    raw = _write_sample_report(stub_settings.artifacts_dir)
    with TestClient(create_app(stub_settings)) as client:
        # Raw (identity) representation.
        r_raw = client.get("/v1/reports/eval_summary", headers={"Accept-Encoding": "identity"})
        assert r_raw.status_code == 200
        assert r_raw.content == raw
        assert r_raw.headers.get("content-encoding") is None
        assert "accept-encoding" in r_raw.headers.get("vary", "").lower()
        assert r_raw.headers.get("cache-control") == "public, max-age=300"
        raw_etag = r_raw.headers["etag"]

        # Gzip representation has a distinct strong ETag.
        r_gz = client.get("/v1/reports/eval_summary", headers={"Accept-Encoding": "gzip"})
        assert r_gz.status_code == 200
        assert r_gz.headers.get("content-encoding") == "gzip"
        assert r_gz.headers.get("cache-control") == "public, max-age=300"
        gz_etag = r_gz.headers["etag"]
        assert gz_etag != raw_etag

        # Matching exact, weak, comma-list, and wildcard If-None-Match -> 304 empty body.
        for inm in (raw_etag, f"W/{raw_etag}", f'"other", {raw_etag}', "*"):
            r_304 = client.get(
                "/v1/reports/eval_summary",
                headers={"Accept-Encoding": "identity", "If-None-Match": inm},
            )
            assert r_304.status_code == 304
            assert r_304.content == b""
            assert r_304.headers.get("content-length") in (None, "0")
            assert r_304.headers["etag"] == raw_etag
            assert r_304.headers["cache-control"] == "public, max-age=300"
            assert "accept-encoding" in r_304.headers.get("vary", "").lower()
            assert "x-request-id" in r_304.headers
            assert r_304.headers.get("x-content-type-options") == "nosniff"

        # Gzip 304 omits Content-Encoding so clients do not decompress empty body.
        r_gz_304 = client.get(
            "/v1/reports/eval_summary",
            headers={"Accept-Encoding": "gzip", "If-None-Match": gz_etag},
        )
        assert r_gz_304.status_code == 304
        assert r_gz_304.content == b""
        assert r_gz_304.headers.get("content-length") in (None, "0")
        assert r_gz_304.headers["etag"] == gz_etag
        assert r_gz_304.headers.get("content-encoding") is None

        # Stale ETag or gzip ETag sent with identity returns 200.
        r_stale = client.get(
            "/v1/reports/eval_summary",
            headers={"Accept-Encoding": "identity", "If-None-Match": gz_etag},
        )
        assert r_stale.status_code == 200
        assert r_stale.content == raw

        # Unknown report stays 404 ErrorEnvelope with no ETag.
        r_404 = client.get("/v1/reports/missing_report", headers={"If-None-Match": "*"})
        assert r_404.status_code == 404
        assert "etag" not in r_404.headers
        assert ErrorEnvelope.model_validate(r_404.json()).error.code == "NOT_FOUND"

        # /metrics captures finalized 304 responses.
        metrics_text = client.get("/metrics").text
        assert 'status="304"' in metrics_text

    # Custom max-age setting via Settings.
    custom_cfg = Settings.from_env(
        {
            "INFERENCE_STUB": "true",
            "FEEDBACK_STORAGE": "disabled",
            "ARTIFACTS_DIR": str(stub_settings.artifacts_dir),
            "CONTRACTS_DIR": str(stub_settings.contracts_dir),
            "REPORT_CACHE_MAX_AGE_SECONDS": "0",
        }
    )
    with TestClient(create_app(custom_cfg)) as client_custom:
        r_custom = client_custom.get(
            "/v1/reports/eval_summary", headers={"Accept-Encoding": "identity"}
        )
        assert r_custom.status_code == 200
        assert r_custom.headers["cache-control"] == "public, max-age=0"


def test_policy_etag_rotates_on_overlay_and_reset(stub_settings: Settings) -> None:
    with TestClient(create_app(stub_settings)) as client:
        r_tuned = client.get("/v1/policy?model=tuned")
        assert r_tuned.status_code == 200
        PolicyResponse.model_validate(r_tuned.json())
        assert r_tuned.headers["cache-control"] == "no-cache"
        base_etag = r_tuned.headers["etag"]

        r_baseline = client.get("/v1/policy?model=baseline")
        assert r_baseline.status_code == 200
        assert r_baseline.headers["etag"] != base_etag

        r_304 = client.get("/v1/policy?model=tuned", headers={"If-None-Match": base_etag})
        assert r_304.status_code == 304
        assert r_304.content == b""
        assert r_304.headers.get("content-length") in (None, "0")
        assert r_304.headers["etag"] == base_etag
        assert r_304.headers["cache-control"] == "no-cache"
        assert "x-request-id" in r_304.headers
        assert r_304.headers.get("x-content-type-options") == "nosniff"

        # Applying an overlay rotates ETag; old ETag returns 200, new returns 304.
        r_put = client.put(
            "/v1/policy",
            json={"model": "tuned", "tier_thresholds": {"HIGH": {"auto_min_p1": 0.91}}},
        )
        assert r_put.status_code == 200

        r_after_put_stale = client.get(
            "/v1/policy?model=tuned", headers={"If-None-Match": base_etag}
        )
        assert r_after_put_stale.status_code == 200
        overlay_etag = r_after_put_stale.headers["etag"]
        assert overlay_etag != base_etag

        r_after_put_304 = client.get(
            "/v1/policy?model=tuned", headers={"If-None-Match": f"W/{overlay_etag}"}
        )
        assert r_after_put_304.status_code == 304
        assert r_after_put_304.content == b""

        # Resetting overlay rotates ETag back to base; overlay ETag returns 200.
        r_del = client.delete("/v1/policy?model=tuned")
        assert r_del.status_code == 204

        r_after_reset = client.get(
            "/v1/policy?model=tuned", headers={"If-None-Match": overlay_etag}
        )
        assert r_after_reset.status_code == 200
        assert r_after_reset.headers["etag"] == base_etag


def test_healthz_readyz_no_store_and_cors_etag_headers(stub_settings: Settings) -> None:
    _write_sample_report(stub_settings.artifacts_dir)
    cfg = stub_settings.model_copy(update={"cors_origins": ("http://localhost:5173",)})
    app = create_app(cfg)
    with TestClient(app) as client:
        r_health = client.get("/healthz")
        assert r_health.status_code == 200
        assert r_health.headers.get("cache-control") == "no-store"

        r_ready = client.get("/readyz")
        assert r_ready.status_code == 200
        assert r_ready.headers.get("cache-control") == "no-store"

        # 503 readiness transition must also emit Cache-Control: no-store.
        app.state.ready = False
        app.state.readiness_reasons = ["warming"]
        r_not_ready = client.get("/readyz")
        assert r_not_ready.status_code == 503
        assert r_not_ready.headers.get("cache-control") == "no-store"
        app.state.ready = True
        app.state.readiness_reasons = []

        # CORS exposes ETag and allows If-None-Match in preflight.
        r_cors = client.get(
            "/v1/reports/eval_summary",
            headers={"Origin": "http://localhost:5173", "Accept-Encoding": "identity"},
        )
        assert r_cors.status_code == 200
        exposed = r_cors.headers.get("access-control-expose-headers", "").lower()
        assert "etag" in exposed

        r_preflight = client.options(
            "/v1/reports/eval_summary",
            headers={
                "Origin": "http://localhost:5173",
                "Access-Control-Request-Method": "GET",
                "Access-Control-Request-Headers": "If-None-Match",
            },
        )
        assert r_preflight.status_code == 200
        allowed = r_preflight.headers.get("access-control-allow-headers", "").lower()
        assert "if-none-match" in allowed
