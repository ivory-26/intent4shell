"""Tests for allowlisted reports/gzip, Prometheus metrics, logs, caps, rate limits, and headers."""

from __future__ import annotations

import gzip
import json
import logging
from pathlib import Path

from fastapi.testclient import TestClient

from backend.app.config import Settings
from backend.app.main import create_app
from backend.app.reports import ReportStore
from backend.app.schemas import ErrorEnvelope
from backend.app.telemetry import _JsonLogFormatter


def _write_reports(artifacts_dir: Path) -> Path:
    reports_dir = artifacts_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    # Plain .json report.
    (reports_dir / "eval_summary.json").write_text(
        json.dumps({"provenance": "illustrative", "accuracy": 0.9}),
        encoding="utf-8",
    )
    # Precompressed .json.gz report (must be preferred when both exist).
    raw_ablation = json.dumps({"provenance": "illustrative", "source": "precompressed"}).encode(
        "utf-8"
    )
    (reports_dir / "ablation_table.json").write_text(
        json.dumps({"provenance": "illustrative", "source": "plain"}),
        encoding="utf-8",
    )
    (reports_dir / "ablation_table.json.gz").write_bytes(gzip.compress(raw_ablation))
    return reports_dir


def test_reports_allowlist_gzip_precompressed_and_traversal_blocked(
    stub_settings: Settings, tmp_path: Path
) -> None:
    reports_dir = _write_reports(stub_settings.artifacts_dir)
    # Outside file for symlink/traversal attempts.
    outside = tmp_path / "escape.json"
    outside.write_text('{"secret_leak": true}', encoding="utf-8")

    # Symlink escaping reports_dir must be ignored by ReportStore.
    try:
        (reports_dir / "k6_summary.json").symlink_to(outside)
    except OSError:
        pass

    with TestClient(create_app(stub_settings)) as client:
        # Uncompressed plain JSON.
        r_plain = client.get("/v1/reports/eval_summary", headers={"Accept-Encoding": "identity"})
        assert r_plain.status_code == 200
        assert r_plain.headers.get("content-encoding") is None
        assert "accept-encoding" in r_plain.headers.get("vary", "").lower()
        assert r_plain.json()["accuracy"] == 0.9

        # Gzipped on request, but gzip;q=0 must stay uncompressed.
        r_gz = client.get("/v1/reports/eval_summary", headers={"Accept-Encoding": "gzip"})
        assert r_gz.status_code == 200
        assert r_gz.headers["content-encoding"] == "gzip"
        assert r_gz.json()["accuracy"] == 0.9

        r_q0 = client.get("/v1/reports/eval_summary", headers={"Accept-Encoding": "gzip;q=0"})
        assert r_q0.status_code == 200
        assert r_q0.headers.get("content-encoding") is None

        # Precompressed .json.gz preferred over plain .json.
        r_pre = client.get("/v1/reports/ablation_table", headers={"Accept-Encoding": "gzip"})
        assert r_pre.status_code == 200
        assert r_pre.json()["source"] == "precompressed"

        # Unknown, missing, traversal, and prototype-pollution keys -> 404 ErrorEnvelope.
        for bad_name in (
            "missing_report",
            "training_log",
            "__proto__",
            "constructor",
            "prototype",
            "..%2Fescape",
            "k6_summary",
        ):
            r_bad = client.get(f"/v1/reports/{bad_name}")
            assert r_bad.status_code == 404, bad_name
            assert ErrorEnvelope.model_validate(r_bad.json()).error.code == "NOT_FOUND"

    # Direct store lookup rejects traversal/prototype keys.
    store = ReportStore()
    store.load(reports_dir)
    assert store.get("../eval_summary") is None
    assert store.get("__proto__") is None


def test_metrics_catalog_contains_all_required_series_and_low_cardinality(
    stub_settings: Settings,
) -> None:
    cfg = stub_settings.model_copy(update={"feedback_storage": "sqlite"})
    with TestClient(create_app(cfg)) as client:
        r_route = client.post("/v1/route", json={"text": "card not working"})
        assert r_route.status_code == 200
        rid = r_route.json()["request_id"]
        assert (
            client.post("/v1/feedback", json={"request_id": rid, "feedback_type": "confirm"})
            .status_code
            == 200
        )

        # Send a 40-item batch so inference_batch_size records real chunk sizes (32 and 8).
        assert (
            client.post(
                "/v1/route/batch",
                json={"items": [{"id": f"b{i}", "text": "sample"} for i in range(40)]},
            ).status_code
            == 200
        )

        # Hit unknown path to confirm unmatched route label stays bounded.
        assert client.get("/random-probe-path-999").status_code == 404

        r_metrics = client.get("/metrics")
        assert r_metrics.status_code == 200
        assert "text/plain" in r_metrics.headers["content-type"]
        body = r_metrics.text

    # Batch size histogram must have observed actual chunk sizes (32 + 8 + 1 from /v1/route = 41).
    assert 'intentfit_inference_batch_size_count{model="tuned"} 3.0' in body
    assert 'intentfit_inference_batch_size_sum{model="tuned"} 41.0' in body
    assert 'intentfit_inference_queue_wait_seconds_count{model="tuned"} 3.0' in body

    for metric_name in (
        "intentfit_service_ready",
        "intentfit_models_loaded",
        "intentfit_http_requests_total",
        "intentfit_http_request_duration_seconds",
        "intentfit_routing_actions_total",
        "intentfit_oos_flags_total",
        "intentfit_cross_queue_conflicts_total",
        "intentfit_feedback_events_total",
        "intentfit_store_errors_total",
        "intentfit_inference_batch_size",
        "intentfit_inference_queue_wait_seconds",
        "intentfit_event_loop_lag_seconds",
    ):
        assert metric_name in body, f"Missing metric {metric_name}"

    assert "/random-probe-path-999" not in body
    assert rid not in body
    assert "card not working" not in body


def test_security_headers_and_sanitized_500_middleware(stub_settings: Settings) -> None:
    app = create_app(stub_settings)

    @app.get("/_boom")
    def _boom() -> dict[str, str]:
        local_val = "private_local_data_12345"
        raise RuntimeError(f"boom {local_val}")

    with TestClient(app, raise_server_exceptions=False) as client:
        r_ok = client.get("/healthz")
        assert r_ok.status_code == 200
        assert r_ok.headers["x-content-type-options"] == "nosniff"
        assert r_ok.headers["referrer-policy"] == "strict-origin-when-cross-origin"
        assert r_ok.headers["x-frame-options"] == "DENY"
        assert "permissions-policy" in r_ok.headers
        assert "content-security-policy" in r_ok.headers

        # /docs should omit strict default-src 'none' CSP so Swagger UI loads.
        r_docs = client.get("/docs")
        assert r_docs.status_code == 200
        assert "content-security-policy" not in r_docs.headers

        # Unhandled 500 goes through middleware: ErrorEnvelope + X-Request-ID + security headers.
        r_500 = client.get("/_boom")
        assert r_500.status_code == 500
        err = ErrorEnvelope.model_validate(r_500.json())
        assert err.error.code == "INTERNAL_ERROR"
        assert r_500.headers["X-Request-ID"] == err.error.request_id
        assert r_500.headers["x-content-type-options"] == "nosniff"
        assert "private_local_data_12345" not in r_500.text

    # Sanitized traceback formatter emits only frame locations, never locals or message text.
    formatter = _JsonLogFormatter()
    try:
        marker = "SENSITIVE_LOCAL_MARKER"
        raise ValueError(marker)
    except ValueError as exc:
        rec = logging.LogRecord(
            name="intentfit.backend",
            level=logging.ERROR,
            pathname=__file__,
            lineno=1,
            msg="request.unhandled_error",
            args=(),
            exc_info=(type(exc), exc, exc.__traceback__),
        )
        formatted = formatter.format(rec)
    parsed = json.loads(formatted)
    assert parsed["exc_type"] == "ValueError"
    assert isinstance(parsed["frames"], list) and parsed["frames"]
    assert "SENSITIVE_LOCAL_MARKER" not in formatted


def test_rate_limit_429_json_cap_413_overload_503_and_multipart_caps(
    stub_settings: Settings,
) -> None:
    # Per-IP rate limit -> 429 + Retry-After + CORS headers + known route label.
    rl_cfg = stub_settings.model_copy(
        update={
            "rate_limit_enabled": True,
            "rate_limit_per_ip_burst": 2,
            "rate_limit_per_ip_rps": 0.1,
            "rate_limit_global_burst": 3,
            "rate_limit_global_rps": 0.1,
            "trust_proxy_headers": True,
            "json_body_bytes_default": 1024,
        }
    )
    rl_app = create_app(rl_cfg)
    with TestClient(rl_app) as client:
        h_a = {"Origin": "http://localhost:3000", "X-Forwarded-For": "spoof, 1.1.1.1"}
        h_b = {"Origin": "http://localhost:3000", "X-Forwarded-For": "spoof, 2.2.2.2"}
        assert client.post("/v1/route", headers=h_a, json={"text": "one"}).status_code == 200
        assert client.post("/v1/route", headers=h_a, json={"text": "two"}).status_code == 200
        r_429 = client.post("/v1/route", headers=h_a, json={"text": "three"})
        assert r_429.status_code == 429
        assert ErrorEnvelope.model_validate(r_429.json()).error.code == "RATE_LIMITED"
        assert int(r_429.headers["Retry-After"]) >= 1
        assert r_429.headers["access-control-allow-origin"] == "http://localhost:3000"
        assert "retry-after" in r_429.headers.get("access-control-expose-headers", "").lower()

        # Even after IP A hits 429 repeatedly, global tokens remain available for IP B.
        assert client.post("/v1/route", headers=h_a, json={"text": "four"}).status_code == 429
        assert client.post("/v1/route", headers=h_b, json={"text": "other ip"}).status_code == 200

        metrics_text = client.get("/metrics").text
        assert 'route="/v1/route",status="429"' in metrics_text

    # JSON cap on /v1/route (> json_body_bytes_default) -> 413.
    cap_cfg = stub_settings.model_copy(
        update={"rate_limit_enabled": False, "json_body_bytes_default": 1024}
    )
    with TestClient(create_app(cap_cfg)) as client:
        r_413 = client.post("/v1/route", json={"text": "x" * 1500})
        assert r_413.status_code == 413
        assert ErrorEnvelope.model_validate(r_413.json()).error.code == "PAYLOAD_TOO_LARGE"

        # Excess multipart files (max_files=1) -> clean 422, not 500.
        r_multi = client.post(
            "/v1/route/batch",
            files=[
                ("file", ("a.csv", b"text\nhi\n", "text/csv")),
                ("extra", ("b.csv", b"text\nhi\n", "text/csv")),
            ],
        )
        assert r_multi.status_code == 422
        assert ErrorEnvelope.model_validate(r_multi.json()).error.code == "VALIDATION_ERROR"

    # In-flight saturation -> 503 OVERLOADED.
    overload_cfg = stub_settings.model_copy(
        update={"rate_limit_enabled": False, "max_in_flight_requests": 1}
    )
    app = create_app(overload_cfg)
    with TestClient(app) as client:
        assert app.state.in_flight_limiter.acquire() is True
        try:
            r_503 = client.post("/v1/route", json={"text": "busy"})
            assert r_503.status_code == 503
            assert ErrorEnvelope.model_validate(r_503.json()).error.code == "OVERLOADED"
        finally:
            app.state.in_flight_limiter.release()


def test_report_store_falls_back_on_truncated_empty_and_corrupt_gzip(tmp_path: Path) -> None:
    """Truncated (EOFError), empty (EOFError), or corrupt deflate (zlib.error) .json.gz fall back cleanly."""
    reports_dir = tmp_path / "reports"
    reports_dir.mkdir()

    # Valid fallback plain JSON for eval_summary; truncate a valid gzip stream.
    (reports_dir / "eval_summary.json").write_text(
        json.dumps({"provenance": "illustrative", "source": "plain-fallback"}),
        encoding="utf-8",
    )
    valid_gz = gzip.compress(b'{"provenance":"illustrative","source":"gz"}')
    (reports_dir / "eval_summary.json.gz").write_bytes(valid_gz[:-6])

    # Empty (0-byte) .json.gz raises EOFError in gzip.decompress.
    (reports_dir / "ablation_table.json").write_text(
        json.dumps({"provenance": "illustrative", "source": "empty-gz-fallback"}),
        encoding="utf-8",
    )
    (reports_dir / "ablation_table.json.gz").write_bytes(b"")

    # Corrupt deflate payload with valid gzip header raises zlib.error.
    (reports_dir / "error_taxonomy.json").write_text(
        json.dumps({"provenance": "illustrative", "source": "corrupt-gz-fallback"}),
        encoding="utf-8",
    )
    corrupt_gz = valid_gz[:12] + b"\xff\xff\xff\xff" + valid_gz[16:]
    (reports_dir / "error_taxonomy.json.gz").write_bytes(corrupt_gz)

    warnings: list[str] = []

    class _WarnHandler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            if record.levelno >= logging.WARNING:
                warnings.append(record.getMessage())

    handler = _WarnHandler()
    backend_logger = logging.getLogger("intentfit.backend")
    backend_logger.addHandler(handler)
    try:
        store = ReportStore()
        store.load(reports_dir)
    finally:
        backend_logger.removeHandler(handler)

    assert json.loads(store.get("eval_summary").raw_bytes)["source"] == "plain-fallback"  # type: ignore[union-attr]
    assert json.loads(store.get("ablation_table").raw_bytes)["source"] == "empty-gz-fallback"  # type: ignore[union-attr]
    assert json.loads(store.get("error_taxonomy").raw_bytes)["source"] == "corrupt-gz-fallback"  # type: ignore[union-attr]
    assert len(warnings) == 3
