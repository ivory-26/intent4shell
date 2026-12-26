"""Tests for FastAPI scaffold, health/readiness, CORS, request IDs, and schemas."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path

from typing import get_args

import pytest
from fastapi.testclient import TestClient
from pydantic import BaseModel, ValidationError

from backend.app.config import Settings
from backend.app.main import create_app
from backend.app.schemas import (
    ActiveModelManifest,
    BatchResponse,
    CompareResponse,
    ErrorEnvelope,
    FeedbackRequest,
    HealthResponse,
    IntentLabel,
    RouteResponse,
    RoutingPolicy,
    Top3Item,
)
from backend.app.telemetry import _JsonLogFormatter

CONTRACTS_DIR = Path(__file__).resolve().parents[2] / "contracts"
REQ_ID_RE = re.compile(r"^req_[0-9a-f]{16}$")


def test_settings_from_env_and_validation() -> None:
    cfg = Settings.from_env(
        {
            "INFERENCE_STUB": "true",
            "RUNTIME_MODE": "onnx_int8",
            "CORS_ORIGINS": "http://localhost:3000, https://intentfit.example",
            "FEEDBACK_STORAGE": "disabled",
            "MAX_TEXT_LEN": "1000",
        }
    )
    assert cfg.inference_stub is True
    assert cfg.runtime_mode == "onnx_int8"
    assert cfg.cors_origins == ("http://localhost:3000", "https://intentfit.example")
    assert cfg.feedback_storage == "disabled"
    assert cfg.max_text_len == 1000

    with pytest.raises(ValueError, match="explicit origins"):
        Settings.from_env({"CORS_ORIGINS": "*"})

    with pytest.raises(ValueError, match="boolean"):
        Settings.from_env({"INFERENCE_STUB": "maybe"})


def test_healthz_and_readyz_lifecycle(stub_settings: Settings) -> None:
    app = create_app(stub_settings)

    # Before lifespan warmup, /readyz must return 503 with ErrorEnvelope.
    unwarmed = TestClient(app)
    r_ready_before = unwarmed.get("/readyz")
    assert r_ready_before.status_code == 503
    err = ErrorEnvelope.model_validate(r_ready_before.json())
    assert err.error.code == "NOT_READY"
    assert err.error.details["reasons"]
    assert REQ_ID_RE.match(err.error.request_id)

    # Inside lifespan, startup warms both models and /readyz flips to 200.
    with TestClient(app) as client:
        r_health = client.get("/healthz")
        assert r_health.status_code == 200
        health = HealthResponse.model_validate(r_health.json())
        assert health.status == "ok"
        assert health.runtime_mode == "stub"
        assert health.models_loaded == ["baseline", "tuned"]
        assert health.active_precision == "stub"
        assert health.contract_version == "1.2.0"
        assert health.feedback_storage == "disabled"
        assert health.micro_batching is False
        assert health.otel_enabled is False
        assert health.commit_sha == "testsha01"
        assert REQ_ID_RE.match(r_health.headers["X-Request-ID"])

        r_ready = client.get("/readyz")
        assert r_ready.status_code == 200
        ready = r_ready.json()
        assert ready["status"] == "ready"
        assert ready["checks"]["models_warm"] is True
        assert ready["checks"]["models_loaded"] == ["baseline", "tuned"]


def test_docs_public_and_can_be_disabled(stub_settings: Settings) -> None:
    with TestClient(create_app(stub_settings)) as client:
        assert client.get("/docs").status_code == 200
        openapi = client.get("/openapi.json")
        assert openapi.status_code == 200
        assert openapi.json()["info"]["version"] == "1.2.0"

    disabled = stub_settings.model_copy(update={"docs_enabled": False})
    with TestClient(create_app(disabled)) as client:
        r_docs = client.get("/docs")
        assert r_docs.status_code == 404
        docs_err = ErrorEnvelope.model_validate(r_docs.json())
        assert docs_err.error.code == "NOT_FOUND"
        assert r_docs.headers["X-Request-ID"] == docs_err.error.request_id
        assert client.get("/openapi.json").status_code == 404


def test_unmatched_routes_use_error_envelope_and_bounded_metric_label(
    stub_settings: Settings,
) -> None:
    app = create_app(stub_settings)
    secret_path = "/does/not/exist/user-token-12345"
    with TestClient(app) as client:
        r_404 = client.get(secret_path)
        assert r_404.status_code == 404
        err_404 = ErrorEnvelope.model_validate(r_404.json())
        assert err_404.error.code == "NOT_FOUND"
        assert REQ_ID_RE.match(err_404.error.request_id)
        assert r_404.headers["X-Request-ID"] == err_404.error.request_id

        r_405 = client.post("/healthz")
        assert r_405.status_code == 405
        err_405 = ErrorEnvelope.model_validate(r_405.json())
        assert REQ_ID_RE.match(err_405.error.request_id)
        assert r_405.headers["X-Request-ID"] == err_405.error.request_id

    route_labels = set()
    for metric in app.state.metrics.registry.collect():
        if metric.name == "intentfit_http_requests":
            for sample in metric.samples:
                if "route" in sample.labels:
                    route_labels.add(sample.labels["route"])
    assert "unmatched" in route_labels
    assert secret_path not in route_labels


def test_cors_and_request_id_echo(stub_settings: Settings) -> None:
    with TestClient(create_app(stub_settings)) as client:
        rid = "req_0123456789abcdef"
        r = client.get(
            "/healthz",
            headers={"Origin": "http://localhost:3000", "X-Request-ID": rid},
        )
        assert r.status_code == 200
        assert r.headers["X-Request-ID"] == rid
        assert r.headers["access-control-allow-origin"] == "http://localhost:3000"
        assert "access-control-allow-credentials" not in r.headers

        r_disallowed = client.get("/healthz", headers={"Origin": "https://evil.example"})
        assert "access-control-allow-origin" not in r_disallowed.headers


def test_validation_error_never_echoes_user_input(stub_settings: Settings) -> None:
    app = create_app(stub_settings)

    class SecretBody(BaseModel):
        text: str

    @app.post("/_test_echo_guard")
    def _echo_guard(body: SecretBody) -> dict[str, str]:
        return {"ok": body.text}

    secret_text = "SENSITIVE_CUSTOMER_SSN_999_00_1111"
    with TestClient(app) as client:
        r = client.post("/_test_echo_guard", json={"text": 12345, "extra": secret_text})
        # Also test wrong type on text containing sensitive data in list/dict.
        r2 = client.post("/_test_echo_guard", json={"text": [secret_text]})
        assert r.status_code == 422
        assert r2.status_code == 422
        assert secret_text not in r2.text
        parsed = ErrorEnvelope.model_validate(r2.json())
        assert parsed.error.code == "VALIDATION_ERROR"
        assert REQ_ID_RE.match(parsed.error.request_id)


def test_structured_log_strips_forbidden_pii_keys() -> None:
    formatter = _JsonLogFormatter()
    record = logging.LogRecord(
        name="intentfit.backend",
        level=logging.INFO,
        pathname="x.py",
        lineno=1,
        msg="route.ok",
        args=(),
        exc_info=None,
    )
    record.fields = {
        "action": "AUTO_ROUTE",
        "text": "my private card number",
        "note": "private override note",
        "latency_ms": 12.5,
    }
    output = json.loads(formatter.format(record))
    assert output["action"] == "AUTO_ROUTE"
    assert output["latency_ms"] == 12.5
    assert "text" not in output
    assert "note" not in output


def test_contract_mocks_validate_against_pydantic_schemas() -> None:
    mocks = CONTRACTS_DIR / "mocks"
    HealthResponse.model_validate_json((mocks / "healthz.sample.json").read_text("utf-8"))
    RouteResponse.model_validate_json((mocks / "route_response.sample.json").read_text("utf-8"))
    CompareResponse.model_validate_json((mocks / "compare_response.sample.json").read_text("utf-8"))
    BatchResponse.model_validate_json((mocks / "batch_response.sample.json").read_text("utf-8"))
    ActiveModelManifest.model_validate_json((mocks / "active_model.mock.json").read_text("utf-8"))
    RoutingPolicy.model_validate_json((CONTRACTS_DIR / "routing_policy.json").read_text("utf-8"))


def test_intent_label_enum_matches_contract_and_rejects_invalid() -> None:
    label_map = json.loads((CONTRACTS_DIR / "label_map.json").read_text("utf-8"))
    contract_labels = set(label_map["id2label"].values())
    schema_labels = set(get_args(IntentLabel))
    assert schema_labels == contract_labels
    assert len(schema_labels) == 77

    # Exact quirky strings must pass verbatim.
    FeedbackRequest(
        request_id="req_0123456789abcdef",
        feedback_type="override",
        corrected_intent="Refund_not_showing_up",
    )
    Top3Item(
        intent="reverted_card_payment?",
        probability=0.5,
        queue_id="card_payments",
        risk_tier="MEDIUM",
    )

    # Normalized or unknown labels must fail validation.
    with pytest.raises(ValidationError):
        FeedbackRequest(
            request_id="req_0123456789abcdef",
            feedback_type="override",
            corrected_intent="refund_not_showing_up",  # type: ignore[arg-type]
        )
    with pytest.raises(ValidationError):
        Top3Item(
            intent="not_a_real_intent",  # type: ignore[arg-type]
            probability=0.5,
            queue_id="card_payments",
            risk_tier="MEDIUM",
        )
    sample_route = json.loads((CONTRACTS_DIR / "mocks" / "route_response.sample.json").read_text("utf-8"))
    sample_route["predicted_intent"] = "not_a_real_intent"
    with pytest.raises(ValidationError):
        RouteResponse.model_validate(sample_route)


def test_active_model_manifest_requires_candidate_metric_keys() -> None:
    raw = json.loads((CONTRACTS_DIR / "mocks" / "active_model.mock.json").read_text("utf-8"))
    missing_metrics = json.loads(json.dumps(raw))
    del missing_metrics["candidates"]["int8"]["metrics"]
    with pytest.raises(ValidationError):
        ActiveModelManifest.model_validate(missing_metrics)

    missing_gate_field = json.loads(json.dumps(raw))
    del missing_gate_field["candidates"]["fp32"]["gate_result"]["macro_f1_drop"]
    with pytest.raises(ValidationError):
        ActiveModelManifest.model_validate(missing_gate_field)

    null_allowed = json.loads(json.dumps(raw))
    null_allowed["candidates"]["int8"]["metrics"] = None
    null_allowed["candidates"]["int8"]["gate_result"] = None
    null_allowed["parity_gate"]["macro_f1_drop"] = None
    null_allowed["parity_gate"]["ece_increase"] = None
    ActiveModelManifest.model_validate(null_allowed)


def test_dockerfiles_follow_prod_and_bench_contract() -> None:
    backend_dir = Path(__file__).resolve().parents[1]
    prod_df = (backend_dir / "Dockerfile").read_text(encoding="utf-8")
    bench_df = (backend_dir / "Dockerfile.bench").read_text(encoding="utf-8")

    assert "FROM python:3.11-slim" in prod_df
    assert "USER app" in prod_df
    assert "requirements.prod.txt" in prod_df
    assert "requirements.bench.txt" not in prod_df
    assert "pip install" in prod_df and "torch" not in prod_df.lower().replace(
        "no torch/transformers", ""
    )

    assert "FROM python:3.11-slim" in bench_df
    assert "https://download.pytorch.org/whl/cpu" in bench_df
    assert "requirements.bench.txt" in bench_df
    assert (backend_dir / ".dockerignore").is_file()
