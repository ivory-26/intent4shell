"""Runtime resolution matrix, optional live ONNX parity test, and regression tests for PR nits."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from backend.app.config import Settings
from backend.app.inference import (
    NUM_LABELS,
    InferenceEngine,
    OnnxModelRunner,
    StartupValidationError,
)
from backend.app.main import create_app
from backend.app.schemas import ActiveModelManifest, ErrorEnvelope, RouteResponse, RoutingPolicy
from backend.app.store import PredictionStore

REPO_ROOT = Path(__file__).resolve().parents[2]
CONTRACTS_DIR = REPO_ROOT / "contracts"
LIVE_ARTIFACTS_DIR = REPO_ROOT / "artifacts"
def _has_complete_model_bundle(model_name: str) -> bool:
    model_dir = LIVE_ARTIFACTS_DIR / "models" / model_name
    required_files = (
        model_dir / "active_model.json",
        model_dir / "onnx" / "model_fp32.onnx",
        model_dir / "onnx" / "model_int8.onnx",
        model_dir / "tokenizer" / "tokenizer.json",
        model_dir / "tokenizer" / "tokenizer_config.json",
        model_dir / "tokenizer" / "special_tokens_map.json",
        LIVE_ARTIFACTS_DIR / "policy" / f"routing_policy.{model_name}.json",
    )
    return all(path.is_file() for path in required_files)


HAS_LIVE_ARTIFACTS = _has_complete_model_bundle("tuned") and _has_complete_model_bundle("baseline")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _create_temp_bundle(
    artifacts_dir: Path,
    model_name: str,
    *,
    selected_runtime: str = "onnx_int8",
    create_fp32: bool = True,
    create_int8: bool = True,
    manifest_model_name: str | None = None,
) -> Path:
    model_dir = artifacts_dir / "models" / model_name
    onnx_dir = model_dir / "onnx"
    tok_dir = model_dir / "tokenizer"
    onnx_dir.mkdir(parents=True, exist_ok=True)
    tok_dir.mkdir(parents=True, exist_ok=True)

    if create_fp32:
        (onnx_dir / "model_fp32.onnx").write_bytes(b"fp32-bytes")
    if create_int8:
        (onnx_dir / "model_int8.onnx").write_bytes(b"int8-bytes")

    tok_hashes: dict[str, str] = {}
    for filename in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        payload = f'{{"file":"{filename}"}}'.encode("utf-8")
        (tok_dir / filename).write_bytes(payload)
        tok_hashes[filename] = _sha256_bytes(payload)

    manifest = json.loads((CONTRACTS_DIR / "mocks" / "active_model.mock.json").read_text("utf-8"))
    manifest["model_name"] = manifest_model_name or model_name
    manifest["selected_runtime"] = selected_runtime
    manifest["tokenization"]["tokenizer_files_sha256"] = tok_hashes
    (model_dir / "active_model.json").write_text(json.dumps(manifest), encoding="utf-8")
    return model_dir


@pytest.mark.parametrize(
    ("selected_runtime", "runtime_mode", "create_fp32", "create_int8", "expected_error"),
    [
        ("onnx_int8", "auto", True, False, "Missing onnx_int8 model file"),
        ("onnx_fp32", "auto", False, True, "Missing onnx_fp32 model file"),
        ("onnx_int8", "onnx_fp32", False, True, "Missing onnx_fp32 model file"),
        ("onnx_fp32", "onnx_int8", True, False, "Missing onnx_int8 model file"),
        ("onnx_int8", "pytorch", True, True, "pytorch"),
    ],
)
def test_runtime_resolution_matrix_missing_and_rejected_modes(
    tmp_path: Path,
    selected_runtime: str,
    runtime_mode: str,
    create_fp32: bool,
    create_int8: bool,
    expected_error: str,
) -> None:
    _create_temp_bundle(
        tmp_path,
        "tuned",
        selected_runtime=selected_runtime,
        create_fp32=create_fp32,
        create_int8=create_int8,
    )
    settings = Settings(
        inference_stub=False,
        runtime_mode=runtime_mode,  # type: ignore[arg-type]
        artifacts_dir=tmp_path,
        contracts_dir=CONTRACTS_DIR,
    )
    with pytest.raises(StartupValidationError, match=expected_error):
        OnnxModelRunner("tuned", settings)


def test_runtime_matrix_missing_manifest_and_wrong_model_name(tmp_path: Path) -> None:
    settings = Settings(
        inference_stub=False,
        runtime_mode="auto",
        artifacts_dir=tmp_path,
        contracts_dir=CONTRACTS_DIR,
    )
    with pytest.raises(StartupValidationError, match="Missing required active_model.json"):
        OnnxModelRunner("tuned", settings)

    _create_temp_bundle(tmp_path, "tuned", manifest_model_name="baseline")
    with pytest.raises(StartupValidationError, match="declares model_name='baseline'"):
        OnnxModelRunner("tuned", settings)


def test_required_version_fields_cannot_be_omitted() -> None:
    policy_raw = json.loads((CONTRACTS_DIR / "routing_policy.json").read_text("utf-8"))
    del policy_raw["contract_version"]
    with pytest.raises(ValidationError):
        RoutingPolicy.model_validate(policy_raw)

    manifest_raw = json.loads(
        (CONTRACTS_DIR / "mocks" / "active_model.mock.json").read_text("utf-8")
    )
    for key in ("schema_version", "contract_version"):
        bad = json.loads(json.dumps(manifest_raw))
        del bad[key]
        with pytest.raises(ValidationError):
            ActiveModelManifest.model_validate(bad)


def test_pr_nit_regressions(stub_settings: Settings) -> None:
    # Store validates journal_mode locally (not only via Settings).
    with pytest.raises(ValueError, match="journal_mode"):
        PredictionStore(stub_settings.sqlite_path, journal_mode="INVALID")  # type: ignore[arg-type]

    # Write a sample report to verify Accept-Encoding: * vs gzip;q=0.
    reports_dir = stub_settings.artifacts_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "eval_summary.json").write_text('{"ok": true}', encoding="utf-8")

    with TestClient(create_app(stub_settings)) as client:
        # 405 maps to VALIDATION_ERROR (not INTERNAL_ERROR).
        r_405 = client.post("/healthz")
        assert r_405.status_code == 405
        assert ErrorEnvelope.model_validate(r_405.json()).error.code == "VALIDATION_ERROR"

        # Empty policy overlay returns static message without echoing Pydantic input details.
        r_pol = client.put("/v1/policy", json={"model": "tuned"})
        assert r_pol.status_code == 422
        assert r_pol.json()["error"]["message"] == "Policy overlay failed validation."

        # CSP exemption applies only to /docs and /docs/*, not /docsxyz.
        r_docsxyz = client.get("/docsxyz")
        assert r_docsxyz.status_code == 404
        assert "content-security-policy" in r_docsxyz.headers

        # Accept-Encoding: * enables gzip; explicit gzip;q=0 disables it even with *.
        r_star = client.get("/v1/reports/eval_summary", headers={"Accept-Encoding": "*"})
        assert r_star.status_code == 200
        assert r_star.headers.get("content-encoding") == "gzip"

        r_explicit_zero = client.get(
            "/v1/reports/eval_summary",
            headers={"Accept-Encoding": "gzip;q=0, *;q=1"},
        )
        assert r_explicit_zero.status_code == 200
        assert r_explicit_zero.headers.get("content-encoding") is None


@pytest.mark.skipif(
    not HAS_LIVE_ARTIFACTS,
    reason="Complete live ONNX + tokenizer artifacts not present under artifacts/; runs at integration.",
)
def test_live_onnx_tokenizer_parity_when_artifacts_present() -> None:
    """Verify Rust tokenizer parity, FP32-vs-INT8 logits parity, and API route parity."""
    from backend.app.router import PolicyManager, route_logits

    probes = [
        "My card was swallowed by the ATM",
        "Where is my refund?",
        "What is the exchange rate for USD to EUR?",
    ]
    fp32_settings = Settings(
        inference_stub=False,
        runtime_mode="onnx_fp32",
        artifacts_dir=LIVE_ARTIFACTS_DIR,
        contracts_dir=CONTRACTS_DIR,
        feedback_storage="disabled",
    )
    int8_settings = fp32_settings.model_copy(update={"runtime_mode": "onnx_int8"})

    fp32_engine = InferenceEngine(fp32_settings)
    int8_engine = InferenceEngine(int8_settings)
    fp32_engine.initialize()
    int8_engine.initialize()
    try:
        assert fp32_engine.contracts is not None
        fp32_runner = fp32_engine.models["tuned"]
        int8_runner = int8_engine.models["tuned"]

        # 1. Tokenization parity between FP32 and INT8 runners (identical IDs & masks).
        if hasattr(fp32_runner, "_tokenizer") and hasattr(int8_runner, "_tokenizer"):
            enc_fp32 = fp32_runner._tokenizer.encode_batch(probes)  # type: ignore[attr-defined]
            enc_int8 = int8_runner._tokenizer.encode_batch(probes)  # type: ignore[attr-defined]
            assert [e.ids for e in enc_fp32] == [e.ids for e in enc_int8]
            assert [e.attention_mask for e in enc_fp32] == [e.attention_mask for e in enc_int8]

        # 2. FP32 vs INT8 logits parity: finite (batch, 77), top-1 agreement, bounded delta.
        res_fp32 = fp32_engine.predict_logits(probes, model="tuned")
        res_int8 = int8_engine.predict_logits(probes, model="tuned")
        assert res_fp32.logits.shape == (len(probes), NUM_LABELS)
        assert res_int8.logits.shape == (len(probes), NUM_LABELS)
        assert np.isfinite(res_fp32.logits).all() and np.isfinite(res_int8.logits).all()
        assert res_fp32.runtime_used == "onnx_fp32"
        assert res_int8.runtime_used == "onnx_int8"
        assert np.array_equal(res_fp32.logits.argmax(axis=1), res_int8.logits.argmax(axis=1))
        assert float(np.max(np.abs(res_fp32.logits - res_int8.logits))) <= 1.5

        # 3. API /v1/route matches direct engine + router calculation on the active runtime.
        auto_settings = fp32_settings.model_copy(update={"runtime_mode": "auto"})
        auto_engine = InferenceEngine(auto_settings)
        auto_engine.initialize()
        try:
            assert auto_engine.contracts is not None
            snap = PolicyManager(auto_engine.policies).snapshot("tuned")
            direct_inf = auto_engine.predict_logits([probes[0]], model="tuned")
            direct_resp = route_logits(
                direct_inf.logits[0],
                model="tuned",
                request_id="req_0000000000000001",
                latency_ms=0.0,
                runtime_used=direct_inf.runtime_used,
                model_version=direct_inf.model_version,
                contracts=auto_engine.contracts,
                snapshot=snap,
            )
        finally:
            auto_engine.close()
    finally:
        fp32_engine.close()
        int8_engine.close()

    with TestClient(create_app(auto_settings)) as client:
        r = client.post("/v1/route", json={"text": probes[0]})
        assert r.status_code == 200
        api_resp = RouteResponse.model_validate(r.json())
        assert api_resp.runtime_used == direct_resp.runtime_used
        assert api_resp.predicted_intent == direct_resp.predicted_intent
        assert api_resp.action == direct_resp.action
        assert np.isclose(api_resp.confidence, direct_resp.confidence, atol=1e-6)
        assert np.isclose(api_resp.signals.energy_score, direct_resp.signals.energy_score, atol=1e-5)
