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
HAS_LIVE_ARTIFACTS = (
    (LIVE_ARTIFACTS_DIR / "models" / "tuned" / "active_model.json").is_file()
    and (LIVE_ARTIFACTS_DIR / "models" / "baseline" / "active_model.json").is_file()
    and (LIVE_ARTIFACTS_DIR / "policy" / "routing_policy.tuned.json").is_file()
    and (LIVE_ARTIFACTS_DIR / "policy" / "routing_policy.baseline.json").is_file()
)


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
    reason="Live ONNX artifacts not present under artifacts/; runs at integration.",
)
def test_live_onnx_tokenizer_parity_when_artifacts_present() -> None:
    settings = Settings(
        inference_stub=False,
        runtime_mode="auto",
        artifacts_dir=LIVE_ARTIFACTS_DIR,
        contracts_dir=CONTRACTS_DIR,
        feedback_storage="disabled",
    )
    engine = InferenceEngine(settings)
    engine.initialize()
    try:
        res = engine.predict_logits(["My card was swallowed by the ATM"], model="tuned")
        assert res.logits.shape == (1, NUM_LABELS)
        assert np.isfinite(res.logits).all()
        assert res.runtime_used in {"onnx_int8", "onnx_fp32"}
    finally:
        engine.close()

    with TestClient(create_app(settings)) as client:
        r = client.post("/v1/route", json={"text": "My card was swallowed by the ATM"})
        assert r.status_code == 200
        parsed = RouteResponse.model_validate(r.json())
        assert parsed.runtime_used in {"onnx_int8", "onnx_fp32"}
