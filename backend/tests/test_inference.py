"""Tests for contract assertions, policy loading, runtime resolution, and inference."""

from __future__ import annotations

import hashlib
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from backend.app.config import Settings
from backend.app.inference import (
    NUM_LABELS,
    InferenceEngine,
    OnnxModelRunner,
    StartupValidationError,
    load_and_validate_contracts,
    load_policy,
    resolve_runtime_candidate,
)
from backend.app.schemas import ActiveModelManifest

CONTRACTS_DIR = Path(__file__).resolve().parents[2] / "contracts"


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write_fake_model_bundle(
    artifacts_dir: Path,
    model_name: str,
    *,
    selected_runtime: str = "onnx_int8",
    onnx_rel_path: str = "onnx/model_int8.onnx",
    tamper_tokenizer_sha: bool = False,
) -> Path:
    model_dir = artifacts_dir / "models" / model_name
    (model_dir / "onnx").mkdir(parents=True, exist_ok=True)
    tok_dir = model_dir / "tokenizer"
    tok_dir.mkdir(parents=True, exist_ok=True)

    (model_dir / "onnx" / "model_fp32.onnx").write_bytes(b"fake-fp32-onnx")
    (model_dir / "onnx" / "model_int8.onnx").write_bytes(b"fake-int8-onnx")

    hashes: dict[str, str] = {}
    for filename in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        payload = f'{{"file":"{filename}"}}'.encode("utf-8")
        (tok_dir / filename).write_bytes(payload)
        hashes[filename] = _sha256_bytes(payload)

    if tamper_tokenizer_sha:
        hashes["tokenizer.json"] = "f" * 64

    manifest = json.loads((CONTRACTS_DIR / "mocks" / "active_model.mock.json").read_text("utf-8"))
    manifest["model_name"] = model_name
    manifest["selected_runtime"] = selected_runtime
    manifest["tokenization"]["tokenizer_files_sha256"] = hashes
    if selected_runtime == "onnx_int8":
        manifest["candidates"]["int8"]["path"] = onnx_rel_path
    else:
        manifest["candidates"]["fp32"]["path"] = onnx_rel_path
    (model_dir / "active_model.json").write_text(json.dumps(manifest), encoding="utf-8")
    return model_dir


def test_load_and_validate_real_contracts() -> None:
    bundle = load_and_validate_contracts(CONTRACTS_DIR)
    assert len(bundle.labels) == NUM_LABELS
    assert len(bundle.queues) == 8
    assert "Refund_not_showing_up" in bundle.label2id
    assert "reverted_card_payment?" in bundle.label2id
    assert bundle.id2label[bundle.label2id["Refund_not_showing_up"]] == "Refund_not_showing_up"
    assert bundle.id2label[bundle.label2id["reverted_card_payment?"]] == "reverted_card_payment?"


def test_contract_validation_fails_on_label_mismatch(tmp_path: Path) -> None:
    label_map = json.loads((CONTRACTS_DIR / "label_map.json").read_text("utf-8"))
    queue_map = json.loads((CONTRACTS_DIR / "queue_map.json").read_text("utf-8"))
    # Mutate exact case of a quirky label to confirm no silent normalization.
    bad_queue_map = json.loads(json.dumps(queue_map))
    val = bad_queue_map["intent_to_queue"].pop("Refund_not_showing_up")
    bad_queue_map["intent_to_queue"]["refund_not_showing_up"] = val

    (tmp_path / "label_map.json").write_text(json.dumps(label_map), encoding="utf-8")
    (tmp_path / "queue_map.json").write_text(json.dumps(bad_queue_map), encoding="utf-8")
    with pytest.raises(StartupValidationError, match="mismatch"):
        load_and_validate_contracts(tmp_path)


def test_live_mode_fails_fast_when_policy_or_model_missing(tmp_path: Path) -> None:
    settings = Settings(
        inference_stub=False,
        runtime_mode="auto",
        artifacts_dir=tmp_path / "artifacts",
        contracts_dir=CONTRACTS_DIR,
        feedback_storage="disabled",
    )
    with pytest.raises(StartupValidationError, match="Missing live routing policy"):
        load_policy("tuned", settings)

    engine = InferenceEngine(settings)
    with pytest.raises(StartupValidationError, match="Missing live routing policy"):
        engine.initialize()


def test_stub_engine_is_deterministic_and_distinct_per_model(stub_settings: Settings) -> None:
    engine = InferenceEngine(stub_settings)
    engine.initialize()
    try:
        assert engine.warm is True
        r1 = engine.predict_logits(["where is my card"], model="tuned")
        r2 = engine.predict_logits(["where is my card"], model="tuned")
        rb = engine.predict_logits(["where is my card"], model="baseline")
        assert r1.logits.shape == (1, NUM_LABELS)
        assert np.array_equal(r1.logits, r2.logits)
        assert not np.array_equal(r1.logits, rb.logits)
        assert r1.runtime_used == "stub"
        assert rb.runtime_used == "stub"
    finally:
        engine.close()


def test_resolve_runtime_candidate_modes() -> None:
    raw = json.loads((CONTRACTS_DIR / "mocks" / "active_model.mock.json").read_text("utf-8"))
    manifest = ActiveModelManifest.model_validate(raw)

    assert resolve_runtime_candidate(manifest, "auto") == ("onnx_int8", "onnx/model_int8.onnx")
    assert resolve_runtime_candidate(manifest, "onnx_fp32") == ("onnx_fp32", "onnx/model_fp32.onnx")
    assert resolve_runtime_candidate(manifest, "onnx_int8") == ("onnx_int8", "onnx/model_int8.onnx")
    with pytest.raises(StartupValidationError, match="pytorch"):
        resolve_runtime_candidate(manifest, "pytorch")


def test_onnx_runner_rejects_traversal_and_tokenizer_hash_mismatch(tmp_path: Path) -> None:
    artifacts_a = tmp_path / "a"
    _write_fake_model_bundle(artifacts_a, "tuned", onnx_rel_path="../evil.onnx")
    settings_a = Settings(
        inference_stub=False,
        runtime_mode="auto",
        artifacts_dir=artifacts_a,
        contracts_dir=CONTRACTS_DIR,
    )
    with pytest.raises(StartupValidationError, match="escapes model directory"):
        OnnxModelRunner("tuned", settings_a)

    artifacts_b = tmp_path / "b"
    _write_fake_model_bundle(artifacts_b, "tuned", tamper_tokenizer_sha=True)
    settings_b = Settings(
        inference_stub=False,
        runtime_mode="auto",
        artifacts_dir=artifacts_b,
        contracts_dir=CONTRACTS_DIR,
    )
    with pytest.raises(StartupValidationError, match="SHA-256 mismatch"):
        OnnxModelRunner("tuned", settings_b)


def test_onnx_runner_loads_and_checks_output_shape(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    artifacts = tmp_path / "artifacts"
    _write_fake_model_bundle(artifacts, "tuned", selected_runtime="onnx_int8")

    class _FakeEncoding:
        def __init__(self, n: int) -> None:
            self.ids = [101, 2000, 102][:n]
            self.attention_mask = [1] * len(self.ids)
            self.type_ids = [0] * len(self.ids)

    class _FakeTokenizer:
        def enable_truncation(self, max_length: int) -> None:
            assert max_length == 128

        def token_to_id(self, token: str) -> int:
            return 0 if token == "[PAD]" else 1

        def enable_padding(self, pad_id: int, pad_token: str) -> None:
            assert pad_id == 0 and pad_token == "[PAD]"

        def encode_batch(self, texts: list[str]) -> list[_FakeEncoding]:
            return [_FakeEncoding(3) for _ in texts]

    class _FakeIO:
        def __init__(self, name: str) -> None:
            self.name = name

    class _FakeSession:
        def __init__(self, path: str, providers: list[str]) -> None:
            assert path.endswith("model_int8.onnx")
            assert providers == ["CPUExecutionProvider"]

        def get_inputs(self) -> list[_FakeIO]:
            return [_FakeIO("input_ids"), _FakeIO("attention_mask")]

        def get_outputs(self) -> list[_FakeIO]:
            return [_FakeIO("logits")]

        def run(self, out_names: list[str], feeds: dict[str, np.ndarray]) -> list[np.ndarray]:
            assert out_names == ["logits"]
            batch = feeds["input_ids"].shape[0]
            return [np.zeros((batch, NUM_LABELS), dtype=np.float32)]

    fake_ort = types.SimpleNamespace(InferenceSession=_FakeSession)
    fake_tok_mod = types.SimpleNamespace(
        Tokenizer=types.SimpleNamespace(from_file=lambda _p: _FakeTokenizer())
    )
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)
    monkeypatch.setitem(sys.modules, "tokenizers", fake_tok_mod)

    settings = Settings(
        inference_stub=False,
        runtime_mode="auto",
        artifacts_dir=artifacts,
        contracts_dir=CONTRACTS_DIR,
    )
    runner = OnnxModelRunner("tuned", settings)
    out = runner.predict_logits(["hello", "world"])
    assert out.shape == (2, NUM_LABELS)
    assert runner.runtime_used == "onnx_int8"
    assert runner.artifact_sha256 is not None and len(runner.artifact_sha256) == 64

    # Wrong output dim must fail fast.
    class _BadDimSession(_FakeSession):
        def run(self, out_names: list[str], feeds: dict[str, np.ndarray]) -> list[np.ndarray]:
            return [np.zeros((feeds["input_ids"].shape[0], 10), dtype=np.float32)]

    monkeypatch.setitem(sys.modules, "onnxruntime", types.SimpleNamespace(InferenceSession=_BadDimSession))
    bad_runner = OnnxModelRunner("tuned", settings)
    with pytest.raises(StartupValidationError, match="expected"):
        bad_runner.predict_logits(["hello"])
