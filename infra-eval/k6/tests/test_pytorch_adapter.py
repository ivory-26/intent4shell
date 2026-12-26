"""Tests for infra-eval/k6/pytorch_bench_adapter.py.

Pure helpers and static checks need only the standard library + pytest, so they
run locally and in CI without backend or torch dependencies. End-to-end tests
build a tiny synthetic DistilBERT and are skipped unless torch, transformers,
tokenizers, numpy, and the backend app are importable.
"""

from __future__ import annotations

import ast
import asyncio
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

TESTS_DIR = Path(__file__).resolve().parent
K6_DIR = TESTS_DIR.parent
REPO_ROOT = K6_DIR.parents[1]
ADAPTER_PATH = K6_DIR / "pytorch_bench_adapter.py"
COMPOSE_PYTORCH_PATH = K6_DIR / "docker-compose.pytorch.yml"
_CONTRACTS_MOCK_MODEL = REPO_ROOT / "contracts" / "mocks" / "active_model.mock.json"
_CONTRACTS_POLICY_TEMPLATE = REPO_ROOT / "contracts" / "routing_policy.json"


def _load_adapter() -> ModuleType:
    module_name = "pytorch_bench_adapter_under_test"
    cached = sys.modules.get(module_name)
    if cached is not None:
        return cached
    spec = importlib.util.spec_from_file_location(module_name, ADAPTER_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(module_name, None)
        raise
    return module


@pytest.fixture(scope="module")
def adapter() -> ModuleType:
    return _load_adapter()


# ---------------------------------------------------------------------------
# Pure helper tests (stdlib only)
# ---------------------------------------------------------------------------


def test_module_imports_only_stdlib_at_top_level(adapter: ModuleType) -> None:
    del adapter  # importing the fixture already proved importability without heavy deps
    tree = ast.parse(ADAPTER_PATH.read_text(encoding="utf-8"), filename=str(ADAPTER_PATH))
    roots: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            roots.update(alias.name.split(".", 1)[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, "adapter must not use relative imports"
            if node.module:
                roots.add(node.module.split(".", 1)[0])
    non_stdlib = sorted(roots - set(sys.stdlib_module_names))
    assert not non_stdlib, f"top-level non-stdlib imports in adapter: {non_stdlib}"


@pytest.mark.parametrize("name", ["checkpoint_best.pt", "ckpt.pt", "  checkpoint_best.pt  "])
def test_validate_checkpoint_name_accepts_plain_filenames(adapter: ModuleType, name: str) -> None:
    assert adapter.validate_checkpoint_name(name) == name.strip()


@pytest.mark.parametrize(
    "name", ["", "   ", ".", "..", "../x", "..\\x", "a/b", "a\\b", "a..b", "ckpt.pt\x00"]
)
def test_validate_checkpoint_name_rejects_paths_and_empty(adapter: ModuleType, name: str) -> None:
    with pytest.raises(ValueError):
        adapter.validate_checkpoint_name(name)


def test_checkpoint_name_from_env_defaults_and_rejects(adapter: ModuleType) -> None:
    assert adapter.checkpoint_name_from_env({}) == "checkpoint_best.pt"
    assert adapter.checkpoint_name_from_env({"BENCH_TORCH_CHECKPOINT_NAME": " "}) == "checkpoint_best.pt"
    assert adapter.checkpoint_name_from_env({"BENCH_TORCH_CHECKPOINT_NAME": "best.pt"}) == "best.pt"
    with pytest.raises(ValueError):
        adapter.checkpoint_name_from_env({"BENCH_TORCH_CHECKPOINT_NAME": "../evil.pt"})


def test_unwrap_state_dict_wrapped_and_plain(adapter: ModuleType) -> None:
    state = {"distilbert.embeddings.word_embeddings.weight": 1, "classifier.bias": 2}
    payload = {"epoch": 1, "model_state_dict": state, "optimizer_state_dict": {}}
    assert adapter.unwrap_state_dict(payload) == state
    assert adapter.unwrap_state_dict(state) == state


@pytest.mark.parametrize(
    "payload", [None, [1, 2], "payload", {"model_state_dict": "nope"}, {"model_state_dict": [1]}]
)
def test_unwrap_state_dict_rejects_invalid_payloads(adapter: ModuleType, payload: Any) -> None:
    with pytest.raises((TypeError, ValueError)):
        adapter.unwrap_state_dict(payload)


def test_resolve_checkpoint_path_accepts_existing_file(adapter: ModuleType, tmp_path: Path) -> None:
    model_dir = tmp_path / "models" / "tuned"
    ref_dir = model_dir / "pytorch_ref"
    ref_dir.mkdir(parents=True)
    checkpoint = ref_dir / "checkpoint_best.pt"
    checkpoint.write_bytes(b"synthetic-test-checkpoint")
    resolved = adapter.resolve_checkpoint_path(model_dir, "checkpoint_best.pt")
    assert resolved == checkpoint.resolve() and resolved.is_file()


def test_resolve_checkpoint_path_missing_file_and_directory(adapter: ModuleType, tmp_path: Path) -> None:
    model_dir = tmp_path / "models" / "tuned"
    with pytest.raises(ValueError, match="Missing PyTorch reference checkpoint"):
        adapter.resolve_checkpoint_path(model_dir, "checkpoint_best.pt")
    (model_dir / "pytorch_ref").mkdir(parents=True)
    with pytest.raises(ValueError, match="Missing PyTorch reference checkpoint"):
        adapter.resolve_checkpoint_path(model_dir, "checkpoint_best.pt")


@pytest.mark.parametrize("bad_name", ["../checkpoint_best.pt", "a/b", "a\\b", "..", ""])
def test_resolve_checkpoint_path_rejects_traversal_names(
    adapter: ModuleType, tmp_path: Path, bad_name: str
) -> None:
    model_dir = tmp_path / "models" / "tuned"
    (model_dir / "pytorch_ref").mkdir(parents=True)
    with pytest.raises(ValueError):
        adapter.resolve_checkpoint_path(model_dir, bad_name)


def test_resolve_checkpoint_path_rejects_symlinks(adapter: ModuleType, tmp_path: Path) -> None:
    model_dir = tmp_path / "models" / "tuned"
    ref_dir = model_dir / "pytorch_ref"
    ref_dir.mkdir(parents=True)
    outside = tmp_path / "outside.pt"
    outside.write_bytes(b"outside")
    try:
        (ref_dir / "linked.pt").symlink_to(outside)
    except (OSError, NotImplementedError):
        pytest.skip("symlink creation is not permitted in this environment")
    with pytest.raises(ValueError, match="symlink"):
        adapter.resolve_checkpoint_path(model_dir, "linked.pt")

    outside_dir = tmp_path / "outside_ref"
    outside_dir.mkdir()
    (outside_dir / "checkpoint_best.pt").write_bytes(b"outside")
    model_dir_2 = tmp_path / "models" / "baseline"
    model_dir_2.mkdir(parents=True)
    try:
        (model_dir_2 / "pytorch_ref").symlink_to(outside_dir, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("directory symlink creation is not permitted in this environment")
    with pytest.raises(ValueError, match="symlink"):
        adapter.resolve_checkpoint_path(model_dir_2, "checkpoint_best.pt")


@pytest.mark.parametrize(
    "env",
    [
        {},
        {"RUNTIME_MODE": ""},
        {"RUNTIME_MODE": "auto"},
        {"RUNTIME_MODE": "auto", "INFERENCE_STUB": "false"},
        {"RUNTIME_MODE": "auto", "INFERENCE_STUB": "0"},
        {"INFERENCE_STUB": "FALSE"},
        {"INFERENCE_STUB": "off"},
    ],
)
def test_validate_adapter_env_accepts(adapter: ModuleType, env: dict[str, str]) -> None:
    adapter.validate_adapter_env(env)


@pytest.mark.parametrize(
    "env",
    [
        {"RUNTIME_MODE": "pytorch"},
        {"RUNTIME_MODE": "onnx_int8"},
        {"RUNTIME_MODE": "onnx_fp32"},
        {"RUNTIME_MODE": "AUTO"},
        {"RUNTIME_MODE": "auto", "INFERENCE_STUB": "true"},
        {"RUNTIME_MODE": "auto", "INFERENCE_STUB": "1"},
        {"RUNTIME_MODE": "auto", "INFERENCE_STUB": "maybe"},
        {"RUNTIME_MODE": "pytorch", "INFERENCE_STUB": "true"},
    ],
)
def test_validate_adapter_env_rejects(adapter: ModuleType, env: dict[str, str]) -> None:
    with pytest.raises(adapter.AdapterConfigError):
        adapter.validate_adapter_env(env)


def test_validate_adapter_env_messages_are_actionable(adapter: ModuleType) -> None:
    with pytest.raises(adapter.AdapterConfigError, match="RUNTIME_MODE=auto"):
        adapter.validate_adapter_env({"RUNTIME_MODE": "pytorch"})
    with pytest.raises(adapter.AdapterConfigError, match="INFERENCE_STUB=false"):
        adapter.validate_adapter_env({"RUNTIME_MODE": "auto", "INFERENCE_STUB": "true"})


def test_main_guard_refuses_before_heavy_imports(
    adapter: ModuleType, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("RUNTIME_MODE", "pytorch")
    monkeypatch.delenv("INFERENCE_STUB", raising=False)
    assert adapter.main() == 2
    err = capsys.readouterr().err
    assert "RUNTIME_MODE=auto" in err and "refusing to start" in err

    monkeypatch.setenv("RUNTIME_MODE", "auto")
    monkeypatch.setenv("INFERENCE_STUB", "true")
    assert adapter.main() == 2
    assert "INFERENCE_STUB=false" in capsys.readouterr().err


def test_ensure_app_root_on_path_inserts_once(
    adapter: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(adapter.sys, "path", ["/existing"])
    assert adapter.ensure_app_root_on_path({"BENCH_APP_ROOT": "/custom/app"}) == "/custom/app"
    assert adapter.sys.path[0] == "/custom/app"
    adapter.ensure_app_root_on_path({"BENCH_APP_ROOT": "/custom/app"})
    assert adapter.sys.path.count("/custom/app") == 1
    assert adapter.ensure_app_root_on_path({}) == "/app"


# ---------------------------------------------------------------------------
# Static layout / compose checks
# ---------------------------------------------------------------------------


def test_adapter_lives_outside_backend_app() -> None:
    resolved_adapter = ADAPTER_PATH.resolve()
    assert resolved_adapter.is_file()
    assert resolved_adapter.relative_to(K6_DIR.resolve()).as_posix() == "pytorch_bench_adapter.py"
    assert (REPO_ROOT / "backend" / "app").resolve() not in resolved_adapter.parents


def test_compose_pytorch_override_mounts_adapter_and_sets_command() -> None:
    text = COMPOSE_PYTORCH_PATH.read_text(encoding="utf-8")
    assert "never deploy" in text.lower()
    assert "services:" in text
    assert "./k6/pytorch_bench_adapter.py:/bench/pytorch_bench_adapter.py:ro" in text
    assert 'command: ["python", "/bench/pytorch_bench_adapter.py"]' in text
    for expected in (
        'RUNTIME_MODE: "auto"',
        'MICRO_BATCH_ENABLED: "false"',
        'PYTHONPATH: "/app"',
        'BENCH_TORCH_CHECKPOINT_NAME: "${BENCH_TORCH_CHECKPOINT_NAME:-checkpoint_best.pt}"',
        'HF_HUB_OFFLINE: "1"',
        'TRANSFORMERS_OFFLINE: "1"',
    ):
        assert expected in text


# ---------------------------------------------------------------------------
# End-to-end tests with a tiny synthetic DistilBERT (skipped without torch)
# ---------------------------------------------------------------------------

_TINY_VOCAB = {
    "[PAD]": 0, "[UNK]": 1, "[CLS]": 2, "[SEP]": 3,
    "pay": 4, "my": 5, "card": 6, "activate": 7, "lost": 8, "refund": 9,
}


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _require_torch_backend() -> tuple[Any, Any, type[BaseException]]:
    """Skip unless torch, transformers, tokenizers, numpy and backend.app import."""
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("tokenizers")
    np = pytest.importorskip("numpy")
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    try:
        from backend.app.config import Settings
        from backend.app.inference import StartupValidationError
    except Exception as exc:  # pragma: no cover - depends on optional local deps
        pytest.skip(f"backend.app is not importable: {exc}")
    return np, Settings, StartupValidationError


def _write_tiny_model_bundle(artifacts_dir: Path, model_name: str) -> tuple[Any, Path]:
    """Write a tiny random DistilBERT checkpoint, tokenizer, and valid manifest."""
    import numpy as np
    import torch
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import DistilBertConfig, DistilBertForSequenceClassification

    model_dir = artifacts_dir / "models" / model_name
    tokenizer_dir = model_dir / "tokenizer"
    ref_dir = model_dir / "pytorch_ref"
    tokenizer_dir.mkdir(parents=True, exist_ok=True)
    ref_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = Tokenizer(WordLevel(vocab=_TINY_VOCAB, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    tokenizer.save(str(tokenizer_dir / "tokenizer.json"))
    (tokenizer_dir / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": "PreTrainedTokenizerFast"}), encoding="utf-8"
    )
    (tokenizer_dir / "special_tokens_map.json").write_text(
        json.dumps({"pad_token": "[PAD]", "unk_token": "[UNK]", "cls_token": "[CLS]", "sep_token": "[SEP]"}),
        encoding="utf-8",
    )

    config = DistilBertConfig(
        vocab_size=len(_TINY_VOCAB), dim=16, hidden_dim=32, n_layers=1, n_heads=2,
        max_position_embeddings=32, num_labels=77,
    )
    source_model = DistilBertForSequenceClassification(config).eval()
    checkpoint_path = ref_dir / "checkpoint_best.pt"
    # Include a NumPy RNG state like ml/src/checkpointing.py::capture_rng_states so
    # the weights_only=True + safe_globals load path is exercised.
    torch.save(
        {"model_state_dict": source_model.state_dict(), "rng_states": {"numpy": np.random.get_state()}},
        checkpoint_path,
    )

    manifest = json.loads(_CONTRACTS_MOCK_MODEL.read_text(encoding="utf-8"))
    manifest["model_name"] = model_name
    manifest["model_version"] = f"{model_name}-rung0-synthetic-test"
    manifest["training_rung"] = 0
    manifest["tokenization"]["max_length"] = 16
    manifest["tokenization"]["tokenizer_files_sha256"] = {
        name: _sha256_file(tokenizer_dir / name)
        for name in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json")
    }
    manifest["notes"] = "synthetic test fixture, not a measurement"
    (model_dir / "active_model.json").write_text(json.dumps(manifest), encoding="utf-8")
    return config, checkpoint_path


def _tiny_settings(Settings: Any, artifacts_dir: Path, tmp_path: Path) -> Any:
    return Settings(
        inference_stub=False,
        runtime_mode="auto",
        artifacts_dir=artifacts_dir,
        contracts_dir=REPO_ROOT / "contracts",
        feedback_storage="disabled",
        sqlite_path=tmp_path / "feedback.db",
    )


def _offline_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    monkeypatch.delenv("BENCH_TORCH_CHECKPOINT_NAME", raising=False)


def test_tiny_distilbert_runner_predicts_logits(
    adapter: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    np, Settings, _ = _require_torch_backend()
    _offline_env(monkeypatch)
    artifacts_dir = tmp_path / "artifacts"
    config, checkpoint_path = _write_tiny_model_bundle(artifacts_dir, "tuned")
    settings = _tiny_settings(Settings, artifacts_dir, tmp_path)

    runner = adapter.TorchFp32ModelRunner("tuned", settings, config_override=config)
    try:
        assert runner.name == "tuned"
        assert runner.runtime_used == "pytorch"
        assert runner.model_version == "tuned-rung0-synthetic-test"
        assert runner.training_rung == 0
        assert runner.artifact_sha256 == _sha256_file(checkpoint_path)
        assert runner.base_model == "distilbert/distilbert-base-uncased"
        assert runner.dataset == "PolyAI/banking77"
        logits = runner.predict_logits(["pay my card", "activate my lost card"])
        assert logits.shape == (2, 77)
        assert logits.dtype == np.float32
        assert np.isfinite(logits).all()
    finally:
        runner.close()


def test_runner_fails_fast_when_checkpoint_missing_or_unsafe(
    adapter: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _np, Settings, StartupValidationError = _require_torch_backend()
    _offline_env(monkeypatch)
    artifacts_dir = tmp_path / "artifacts"
    config, checkpoint_path = _write_tiny_model_bundle(artifacts_dir, "tuned")
    checkpoint_path.unlink()
    settings = _tiny_settings(Settings, artifacts_dir, tmp_path)

    with pytest.raises(StartupValidationError, match="PyTorch FP32 benchmark checkpoint unavailable"):
        adapter.TorchFp32ModelRunner("tuned", settings, config_override=config)

    monkeypatch.setenv("BENCH_TORCH_CHECKPOINT_NAME", "../outside.pt")
    with pytest.raises(StartupValidationError, match="BENCH_TORCH_CHECKPOINT_NAME"):
        adapter.TorchFp32ModelRunner("tuned", settings, config_override=config)


def test_patched_engine_reports_pytorch_precision(
    adapter: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    np, Settings, _ = _require_torch_backend()
    _offline_env(monkeypatch)
    artifacts_dir = tmp_path / "artifacts"
    configs: dict[str, Any] = {}
    checkpoints: dict[str, Path] = {}
    for model_name in ("baseline", "tuned"):
        configs[model_name], checkpoints[model_name] = _write_tiny_model_bundle(
            artifacts_dir, model_name
        )
    policy_dir = artifacts_dir / "policy"
    policy_dir.mkdir(parents=True)
    policy_bytes = _CONTRACTS_POLICY_TEMPLATE.read_bytes()
    for model_name in ("baseline", "tuned"):
        (policy_dir / f"routing_policy.{model_name}.json").write_bytes(policy_bytes)

    settings = _tiny_settings(Settings, artifacts_dir, tmp_path)
    base_runner = adapter.TorchFp32ModelRunner

    class _TinyRunner(base_runner):  # type: ignore[misc, valid-type]
        def __init__(self, name: str, runner_settings: Any, **kwargs: Any) -> None:
            super().__init__(name, runner_settings, config_override=configs[name], **kwargs)

    import backend.app.inference as backend_inference
    from backend.app.main import create_app
    from backend.app.schemas import HealthResponse

    monkeypatch.setattr(backend_inference, "OnnxModelRunner", _TinyRunner)
    app = create_app(settings)

    async def _exercise() -> None:
        async with app.router.lifespan_context(app):
            engine = app.state.engine
            meta = engine.health_metadata()
            assert meta["status"] == "ok"
            assert meta["runtime_mode"] == "auto"
            assert meta["active_precision"] == "pytorch"
            assert meta["models_loaded"] == ["baseline", "tuned"]
            assert meta["artifact_sha256"] == _sha256_file(checkpoints["tuned"])
            assert meta["feedback_storage"] == "disabled"
            HealthResponse.model_validate(meta)
            result = engine.predict_logits(["pay my card", "activate my lost card"], model="tuned")
            assert result.runtime_used == "pytorch"
            assert result.logits.shape == (2, 77)
            assert result.logits.dtype == np.float32
            assert np.isfinite(result.logits).all()

    asyncio.run(_exercise())
