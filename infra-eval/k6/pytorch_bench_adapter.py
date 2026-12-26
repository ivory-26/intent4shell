#!/usr/bin/env python3
"""Local-only PyTorch FP32 benchmark adapter for IntentFit / intent4shell.

Purpose
-------
Serves the ``pytorch_fp32`` mode of the issue #21 k6 benchmark suite. The exact
production FastAPI application (same router, routing policies, contracts, and
response schemas) runs inside the local bench image, but logits come from CPU
PyTorch FP32 instead of ONNX Runtime:

* The module patches ``backend.app.inference.OnnxModelRunner`` with
  :class:`TorchFp32ModelRunner` before ``create_app()`` is called. The engine
  resolves the global ``OnnxModelRunner`` at ``InferenceEngine.initialize()``
  time, so both ``baseline`` and ``tuned`` models are loaded from their local
  training checkpoints.
* ``GET /healthz`` reports ``runtime_mode: "auto"`` and
  ``active_precision: "pytorch"`` (``runtime_used: "pytorch"`` on route
  responses). ``RUNTIME_MODE=auto`` is kept because ``backend/app/`` rejects
  ``RUNTIME_MODE=pytorch`` by design.

This adapter is **local benchmark tooling only and must never be deployed**.
It lives in ``infra-eval/k6/`` instead of ``backend/app/`` so the production
package keeps its no-torch / no-transformers import ban (enforced by
``backend/tests/test_import_ban.py``). It runs inside the bench image
(``backend/Dockerfile.bench``) as ``python /bench/pytorch_bench_adapter.py``.

Usage (via the three-file compose stack)::

    docker compose -f infra-eval/docker-compose.yml \\
        -f infra-eval/docker-compose.bench.yml \\
        -f infra-eval/k6/docker-compose.pytorch.yml up -d backend

Required artifacts (not in git; see ``docs/CONTRACTS.md`` §6)
-------------------------------------------------------------
For each of ``baseline`` and ``tuned`` under ``$ARTIFACTS_DIR/models/<name>/``:

* ``active_model.json`` (validated with the backend ``ActiveModelManifest``
  schema; ``model_name`` must match the directory name);
* ``tokenizer/{tokenizer.json,tokenizer_config.json,special_tokens_map.json}``
  with SHA-256 digests matching ``active_model.json``;
* ``pytorch_ref/<checkpoint>`` (local-only, gitignored) holding the training
  checkpoint (``model_state_dict`` payload, loaded on CPU). The checkpoint is
  never downloaded or substituted from ONNX.
* ``$ARTIFACTS_DIR/policy/routing_policy.{baseline,tuned}.json`` (required by
  the unchanged backend startup checks in live mode).

Environment variables
---------------------
``RUNTIME_MODE``
    Must be ``auto`` or unset; anything else (including ``pytorch``,
    ``onnx_int8``, ``onnx_fp32``) is refused at startup.
``INFERENCE_STUB``
    Must be false/unset/0/no/off; stub mode is refused so the benchmark can
    never silently measure the deterministic stub.
``ARTIFACTS_DIR``, ``CONTRACTS_DIR``, ``FEEDBACK_STORAGE``, ...
    Passed through to ``backend.app.config.Settings`` unchanged.
``BENCH_TORCH_CHECKPOINT_NAME``
    Plain filename inside ``models/<name>/pytorch_ref/`` (default
    ``checkpoint_best.pt``). Path separators and ``..`` are rejected.
``BENCH_APP_ROOT``
    Directory prepended to ``sys.path`` so ``backend.app`` imports (default
    ``/app``; compose also sets ``PYTHONPATH=/app``).
``BENCH_HOST`` / ``BENCH_PORT``
    Uvicorn bind address inside the container (default ``0.0.0.0`` / ``8000``).
``HF_HUB_OFFLINE`` / ``TRANSFORMERS_OFFLINE``
    Forced to ``1`` before importing Transformers; the model config is built
    locally with ``DistilBertConfig(num_labels=77)`` and no Hub access occurs.

Security notes
--------------
* The checkpoint is deserialized with ``torch.load(..., map_location="cpu",
  weights_only=True)`` inside a narrow ``torch.serialization.safe_globals``
  allowlist for the NumPy array reconstruction types used by the training RNG
  payloads (mirrors ``ml/src/export_adapters.py::_safe_torch_load_cpu``).
* The checkpoint path is limited to one filename resolved beneath
  ``models/<name>/pytorch_ref/``; symlinked files or a symlinked ``pytorch_ref``
  directory and any path escaping the model directory are rejected.
* Tokenizer files are verified against ``active_model.json`` SHA-256 digests
  with the same helpers and truncation/padding settings as
  ``backend.app.inference.OnnxModelRunner`` so tokenization matches ONNX.
* Missing checkpoints or manifests raise
  ``backend.app.inference.StartupValidationError`` at startup; there is no
  silent fallback to ONNX or stub inference.

Only the standard library is imported at module import time; PyTorch,
Transformers, tokenizers, NumPy, backend, and uvicorn are imported lazily so
the pure helpers remain unit-testable without those dependencies.
"""

from __future__ import annotations

import logging
import os
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

logger = logging.getLogger("intent4shell.pytorch_bench_adapter")

DEFAULT_APP_ROOT = "/app"
DEFAULT_CHECKPOINT_NAME = "checkpoint_best.pt"
DEFAULT_HOST = "0.0.0.0"
DEFAULT_PORT = 8000
NUM_LABELS = 77

_FALSY_VALUES = frozenset({"", "0", "false", "no", "off"})
_TORCH_RUNTIME_LOGGED = False


class AdapterConfigError(RuntimeError):
    """Raised when the environment asks the PyTorch adapter to run unsupported."""


def ensure_app_root_on_path(env: Mapping[str, str] | None = None) -> str:
    """Prepend ``BENCH_APP_ROOT`` (default ``/app``) to ``sys.path`` once."""
    source = os.environ if env is None else env
    app_root = (source.get("BENCH_APP_ROOT") or DEFAULT_APP_ROOT).strip() or DEFAULT_APP_ROOT
    if app_root not in sys.path:
        sys.path.insert(0, app_root)
    return app_root


def validate_adapter_env(env: Mapping[str, str] | None = None) -> None:
    """Refuse stub or non-``auto`` runtime modes before any heavy import."""
    source = os.environ if env is None else env
    runtime_mode = (source.get("RUNTIME_MODE") or "").strip()
    if runtime_mode not in {"", "auto"}:
        raise AdapterConfigError(
            "pytorch_bench_adapter requires RUNTIME_MODE=auto (or unset); "
            f"got RUNTIME_MODE={runtime_mode!r}. The adapter always serves PyTorch FP32 "
            "by patching backend.app.inference.OnnxModelRunner before app startup; "
            "backend/app rejects RUNTIME_MODE=pytorch, and other modes would request ONNX files."
        )
    raw_stub = source.get("INFERENCE_STUB")
    if raw_stub is not None and raw_stub.strip().lower() not in _FALSY_VALUES:
        raise AdapterConfigError(
            "pytorch_bench_adapter requires INFERENCE_STUB=false (or unset); "
            f"got INFERENCE_STUB={raw_stub!r}. Stub inference would bypass the "
            "PyTorch FP32 runner and invalidate the comparison."
        )


def validate_checkpoint_name(name: str) -> str:
    """Accept only a plain checkpoint filename (no separators, no ``..``)."""
    if not isinstance(name, str):
        raise ValueError("BENCH_TORCH_CHECKPOINT_NAME must be a string")
    candidate = name.strip()
    if not candidate:
        raise ValueError("BENCH_TORCH_CHECKPOINT_NAME must not be empty")
    if "\x00" in candidate:
        raise ValueError("BENCH_TORCH_CHECKPOINT_NAME must not contain NUL bytes")
    if "/" in candidate or "\\" in candidate or candidate in {".", ".."} or ".." in candidate:
        raise ValueError(
            "BENCH_TORCH_CHECKPOINT_NAME must be a plain filename inside pytorch_ref/ "
            f"(no path separators or '..'): {name!r}"
        )
    return candidate


def checkpoint_name_from_env(env: Mapping[str, str] | None = None) -> str:
    """Return the validated checkpoint filename from ``BENCH_TORCH_CHECKPOINT_NAME``."""
    source = os.environ if env is None else env
    raw = source.get("BENCH_TORCH_CHECKPOINT_NAME")
    if raw is None or not raw.strip():
        return DEFAULT_CHECKPOINT_NAME
    return validate_checkpoint_name(raw)


def unwrap_state_dict(payload: Any) -> Mapping[str, Any]:
    """Return ``payload["model_state_dict"]`` when present, else ``payload`` itself."""
    if not isinstance(payload, Mapping):
        raise TypeError(
            "PyTorch checkpoint payload must be a mapping, got " + type(payload).__name__
        )
    if "model_state_dict" in payload:
        state = payload["model_state_dict"]
        if not isinstance(state, Mapping):
            raise ValueError("Checkpoint 'model_state_dict' must be a mapping")
        return state
    return payload


def resolve_checkpoint_path(model_dir: Path, checkpoint_name: str) -> Path:
    """Resolve a non-symlinked checkpoint strictly inside ``<model_dir>/pytorch_ref``."""
    name = validate_checkpoint_name(checkpoint_name)
    model_root = Path(model_dir).resolve()
    ref_dir = model_root / "pytorch_ref"
    if ref_dir.is_symlink():
        raise ValueError(f"Refusing symlinked PyTorch reference directory: {ref_dir}")
    if not ref_dir.is_dir():
        raise ValueError(
            f"Missing PyTorch reference checkpoint directory {ref_dir} "
            "(pytorch_ref/ is local-only and never shipped with the Release bundle)"
        )
    candidate = ref_dir / name
    if candidate.is_symlink():
        raise ValueError(f"Refusing symlinked PyTorch checkpoint: {candidate}")
    if not candidate.is_file():
        raise ValueError(f"Missing PyTorch reference checkpoint file: {candidate}")
    resolved = candidate.resolve(strict=True)
    try:
        resolved.relative_to(model_root)
    except ValueError as exc:
        raise ValueError(
            f"PyTorch checkpoint escapes model directory {model_root}: {resolved}"
        ) from exc
    if resolved.parent != ref_dir.resolve():
        raise ValueError(f"PyTorch checkpoint must live directly inside {ref_dir}: {resolved}")
    return resolved


def _force_offline_env() -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"


def _safe_torch_load_cpu(checkpoint_path: Path, torch_module: Any) -> Any:
    """``weights_only=True`` load with the narrow NumPy RNG allowlist used by training."""
    import numpy as np

    multiarray = getattr(np, "_core", getattr(np, "core", None)).multiarray
    safe_types = [multiarray._reconstruct, np.ndarray, np.dtype, type(np.dtype("uint32"))]
    with torch_module.serialization.safe_globals(safe_types):
        return torch_module.load(checkpoint_path, map_location="cpu", weights_only=True)


def _verify_tokenizer_files(
    backend_inference: Any, model_dir: Path, name: str, manifest: Any
) -> Path:
    """Reuse backend hashing helpers to enforce the manifest's tokenizer digests."""
    tokenizer_dir = model_dir / "tokenizer"
    hashes = manifest.tokenization.tokenizer_files_sha256
    expected_hashes = {
        "tokenizer.json": hashes.tokenizer_json,
        "tokenizer_config.json": hashes.tokenizer_config_json,
        "special_tokens_map.json": hashes.special_tokens_map_json,
    }
    for filename in backend_inference.TOKENIZER_FILES:
        tok_file = tokenizer_dir / filename
        if not tok_file.is_file():
            raise backend_inference.StartupValidationError(
                f"Missing tokenizer file for {name}: {tok_file}"
            )
        actual = backend_inference._sha256_file(tok_file)
        if actual != expected_hashes[filename]:
            raise backend_inference.StartupValidationError(
                f"Tokenizer SHA-256 mismatch for {tok_file}: "
                f"expected {expected_hashes[filename]}, got {actual}"
            )
    return tokenizer_dir


def _build_tokenizer(tokenizer_dir: Path, max_length: int) -> Any:
    """Mirror ``backend.app.inference.OnnxModelRunner`` tokenizer setup exactly."""
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(tokenizer_dir / "tokenizer.json"))
    tokenizer.enable_truncation(max_length=max_length)
    pad_id = tokenizer.token_to_id("[PAD]")
    if pad_id is None:
        pad_id = 0
    tokenizer.enable_padding(pad_id=pad_id, pad_token="[PAD]")
    return tokenizer


def _log_torch_runtime_once(torch_module: Any) -> None:
    global _TORCH_RUNTIME_LOGGED
    if _TORCH_RUNTIME_LOGGED:
        return
    _TORCH_RUNTIME_LOGGED = True
    logger.info(
        "pytorch_fp32 runtime: torch=%s num_threads=%d",
        getattr(torch_module, "__version__", "unknown"),
        int(torch_module.get_num_threads()),
    )


class TorchFp32ModelRunner:
    """Drop-in ``backend.app.inference.ModelRunner`` backed by CPU PyTorch FP32."""

    name: str
    model_version: str
    training_rung: int | str | None
    runtime_used: str
    artifact_sha256: str | None
    base_model: str
    dataset: str

    def __init__(
        self,
        name: str,
        settings: Any,
        *,
        config_override: Any | None = None,
    ) -> None:
        _force_offline_env()
        import torch
        from transformers import DistilBertConfig, DistilBertForSequenceClassification

        from backend.app import inference as backend_inference
        from backend.app.schemas import ActiveModelManifest

        model_dir = Path(settings.artifacts_dir) / "models" / name
        raw_manifest = backend_inference._load_json(
            model_dir / "active_model.json", f"active_model.json for {name}"
        )
        try:
            manifest = ActiveModelManifest.model_validate(raw_manifest)
        except Exception as exc:
            raise backend_inference.StartupValidationError(
                f"Invalid active_model.json for {name}: {exc}"
            ) from exc
        if manifest.model_name != name:
            raise backend_inference.StartupValidationError(
                f"active_model.json in {model_dir} declares model_name={manifest.model_name!r}, "
                f"expected {name!r}"
            )

        tokenizer_dir = _verify_tokenizer_files(backend_inference, model_dir, name, manifest)
        tokenizer = _build_tokenizer(tokenizer_dir, manifest.tokenization.max_length)

        try:
            checkpoint_name = checkpoint_name_from_env()
            checkpoint_path = resolve_checkpoint_path(model_dir, checkpoint_name)
        except ValueError as exc:
            raise backend_inference.StartupValidationError(
                f"PyTorch FP32 benchmark checkpoint unavailable for {name}: {exc}. "
                "Provide the local training checkpoint under "
                f"models/{name}/pytorch_ref/<BENCH_TORCH_CHECKPOINT_NAME>; "
                "the adapter never falls back to ONNX."
            ) from exc

        try:
            payload = _safe_torch_load_cpu(checkpoint_path, torch)
        except Exception as exc:
            raise backend_inference.StartupValidationError(
                f"Failed to load PyTorch checkpoint for {name} at {checkpoint_path} "
                f"with weights_only=True: {exc}"
            ) from exc
        try:
            state_dict = unwrap_state_dict(payload)
        except (TypeError, ValueError) as exc:
            raise backend_inference.StartupValidationError(
                f"Invalid PyTorch checkpoint payload for {name} at {checkpoint_path}: {exc}"
            ) from exc

        if config_override is not None:
            model_config = config_override
        else:
            model_config = DistilBertConfig(num_labels=NUM_LABELS)
        if int(getattr(model_config, "num_labels", -1)) != NUM_LABELS:
            raise backend_inference.StartupValidationError(
                f"PyTorch model config for {name} must set num_labels={NUM_LABELS}, "
                f"got {getattr(model_config, 'num_labels', None)!r}"
            )

        model = DistilBertForSequenceClassification(model_config)
        try:
            model.load_state_dict(dict(state_dict), strict=True)
        except Exception as exc:
            raise backend_inference.StartupValidationError(
                f"State dict mismatch for {name} checkpoint {checkpoint_path}: {exc}"
            ) from exc
        model.to("cpu")
        model.eval()

        self.name = name
        self.model_version = manifest.model_version
        self.training_rung = manifest.training_rung
        self.runtime_used = "pytorch"
        self.artifact_sha256 = backend_inference._sha256_file(checkpoint_path)
        self.base_model = manifest.base_model
        self.dataset = manifest.dataset
        self._tokenizer = tokenizer
        self._model: Any = model
        self._torch = torch
        self._validate_logits = backend_inference._validate_logits
        _log_torch_runtime_once(torch)
        logger.info(
            "pytorch_fp32 runner ready: model=%s checkpoint=%s sha256=%s",
            name,
            checkpoint_path,
            self.artifact_sha256,
        )

    def predict_logits(self, texts: Sequence[str]) -> Any:
        torch = self._torch
        encodings = self._tokenizer.encode_batch(list(texts))
        input_ids = torch.tensor([enc.ids for enc in encodings], dtype=torch.int64)
        attention_mask = torch.tensor([enc.attention_mask for enc in encodings], dtype=torch.int64)
        with torch.inference_mode():
            outputs = self._model(input_ids=input_ids, attention_mask=attention_mask)
        logits = outputs.logits if hasattr(outputs, "logits") else outputs[0]
        arr = logits.detach().to(dtype=torch.float32, device="cpu").numpy()
        return self._validate_logits(arr, len(texts), f"pytorch({self.name})")

    def close(self) -> None:
        self._model = None


def _configure_adapter_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    logger.setLevel(logging.INFO)


def main() -> int:
    """Validate the environment, patch the backend runner, and serve uvicorn."""
    _configure_adapter_logging()
    try:
        validate_adapter_env()
    except AdapterConfigError as exc:
        print(f"pytorch_bench_adapter: refusing to start: {exc}", file=sys.stderr)
        return 2

    ensure_app_root_on_path()

    import backend.app.inference as backend_inference

    backend_inference.OnnxModelRunner = TorchFp32ModelRunner

    from backend.app.main import create_app

    app = create_app()

    import uvicorn

    host = (os.environ.get("BENCH_HOST") or DEFAULT_HOST).strip() or DEFAULT_HOST
    raw_port = (os.environ.get("BENCH_PORT") or "").strip() or str(DEFAULT_PORT)
    try:
        port = int(raw_port)
    except ValueError:
        print(
            f"pytorch_bench_adapter: BENCH_PORT must be an integer, got {raw_port!r}",
            file=sys.stderr,
        )
        return 2
    logger.info("pytorch_bench_adapter serving on host=%s port=%d", host, port)
    uvicorn.run(app, host=host, port=port, workers=1, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
