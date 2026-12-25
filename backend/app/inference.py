"""ONNX Runtime + Rust ``tokenizers`` inference engine and startup validation.

Never imports ``modal``, ``torch``, or ``transformers``. The ``pytorch`` runtime
mode is intentionally rejected inside ``backend/app/`` because PyTorch serving
lives only in the local benchmark image adapter.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol

import numpy as np

from backend.app.config import Settings
from backend.app.schemas import ActiveModelManifest, ModelName, RoutingPolicy, RuntimeUsed

NUM_LABELS = 77
NUM_QUEUES = 8
VALID_RISK_TIERS = frozenset({"HIGH", "MEDIUM", "LOW"})
TOKENIZER_FILES: tuple[str, ...] = (
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
)


class StartupValidationError(RuntimeError):
    """Raised when contracts, policies, manifests, or model files fail startup checks."""


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_json(path: Path, label: str) -> dict[str, Any]:
    if not path.is_file():
        raise StartupValidationError(f"Missing required {label}: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:  # pragma: no cover - defensive
        raise StartupValidationError(f"Failed to parse {label} at {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise StartupValidationError(f"Expected JSON object in {label} at {path}")
    return data


def _resolve_within(base_dir: Path, relative_path: str, description: str) -> Path:
    rel = Path(relative_path)
    if rel.is_absolute():
        raise StartupValidationError(f"{description} must be relative to {base_dir}: {relative_path}")
    base_resolved = base_dir.resolve()
    target = (base_resolved / rel).resolve()
    try:
        target.relative_to(base_resolved)
    except ValueError as exc:
        raise StartupValidationError(
            f"{description} escapes model directory {base_resolved}: {relative_path}"
        ) from exc
    return target


@dataclass(frozen=True)
class QueueInfo:
    id: str
    name: str
    risk_tier: Literal["HIGH", "MEDIUM", "LOW"]


@dataclass(frozen=True)
class ContractBundle:
    id2label: dict[int, str]
    label2id: dict[str, int]
    labels: tuple[str, ...]
    queues: dict[str, QueueInfo]
    intent_to_queue: dict[str, str]
    label_map_sha256: str | None
    queue_map_sha256: str | None


def load_and_validate_contracts(contracts_dir: Path) -> ContractBundle:
    """Load ``label_map.json`` and ``queue_map.json`` and enforce all v1.1.0 invariants."""
    label_map = _load_json(contracts_dir / "label_map.json", "label_map.json")
    queue_map = _load_json(contracts_dir / "queue_map.json", "queue_map.json")

    raw_id2label = label_map.get("id2label")
    raw_label2id = label_map.get("label2id")
    if not isinstance(raw_id2label, dict) or not isinstance(raw_label2id, dict):
        raise StartupValidationError("label_map.json must contain object fields id2label and label2id")

    if label_map.get("num_labels") != NUM_LABELS:
        raise StartupValidationError(
            f"label_map.json num_labels must be {NUM_LABELS}, got {label_map.get('num_labels')!r}"
        )
    if len(raw_id2label) != NUM_LABELS or len(raw_label2id) != NUM_LABELS:
        raise StartupValidationError(
            f"label_map.json must have {NUM_LABELS} entries in id2label and label2id "
            f"(got {len(raw_id2label)} and {len(raw_label2id)})"
        )

    id2label: dict[int, str] = {}
    for idx in range(NUM_LABELS):
        key = str(idx)
        if key not in raw_id2label:
            raise StartupValidationError(f"label_map.json id2label missing index {key!r}")
        name = raw_id2label[key]
        if not isinstance(name, str) or not name:
            raise StartupValidationError(f"label_map.json id2label[{key!r}] must be a non-empty string")
        id2label[idx] = name

    label2id: dict[str, int] = {}
    for name, idx in raw_label2id.items():
        if not isinstance(name, str) or not isinstance(idx, int) or isinstance(idx, bool):
            raise StartupValidationError(f"Invalid label2id entry: {name!r}: {idx!r}")
        label2id[name] = idx

    id_set = set(id2label.values())
    if len(id_set) != NUM_LABELS or id_set != set(label2id.keys()):
        raise StartupValidationError("label_map.json id2label values and label2id keys must match 1:1")

    for idx, name in id2label.items():
        if label2id[name] != idx:
            raise StartupValidationError(
                f"label_map.json round-trip mismatch for {name!r}: {idx} vs {label2id[name]}"
            )

    raw_queues = queue_map.get("queues")
    raw_intent_to_queue = queue_map.get("intent_to_queue")
    if not isinstance(raw_queues, list) or not isinstance(raw_intent_to_queue, dict):
        raise StartupValidationError("queue_map.json must contain queues list and intent_to_queue object")
    if queue_map.get("num_queues") != NUM_QUEUES or len(raw_queues) != NUM_QUEUES:
        raise StartupValidationError(
            f"queue_map.json must define exactly {NUM_QUEUES} queues (got {len(raw_queues)})"
        )

    queues: dict[str, QueueInfo] = {}
    for entry in raw_queues:
        if not isinstance(entry, dict):
            raise StartupValidationError("Each queue entry in queue_map.json must be an object")
        qid = entry.get("id")
        qname = entry.get("name")
        rtier = entry.get("risk_tier")
        if not isinstance(qid, str) or not qid or not isinstance(qname, str) or not qname:
            raise StartupValidationError(f"Invalid queue id/name in queue_map.json: {entry!r}")
        if rtier not in VALID_RISK_TIERS:
            raise StartupValidationError(f"Invalid risk_tier {rtier!r} for queue {qid!r}")
        if qid in queues:
            raise StartupValidationError(f"Duplicate queue id {qid!r} in queue_map.json")
        queues[qid] = QueueInfo(id=qid, name=qname, risk_tier=rtier)

    if len(raw_intent_to_queue) != NUM_LABELS:
        raise StartupValidationError(
            f"queue_map.json intent_to_queue must have {NUM_LABELS} entries "
            f"(got {len(raw_intent_to_queue)})"
        )
    if set(raw_intent_to_queue.keys()) != id_set:
        missing = sorted(id_set - set(raw_intent_to_queue.keys()))
        extra = sorted(set(raw_intent_to_queue.keys()) - id_set)
        raise StartupValidationError(
            f"queue_map.json intent_to_queue labels mismatch label_map.json "
            f"(missing={missing[:5]}, extra={extra[:5]})"
        )

    intent_to_queue: dict[str, str] = {}
    for intent, qid in raw_intent_to_queue.items():
        if not isinstance(qid, str) or qid not in queues:
            raise StartupValidationError(
                f"queue_map.json maps intent {intent!r} to unknown queue {qid!r}"
            )
        intent_to_queue[intent] = qid

    labels = tuple(id2label[i] for i in range(NUM_LABELS))
    return ContractBundle(
        id2label=id2label,
        label2id=label2id,
        labels=labels,
        queues=queues,
        intent_to_queue=intent_to_queue,
        label_map_sha256=label_map.get("label_map_sha256"),
        queue_map_sha256=queue_map.get("queue_map_sha256"),
    )


def load_policy(model_name: ModelName, settings: Settings) -> RoutingPolicy:
    """Load and validate the per-model routing policy (stub may fall back to template)."""
    per_model_path = settings.artifacts_dir / "policy" / f"routing_policy.{model_name}.json"
    if per_model_path.is_file():
        raw = _load_json(per_model_path, f"routing policy for {model_name}")
    elif settings.inference_stub:
        template_path = settings.contracts_dir / "routing_policy.json"
        raw = _load_json(template_path, "contracts/routing_policy.json template")
    else:
        raise StartupValidationError(
            f"Missing live routing policy for {model_name!r}: {per_model_path}. "
            "Export artifacts or set INFERENCE_STUB=true for dev/tests."
        )
    try:
        return RoutingPolicy.model_validate(raw)
    except Exception as exc:
        raise StartupValidationError(f"Invalid routing policy for {model_name!r}: {exc}") from exc


def resolve_runtime_candidate(
    manifest: ActiveModelManifest, runtime_mode: str
) -> tuple[Literal["onnx_int8", "onnx_fp32"], str]:
    """Resolve the serving runtime and relative ONNX path from ``active_model.json``."""
    if runtime_mode == "pytorch":
        raise StartupValidationError(
            "RUNTIME_MODE=pytorch is not supported inside backend/app/ (no torch imports allowed). "
            "Use the local benchmark image adapter for PyTorch FP32 comparisons."
        )
    if runtime_mode == "auto":
        selected = manifest.selected_runtime
    elif runtime_mode in {"onnx_int8", "onnx_fp32"}:
        selected = runtime_mode  # type: ignore[assignment]
    else:
        raise StartupValidationError(f"Unsupported RUNTIME_MODE: {runtime_mode!r}")

    candidate = manifest.candidates.int8 if selected == "onnx_int8" else manifest.candidates.fp32
    return selected, candidate.path


class ModelRunner(Protocol):
    name: ModelName
    model_version: str
    training_rung: int | str | None
    runtime_used: RuntimeUsed
    artifact_sha256: str | None
    base_model: str
    dataset: str

    def predict_logits(self, texts: Sequence[str]) -> np.ndarray: ...
    def close(self) -> None: ...


def _validate_logits(logits: np.ndarray, expected_batch: int, source: str) -> np.ndarray:
    arr = np.asarray(logits, dtype=np.float32)
    if arr.ndim != 2 or arr.shape != (expected_batch, NUM_LABELS):
        raise StartupValidationError(
            f"{source} returned logits shape {arr.shape}, expected ({expected_batch}, {NUM_LABELS})"
        )
    if not np.isfinite(arr).all():
        raise StartupValidationError(f"{source} returned non-finite logits during inference")
    return arr


class StubModelRunner:
    """Deterministic stub runner for unit tests and offline UI development only."""

    def __init__(self, name: ModelName, settings: Settings) -> None:
        self.name = name
        self.model_version = f"{name}-stub"
        self.training_rung: int | str | None = 0 if name == "baseline" else "stub"
        self.runtime_used: RuntimeUsed = "stub"
        self.artifact_sha256: str | None = None
        self.base_model = settings.base_model
        self.dataset = settings.dataset

    def predict_logits(self, texts: Sequence[str]) -> np.ndarray:
        rows = np.empty((len(texts), NUM_LABELS), dtype=np.float32)
        for row_idx, text in enumerate(texts):
            digest = hashlib.sha256(f"{self.name}::{text}".encode("utf-8")).digest()
            seed = int.from_bytes(digest[:8], "big")
            rng = np.random.default_rng(seed)
            logits = rng.normal(loc=0.0, scale=1.0, size=NUM_LABELS).astype(np.float32)
            # Pick a deterministic primary class with slightly higher separation for tuned.
            primary = int(digest[8]) % NUM_LABELS
            secondary = (primary + 1 + (int(digest[9]) % (NUM_LABELS - 1))) % NUM_LABELS
            logits[primary] += 5.5 if self.name == "tuned" else 3.8
            logits[secondary] += 1.2 if self.name == "tuned" else 2.2
            rows[row_idx] = logits
        return _validate_logits(rows, len(texts), f"stub({self.name})")

    def close(self) -> None:
        return None


class OnnxModelRunner:
    """CPU ONNX Runtime runner backed by Rust ``tokenizers``."""

    def __init__(self, name: ModelName, settings: Settings) -> None:
        model_dir = settings.artifacts_dir / "models" / name
        manifest_path = model_dir / "active_model.json"
        raw_manifest = _load_json(manifest_path, f"active_model.json for {name}")
        try:
            manifest = ActiveModelManifest.model_validate(raw_manifest)
        except Exception as exc:
            raise StartupValidationError(f"Invalid active_model.json for {name}: {exc}") from exc

        if manifest.model_name != name:
            raise StartupValidationError(
                f"active_model.json in {model_dir} declares model_name={manifest.model_name!r}, "
                f"expected {name!r}"
            )

        runtime_used, rel_onnx_path = resolve_runtime_candidate(manifest, settings.runtime_mode)
        onnx_path = _resolve_within(model_dir, rel_onnx_path, f"{name} ONNX model path")
        if not onnx_path.is_file():
            raise StartupValidationError(
                f"Missing {runtime_used} model file for {name}: {onnx_path}"
            )

        tokenizer_dir = model_dir / "tokenizer"
        expected_hashes = {
            "tokenizer.json": manifest.tokenization.tokenizer_files_sha256.tokenizer_json,
            "tokenizer_config.json": (
                manifest.tokenization.tokenizer_files_sha256.tokenizer_config_json
            ),
            "special_tokens_map.json": (
                manifest.tokenization.tokenizer_files_sha256.special_tokens_map_json
            ),
        }
        for filename in TOKENIZER_FILES:
            tok_file = tokenizer_dir / filename
            if not tok_file.is_file():
                raise StartupValidationError(f"Missing tokenizer file for {name}: {tok_file}")
            actual = _sha256_file(tok_file)
            if actual != expected_hashes[filename]:
                raise StartupValidationError(
                    f"Tokenizer SHA-256 mismatch for {tok_file}: "
                    f"expected {expected_hashes[filename]}, got {actual}"
                )

        # Lazy imports keep stub-only environments lightweight and avoid side effects at import time.
        import onnxruntime as ort
        from tokenizers import Tokenizer

        tokenizer = Tokenizer.from_file(str(tokenizer_dir / "tokenizer.json"))
        tokenizer.enable_truncation(max_length=manifest.tokenization.max_length)
        pad_id = tokenizer.token_to_id("[PAD]")
        if pad_id is None:
            pad_id = 0
        tokenizer.enable_padding(pad_id=pad_id, pad_token="[PAD]")

        session = ort.InferenceSession(
            str(onnx_path),
            providers=["CPUExecutionProvider"],
        )
        input_names = {inp.name for inp in session.get_inputs()}
        if "input_ids" not in input_names or "attention_mask" not in input_names:
            raise StartupValidationError(
                f"ONNX model {onnx_path} must accept input_ids and attention_mask, got {sorted(input_names)}"
            )

        self.name = name
        self.model_version = manifest.model_version
        self.training_rung: int | str | None = manifest.training_rung
        self.runtime_used: RuntimeUsed = runtime_used
        self.artifact_sha256: str | None = _sha256_file(onnx_path)
        self.base_model = manifest.base_model
        self.dataset = manifest.dataset
        self._tokenizer = tokenizer
        self._session = session
        self._uses_token_type_ids = "token_type_ids" in input_names
        self._output_name = session.get_outputs()[0].name

    def predict_logits(self, texts: Sequence[str]) -> np.ndarray:
        encodings = self._tokenizer.encode_batch(list(texts))
        input_ids = np.array([enc.ids for enc in encodings], dtype=np.int64)
        attention_mask = np.array([enc.attention_mask for enc in encodings], dtype=np.int64)
        feeds: dict[str, np.ndarray] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }
        if self._uses_token_type_ids:
            feeds["token_type_ids"] = np.array([enc.type_ids for enc in encodings], dtype=np.int64)
        outputs = self._session.run([self._output_name], feeds)
        return _validate_logits(outputs[0], len(texts), f"onnx({self.name})")

    def close(self) -> None:
        self._session = None  # type: ignore[assignment]


@dataclass(frozen=True)
class InferenceResult:
    logits: np.ndarray
    runtime_used: RuntimeUsed
    model_version: str


class InferenceEngine:
    """Manages contract loading, per-model policies, runtime runners, and warmup."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.contracts: ContractBundle | None = None
        self.policies: dict[ModelName, RoutingPolicy] = {}
        self.models: dict[ModelName, ModelRunner] = {}
        self.warm: bool = False

    def initialize(self) -> None:
        contracts = load_and_validate_contracts(self.settings.contracts_dir)
        model_names: tuple[ModelName, ...] = ("baseline", "tuned")
        policies: dict[ModelName, RoutingPolicy] = {}
        models: dict[ModelName, ModelRunner] = {}

        if self.settings.runtime_mode == "pytorch" and not self.settings.inference_stub:
            raise StartupValidationError(
                "RUNTIME_MODE=pytorch is not supported inside backend/app/ (no torch imports allowed). "
                "Use the local benchmark image adapter for PyTorch FP32 comparisons."
            )

        for model_name in model_names:
            policies[model_name] = load_policy(model_name, self.settings)
            runner: ModelRunner
            if self.settings.inference_stub:
                runner = StubModelRunner(model_name, self.settings)
            else:
                runner = OnnxModelRunner(model_name, self.settings)
            # Fail fast if output dimension != 77 or logits are non-finite.
            _ = _validate_logits(
                runner.predict_logits(["activate my card"]),
                expected_batch=1,
                source=f"warmup({model_name})",
            )
            models[model_name] = runner

        self.contracts = contracts
        self.policies = policies
        self.models = models
        self.warm = True

    def predict_logits(self, texts: Sequence[str], model: ModelName = "tuned") -> InferenceResult:
        if not self.warm or model not in self.models:
            raise RuntimeError(f"Inference engine not ready for model {model!r}")
        runner = self.models[model]
        logits = runner.predict_logits(texts)
        return InferenceResult(
            logits=logits,
            runtime_used=runner.runtime_used,
            model_version=runner.model_version,
        )

    def close(self) -> None:
        self.warm = False
        for runner in self.models.values():
            runner.close()
        self.models.clear()

    def health_metadata(self) -> dict[str, Any]:
        active_runner = self.models.get("tuned") or next(iter(self.models.values()), None)
        if self.settings.inference_stub:
            runtime_mode = "stub"
        else:
            runtime_mode = self.settings.runtime_mode
        return {
            "status": "ok" if self.warm else "degraded",
            "runtime_mode": runtime_mode,
            "models_loaded": sorted(self.models.keys()),
            "active_precision": active_runner.runtime_used if active_runner else None,
            "base_model": active_runner.base_model if active_runner else self.settings.base_model,
            "dataset": active_runner.dataset if active_runner else self.settings.dataset,
            "training_rung": active_runner.training_rung if active_runner else None,
            "commit_sha": self.settings.commit_sha,
            "artifact_sha256": active_runner.artifact_sha256 if active_runner else None,
            "contract_version": "1.1.0",
            "micro_batching": self.settings.micro_batch_enabled,
            "feedback_storage": self.settings.feedback_storage,
            "otel_enabled": self.settings.otel_enabled,
        }
