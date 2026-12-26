"""Contract loading, YAML validation, canonical hashing, and atomic I/O helpers."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

import yaml

CONTRACT_VERSION = "1.2.0"
EXPECTED_DATASET_ID = "PolyAI/banking77"
EXPECTED_DATASET_REVISION = "1846984189f2bc0ac51c6fc3a600fa9e1714e0c6"
EXPECTED_MODEL_ID = "distilbert/distilbert-base-uncased"
EXPECTED_NUM_LABELS = 77
EXPECTED_NUM_QUEUES = 8
EXPECTED_RISK_TIERS = ("HIGH", "MEDIUM", "LOW")
EXPECTED_QUIRKY_LABELS: dict[str, str] = {
    "51": "Refund_not_showing_up",
    "53": "reverted_card_payment?",
}


class ContractValidationError(ValueError):
    """Raised when a frozen contract map or YAML config fails strict validation."""


def canonical_json_bytes(obj: Any) -> bytes:
    """Serialize *obj* to canonical UTF-8 JSON bytes used for contract SHA-256 digests."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
        "utf-8"
    )


def sha256_bytes(data: bytes) -> str:
    """Return the lowercase hexadecimal SHA-256 digest of *data*."""
    return hashlib.sha256(data).hexdigest()


def sha256_json(obj: Any) -> str:
    """Return the SHA-256 digest of the canonical UTF-8 JSON representation of *obj*."""
    return sha256_bytes(canonical_json_bytes(obj))


def sha256_file(path: Path | str, chunk_size: int = 1024 * 1024) -> str:
    """Stream-hash a file with SHA-256 without loading the entire file into memory."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write_text(path: Path | str, content: str, encoding: str = "utf-8") -> None:
    """Atomically write *content* to *path* using a sibling temp file and os.replace."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding=encoding, newline="\n") as fh:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def atomic_write_json(path: Path | str, obj: Any, indent: int = 2) -> None:
    """Atomically write *obj* as UTF-8 LF JSON with a trailing newline."""
    payload = json.dumps(obj, indent=indent, ensure_ascii=False) + "\n"
    atomic_write_text(path, payload)


def load_json(path: Path | str) -> Any:
    """Load and parse a UTF-8 JSON file, raising ContractValidationError on malformed input."""
    file_path = Path(path)
    try:
        return json.loads(file_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ContractValidationError(f"Failed to load JSON from {file_path}: {exc}") from exc


def load_yaml_config(path: Path | str) -> dict[str, Any]:
    """Load a YAML configuration file and require a top-level mapping."""
    file_path = Path(path)
    try:
        data = yaml.safe_load(file_path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ContractValidationError(f"Failed to load YAML from {file_path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ContractValidationError(f"YAML config {file_path} must be a top-level mapping.")
    return data


def _require_hex40(value: Any, field_name: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 40
        or not all(ch in "0123456789abcdef" for ch in value)
    ):
        raise ContractValidationError(f"{field_name} must be a 40-char lowercase hex SHA.")
    return value


def validate_banking77_config(cfg: dict[str, Any]) -> None:
    """Validate ml/configs/banking77.yaml invariants strictly."""
    for key in (
        "contract_version",
        "schema_version",
        "seed",
        "max_length",
        "dataset",
        "model",
        "tokenizer",
        "splits",
        "paths",
    ):
        if key not in cfg:
            raise ContractValidationError(f"banking77 config missing required key: {key}")
    if cfg["contract_version"] != CONTRACT_VERSION or cfg["schema_version"] != CONTRACT_VERSION:
        raise ContractValidationError(
            f"Config contract_version/schema_version must be {CONTRACT_VERSION!r}."
        )
    if cfg["seed"] != 42 or isinstance(cfg["seed"], bool):
        raise ContractValidationError(f"Config seed must be integer 42, got {cfg['seed']!r}.")
    if cfg["max_length"] != 128 or isinstance(cfg["max_length"], bool):
        raise ContractValidationError(
            f"Config max_length must be integer 128, got {cfg['max_length']!r}."
        )
    ds = cfg["dataset"]
    if not isinstance(ds, dict):
        raise ContractValidationError("dataset section must be a mapping.")
    if ds.get("id") != EXPECTED_DATASET_ID:
        raise ContractValidationError(f"dataset.id must be {EXPECTED_DATASET_ID!r}.")
    _require_hex40(ds.get("revision"), "dataset.revision")
    if ds.get("num_labels") != EXPECTED_NUM_LABELS:
        raise ContractValidationError("dataset.num_labels must be 77.")
    if ds.get("license") != "CC-BY-4.0":
        raise ContractValidationError("dataset.license must be 'CC-BY-4.0'.")
    splits_src = ds.get("source_splits")
    if (
        not isinstance(splits_src, dict)
        or splits_src.get("train") != 10003
        or splits_src.get("test") != 3080
    ):
        raise ContractValidationError(
            "dataset.source_splits must be {'train': 10003, 'test': 3080}."
        )
    if not isinstance(ds.get("train_file"), str) or "test" in ds["train_file"].lower():
        raise ContractValidationError("dataset.train_file must point only to the training file.")

    for sec in ("model", "tokenizer"):
        block = cfg[sec]
        if not isinstance(block, dict):
            raise ContractValidationError(f"{sec} section must be a mapping.")
        if block.get("id") != EXPECTED_MODEL_ID:
            raise ContractValidationError(
                f"{sec}.id must be {EXPECTED_MODEL_ID!r}, got {block.get('id')!r}."
            )
        _require_hex40(block.get("revision"), f"{sec}.revision")

    sp = cfg["splits"]
    if not isinstance(sp, dict):
        raise ContractValidationError("splits section must be a mapping.")
    if (
        sp.get("val_size") != 1000
        or sp.get("train_fit_size") != 9003
        or sp.get("test_size") != 3080
        or sp.get("n_folds") != 5
        or sp.get("fold_seed") != 42
    ):
        raise ContractValidationError("splits counts/folds/fold_seed do not match frozen protocol.")

    paths = cfg["paths"]
    if not isinstance(paths, dict):
        raise ContractValidationError("paths section must be a mapping.")
    for req_path_key in (
        "label_map",
        "queue_map",
        "splits_schema",
        "splits_contract",
        "splits_out",
        "audit_report_out",
    ):
        if not isinstance(paths.get(req_path_key), str) or not paths[req_path_key].strip():
            raise ContractValidationError(f"paths.{req_path_key} must be a non-empty string.")
    if Path(paths["splits_out"]).as_posix() == Path(paths["splits_contract"]).as_posix():
        raise ContractValidationError(
            "paths.splits_out must not overwrite the compact tracked paths.splits_contract."
        )
    if Path(paths["splits_out"]).as_posix().endswith("contracts/splits.json"):
        raise ContractValidationError(
            "paths.splits_out must never point to tracked contracts/splits.json."
        )


def validate_ingest_config(cfg: dict[str, Any]) -> None:
    """Validate ml/configs/ingest.yaml enforces eval-only rules and documented aliases."""
    if cfg.get("contract_version") != CONTRACT_VERSION:
        raise ContractValidationError(
            f"ingest config contract_version must be {CONTRACT_VERSION!r}."
        )
    if cfg.get("source") != "event_day_input":
        raise ContractValidationError("ingest config source must be 'event_day_input'.")
    if cfg.get("evaluation_only") is not True or cfg.get("used_for_training") is not False:
        raise ContractValidationError("ingest config must remain strictly evaluation_only.")
    for forbidden in (
        "allow_training",
        "allow_calibration",
        "allow_threshold_fitting",
        "allow_model_selection",
        "allow_llm_calls",
    ):
        if cfg.get(forbidden) is not False:
            raise ContractValidationError(f"ingest config {forbidden} must be false.")

    matching = cfg.get("column_matching")
    if (
        not isinstance(matching, dict)
        or not matching.get("case_insensitive")
        or not matching.get("trim_whitespace")
        or not matching.get("require_exactly_one_text_match")
    ):
        raise ContractValidationError("ingest column_matching flags must preserve doc rules.")

    cols = cfg.get("columns")
    if not isinstance(cols, dict):
        raise ContractValidationError("ingest config missing columns section.")
    expected_aliases = {
        "text": {"text", "message", "customer_message", "query", "utterance", "input", "body"},
        "id": {"id", "ticket_id", "row_id", "message_id"},
        "label": {"label", "intent", "intent_name", "category", "label_name", "true_intent"},
    }
    for col, req_set in expected_aliases.items():
        block = cols.get(col)
        if not isinstance(block, dict) or not isinstance(block.get("aliases"), list):
            raise ContractValidationError(f"ingest columns.{col}.aliases must be a list.")
        found = set(block["aliases"])
        missing = sorted(req_set - found)
        if missing:
            raise ContractValidationError(f"ingest columns.{col}.aliases missing: {missing}")


def validate_label_map(obj: Any) -> dict[str, str]:
    """Validate label_map.json strictly and return its canonical id2label mapping."""
    if not isinstance(obj, dict):
        raise ContractValidationError("label_map must be a JSON object.")
    if obj.get("contract_version") != CONTRACT_VERSION:
        raise ContractValidationError(f"label_map contract_version must be {CONTRACT_VERSION!r}.")
    if obj.get("dataset") != EXPECTED_DATASET_ID:
        raise ContractValidationError(f"label_map dataset must be {EXPECTED_DATASET_ID!r}.")
    if obj.get("dataset_revision") != EXPECTED_DATASET_REVISION:
        raise ContractValidationError("label_map dataset_revision does not match pinned revision.")
    if obj.get("num_labels") != EXPECTED_NUM_LABELS or isinstance(obj.get("num_labels"), bool):
        raise ContractValidationError("label_map num_labels must be integer 77.")

    id2label = obj.get("id2label")
    label2id = obj.get("label2id")
    if not isinstance(id2label, dict) or not isinstance(label2id, dict):
        raise ContractValidationError("label_map id2label and label2id must be objects.")

    expected_keys = [str(i) for i in range(EXPECTED_NUM_LABELS)]
    if set(id2label.keys()) != set(expected_keys) or len(id2label) != EXPECTED_NUM_LABELS:
        raise ContractValidationError("label_map id2label keys must be exactly '0'..'76'.")

    labels_ordered = [id2label[k] for k in expected_keys]
    if any(not isinstance(label, str) or not label for label in labels_ordered):
        raise ContractValidationError("label_map id2label values must be non-empty strings.")
    if len(set(labels_ordered)) != EXPECTED_NUM_LABELS:
        raise ContractValidationError("label_map id2label contains duplicate label strings.")
    if len(label2id) != EXPECTED_NUM_LABELS or set(label2id.keys()) != set(labels_ordered):
        raise ContractValidationError("label_map label2id keys must equal id2label values exactly.")

    for idx_str, label in id2label.items():
        idx = int(idx_str)
        mapped = label2id.get(label)
        if isinstance(mapped, bool) or mapped != idx:
            raise ContractValidationError(
                f"label_map round-trip mismatch for {idx_str}:{label!r} -> {mapped!r}."
            )

    for idx_str, expected_name in EXPECTED_QUIRKY_LABELS.items():
        actual = id2label.get(idx_str)
        if actual != expected_name:
            raise ContractValidationError(
                f"Quirky label mismatch at index {idx_str}: expected {expected_name!r}, got {actual!r}."
            )

    stored_hash = obj.get("label_map_sha256")
    computed_hash = sha256_json(id2label)
    if stored_hash != computed_hash:
        raise ContractValidationError(
            f"label_map_sha256 mismatch: stored {stored_hash!r}, computed {computed_hash!r}."
        )
    return {k: id2label[k] for k in expected_keys}


def validate_queue_map(obj: Any, label_map: dict[str, Any] | None = None) -> dict[str, str]:
    """Validate queue_map.json strictly (8 queues, 77 exact intent keys, SHA-256)."""
    if not isinstance(obj, dict):
        raise ContractValidationError("queue_map must be a JSON object.")
    if obj.get("contract_version") != CONTRACT_VERSION:
        raise ContractValidationError(f"queue_map contract_version must be {CONTRACT_VERSION!r}.")
    if obj.get("num_queues") != EXPECTED_NUM_QUEUES or isinstance(obj.get("num_queues"), bool):
        raise ContractValidationError("queue_map num_queues must be integer 8.")
    if obj.get("num_labels") != EXPECTED_NUM_LABELS or isinstance(obj.get("num_labels"), bool):
        raise ContractValidationError("queue_map num_labels must be integer 77.")

    risk_tiers = obj.get("risk_tiers")
    if (
        not isinstance(risk_tiers, list)
        or set(risk_tiers) != set(EXPECTED_RISK_TIERS)
        or len(risk_tiers) != 3
    ):
        raise ContractValidationError("queue_map risk_tiers must be HIGH, MEDIUM, LOW.")

    queues = obj.get("queues")
    if not isinstance(queues, list) or len(queues) != EXPECTED_NUM_QUEUES:
        raise ContractValidationError("queue_map queues must contain exactly 8 queue objects.")
    queue_ids: set[str] = set()
    for entry in queues:
        if not isinstance(entry, dict):
            raise ContractValidationError("Each queue entry must be an object.")
        qid = entry.get("id")
        tier = entry.get("risk_tier")
        if not isinstance(qid, str) or not qid.strip():
            raise ContractValidationError("Each queue id must be a non-empty string.")
        if qid in queue_ids:
            raise ContractValidationError(f"Duplicate queue id: {qid!r}.")
        if tier not in EXPECTED_RISK_TIERS:
            raise ContractValidationError(f"Queue {qid!r} has invalid risk_tier {tier!r}.")
        queue_ids.add(qid)

    intent_to_queue = obj.get("intent_to_queue")
    if not isinstance(intent_to_queue, dict) or len(intent_to_queue) != EXPECTED_NUM_LABELS:
        raise ContractValidationError("queue_map intent_to_queue must map exactly 77 intents.")

    counts = {qid: 0 for qid in queue_ids}
    for intent, qid in intent_to_queue.items():
        if not isinstance(intent, str) or not isinstance(qid, str) or qid not in queue_ids:
            raise ContractValidationError(
                f"Invalid intent_to_queue mapping: {intent!r} -> {qid!r}."
            )
        counts[qid] += 1
    empty_queues = sorted(qid for qid, n in counts.items() if n == 0)
    if empty_queues:
        raise ContractValidationError(f"Queues without mapped intents: {empty_queues}")

    if label_map is not None:
        id2label = validate_label_map(label_map)
        expected_labels = set(id2label.values())
        actual_labels = set(intent_to_queue.keys())
        if actual_labels != expected_labels:
            missing = sorted(expected_labels - actual_labels)[:5]
            extra = sorted(actual_labels - expected_labels)[:5]
            raise ContractValidationError(
                f"77/77 intent_to_queue mismatch vs label_map: missing={missing}, extra={extra}."
            )

    canonical = {
        "intent_to_queue": intent_to_queue,
        "queues": sorted(queues, key=lambda q: q["id"]),
    }
    stored_hash = obj.get("queue_map_sha256")
    computed_hash = sha256_json(canonical)
    if stored_hash != computed_hash:
        raise ContractValidationError(
            f"queue_map_sha256 mismatch: stored {stored_hash!r}, computed {computed_hash!r}."
        )
    return dict(intent_to_queue)


def verify_hf_class_label_names(hf_names: list[str], label_map: dict[str, Any]) -> None:
    """Assert HF ClassLabel names match label_map.json verbatim in exact numeric order."""
    id2label = validate_label_map(label_map)
    expected = [id2label[str(i)] for i in range(EXPECTED_NUM_LABELS)]
    if len(hf_names) != EXPECTED_NUM_LABELS:
        raise ContractValidationError(
            f"HF ClassLabel length mismatch: expected {EXPECTED_NUM_LABELS}, got {len(hf_names)}."
        )
    for idx, (actual_name, expected_name) in enumerate(zip(hf_names, expected, strict=True)):
        if actual_name != expected_name:
            raise ContractValidationError(
                f"Label mismatch at index {idx}: HF={actual_name!r}, contract={expected_name!r}."
            )
