"""Strict training-ladder configuration loading, validation, and canonical hashing."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    from contracts_io import (
        CONTRACT_VERSION,
        EXPECTED_DATASET_ID,
        EXPECTED_DATASET_REVISION,
        EXPECTED_MODEL_ID,
        EXPECTED_NUM_LABELS,
        ContractValidationError,
        load_yaml_config,
        sha256_json,
    )
else:
    from .contracts_io import (
        CONTRACT_VERSION,
        EXPECTED_DATASET_ID,
        EXPECTED_DATASET_REVISION,
        EXPECTED_MODEL_ID,
        EXPECTED_NUM_LABELS,
        ContractValidationError,
        load_yaml_config,
        sha256_json,
    )

EXPECTED_MODEL_REVISION = "12040accade4e8a0f71eabdb258fecc2e7e948be"
EXPECTED_MAX_LENGTH = 128
EXPECTED_SEED = 42
EXPECTED_EPOCHS = 3
EXPECTED_EFFECTIVE_BATCH_SIZE = 32
EXPECTED_LABEL_SMOOTHING_VALUES = (0.0, 0.05, 0.10)
ALLOWED_SCHEDULES = frozenset({"linear", "cosine"})
ALLOWED_CLASS_WEIGHT_MODES = frozenset({"none", "inverse_sqrt_normalized"})

_TOP_LEVEL_KEYS = frozenset(
    {
        "schema_version",
        "contract_version",
        "rung",
        "name",
        "label",
        "description",
        "seed",
        "dataset",
        "model",
        "tokenizer",
        "training",
        "optimizer",
        "regularization",
        "class_weighting",
        "augmentation",
        "paths",
    }
)
_DATASET_KEYS = frozenset({"id", "revision", "train_file", "num_labels", "id_prefix"})
_MODEL_KEYS = frozenset({"id", "revision"})
_TOKENIZER_KEYS = frozenset(
    {"id", "revision", "max_length", "add_special_tokens", "use_token_type_ids"}
)
_TRAINING_KEYS = frozenset(
    {
        "epochs",
        "batch_size",
        "grad_accum_steps",
        "effective_batch_size",
        "fp16_amp",
        "early_stopping",
        "gradient_clip_norm",
        "num_workers",
    }
)
_OPTIMIZER_KEYS = frozenset(
    {
        "name",
        "lr",
        "head_lr",
        "weight_decay",
        "llrd_decay",
        "schedule",
        "warmup_ratio",
        "betas",
        "eps",
    }
)
_REG_KEYS = frozenset({"label_smoothing", "rdrop_alpha"})
_CLASS_WEIGHT_KEYS = frozenset({"mode"})
_AUG_KEYS = frozenset(
    {
        "enabled",
        "rate",
        "min_rate",
        "max_rate",
        "methods",
        "applied_to",
        "never_on",
    }
)
_PATH_KEYS = frozenset(
    {
        "label_map",
        "queue_map",
        "splits_schema",
        "splits_contract",
        "splits_manifest",
        "output_dir",
        "cache_dir",
        "training_log_out",
        "augmentation_report_out",
    }
)


def _reject_unknown_keys(section: dict[str, Any], allowed: frozenset[str], name: str) -> None:
    extra = sorted(set(section.keys()) - allowed)
    missing = sorted(allowed - set(section.keys()))
    if extra:
        raise ContractValidationError(f"{name} contains unknown keys: {extra}")
    if missing:
        raise ContractValidationError(f"{name} missing required keys: {missing}")


def _is_real_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_real_num(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _require_hex40(value: Any, field: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 40
        or not all(ch in "0123456789abcdef" for ch in value)
    ):
        raise ContractValidationError(
            f"{field} must be a 40-char lowercase hex SHA, got {value!r}."
        )
    return value


def _check_safe_output_path(path_str: str, field: str) -> None:
    if not isinstance(path_str, str) or not path_str.strip():
        raise ContractValidationError(f"{field} must be a non-empty string.")
    norm = path_str.replace("\\", "/").lower()
    if "contracts/" in norm or norm.endswith("contracts"):
        raise ContractValidationError(f"{field} cannot write inside contracts/: {path_str!r}")
    if "test" in Path(norm).name and "pytest" not in norm:
        raise ContractValidationError(f"{field} looks like a sealed-test path: {path_str!r}")


@dataclass(frozen=True)
class TrainingConfig:
    """Validated immutable training configuration with deterministic config_hash."""

    raw: dict[str, Any]
    config_hash: str
    config_path: str | None = None

    @property
    def rung(self) -> int:
        return int(self.raw["rung"])

    @property
    def name(self) -> str:
        return str(self.raw["name"])

    @property
    def seed(self) -> int:
        return int(self.raw["seed"])

    @property
    def epochs(self) -> int:
        return int(self.raw["training"]["epochs"])

    @property
    def batch_size(self) -> int:
        return int(self.raw["training"]["batch_size"])

    @property
    def grad_accum_steps(self) -> int:
        return int(self.raw["training"]["grad_accum_steps"])

    @property
    def max_length(self) -> int:
        return int(self.raw["tokenizer"]["max_length"])

    @property
    def label_smoothing(self) -> float:
        return float(self.raw["regularization"]["label_smoothing"])

    @property
    def rdrop_alpha(self) -> float:
        return float(self.raw["regularization"]["rdrop_alpha"])

    @property
    def llrd_decay(self) -> float:
        return float(self.raw["optimizer"]["llrd_decay"])

    @property
    def class_weight_mode(self) -> str:
        return str(self.raw["class_weighting"]["mode"])

    @property
    def aug_enabled(self) -> bool:
        return bool(self.raw["augmentation"]["enabled"])


def compute_config_hash(cfg: dict[str, Any]) -> str:
    """Compute canonical SHA-256 hash of a validated training configuration dictionary."""
    return sha256_json(cfg)


def validate_training_config(cfg: Any, *, allow_non_standard_budget: bool = False) -> None:
    """Strictly validate a rung config before any network download or GPU allocation."""
    if not isinstance(cfg, dict):
        raise ContractValidationError("Training config root must be a mapping.")
    _reject_unknown_keys(cfg, _TOP_LEVEL_KEYS, "config")

    if cfg["schema_version"] != CONTRACT_VERSION or cfg["contract_version"] != CONTRACT_VERSION:
        raise ContractValidationError(
            f"schema_version/contract_version must be {CONTRACT_VERSION!r}."
        )

    rung = cfg["rung"]
    if not _is_real_int(rung) or not (0 <= rung <= 4):
        raise ContractValidationError(
            f"rung must be an integer in 0..4 (SupCon rung 5 is not_run), got {rung!r}."
        )
    if not isinstance(cfg["name"], str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", cfg["name"]):
        raise ContractValidationError("name must be a non-empty string.")
    if not isinstance(cfg["label"], str) or not cfg["label"].strip():
        raise ContractValidationError("label must be a non-empty string.")
    if not isinstance(cfg["description"], str) or not cfg["description"].strip():
        raise ContractValidationError("description must be a non-empty string.")
    if not _is_real_int(cfg["seed"]) or cfg["seed"] != EXPECTED_SEED:
        raise ContractValidationError(f"seed must be integer {EXPECTED_SEED}, got {cfg['seed']!r}.")

    ds = cfg["dataset"]
    if not isinstance(ds, dict):
        raise ContractValidationError("dataset must be a mapping.")
    _reject_unknown_keys(ds, _DATASET_KEYS, "dataset")
    if ds["id"] != EXPECTED_DATASET_ID:
        raise ContractValidationError(f"dataset.id must be {EXPECTED_DATASET_ID!r}.")
    if _require_hex40(ds["revision"], "dataset.revision") != EXPECTED_DATASET_REVISION:
        raise ContractValidationError(
            f"dataset.revision must match pinned {EXPECTED_DATASET_REVISION!r}."
        )
    if ds["train_file"] != "data/train-00000-of-00001.parquet":
        raise ContractValidationError("dataset.train_file must refer to the training file only.")
    if not _is_real_int(ds["num_labels"]) or ds["num_labels"] != EXPECTED_NUM_LABELS:
        raise ContractValidationError("dataset.num_labels must be integer 77.")
    if not isinstance(ds["id_prefix"], str) or not ds["id_prefix"].strip():
        raise ContractValidationError("dataset.id_prefix must be a non-empty string.")

    mdl = cfg["model"]
    if not isinstance(mdl, dict):
        raise ContractValidationError("model must be a mapping.")
    _reject_unknown_keys(mdl, _MODEL_KEYS, "model")
    if mdl["id"] != EXPECTED_MODEL_ID:
        raise ContractValidationError(f"model.id must be {EXPECTED_MODEL_ID!r}.")
    if _require_hex40(mdl["revision"], "model.revision") != EXPECTED_MODEL_REVISION:
        raise ContractValidationError(
            f"model.revision must match pinned {EXPECTED_MODEL_REVISION!r}."
        )

    tok = cfg["tokenizer"]
    if not isinstance(tok, dict):
        raise ContractValidationError("tokenizer must be a mapping.")
    _reject_unknown_keys(tok, _TOKENIZER_KEYS, "tokenizer")
    if tok["id"] != EXPECTED_MODEL_ID:
        raise ContractValidationError(f"tokenizer.id must be {EXPECTED_MODEL_ID!r}.")
    if _require_hex40(tok["revision"], "tokenizer.revision") != EXPECTED_MODEL_REVISION:
        raise ContractValidationError(
            f"tokenizer.revision must match pinned {EXPECTED_MODEL_REVISION!r}."
        )
    if not _is_real_int(tok["max_length"]) or tok["max_length"] != EXPECTED_MAX_LENGTH:
        raise ContractValidationError("tokenizer.max_length must be integer 128.")
    if tok["add_special_tokens"] is not True:
        raise ContractValidationError("tokenizer.add_special_tokens must be true.")
    if tok["use_token_type_ids"] is not False:
        raise ContractValidationError("tokenizer.use_token_type_ids must be false for DistilBERT.")

    tr = cfg["training"]
    if not isinstance(tr, dict):
        raise ContractValidationError("training must be a mapping.")
    _reject_unknown_keys(tr, _TRAINING_KEYS, "training")
    for k in ("epochs", "batch_size", "grad_accum_steps", "effective_batch_size"):
        if not _is_real_int(tr[k]) or tr[k] <= 0:
            raise ContractValidationError(f"training.{k} must be a positive integer.")
    if tr["batch_size"] * tr["grad_accum_steps"] != tr["effective_batch_size"]:
        raise ContractValidationError(
            "training.batch_size * training.grad_accum_steps must equal effective_batch_size."
        )
    if not allow_non_standard_budget:
        if tr["epochs"] != EXPECTED_EPOCHS:
            raise ContractValidationError(
                f"training.epochs must be fixed at {EXPECTED_EPOCHS}, got {tr['epochs']!r}."
            )
        if tr["effective_batch_size"] != EXPECTED_EFFECTIVE_BATCH_SIZE:
            raise ContractValidationError(
                f"training.effective_batch_size must be {EXPECTED_EFFECTIVE_BATCH_SIZE}."
            )
    if not isinstance(tr["fp16_amp"], bool):
        raise ContractValidationError("training.fp16_amp must be a boolean.")
    if tr["early_stopping"] is not False:
        raise ContractValidationError("training.early_stopping must be false (fixed epochs).")
    if not _is_real_num(tr["gradient_clip_norm"]) or tr["gradient_clip_norm"] <= 0:
        raise ContractValidationError("training.gradient_clip_norm must be > 0.")
    if not _is_real_int(tr["num_workers"]) or tr["num_workers"] < 0:
        raise ContractValidationError("training.num_workers must be an integer >= 0.")

    opt = cfg["optimizer"]
    if not isinstance(opt, dict):
        raise ContractValidationError("optimizer must be a mapping.")
    _reject_unknown_keys(opt, _OPTIMIZER_KEYS, "optimizer")
    if opt["name"] != "adamw":
        raise ContractValidationError(f"optimizer.name must be 'adamw', got {opt['name']!r}.")
    for k in ("lr", "head_lr", "eps"):
        if not _is_real_num(opt[k]) or float(opt[k]) <= 0:
            raise ContractValidationError(f"optimizer.{k} must be > 0.")
    if not _is_real_num(opt["weight_decay"]) or float(opt["weight_decay"]) < 0:
        raise ContractValidationError("optimizer.weight_decay must be >= 0.")
    if not _is_real_num(opt["llrd_decay"]) or not (0.0 < float(opt["llrd_decay"]) <= 1.0):
        raise ContractValidationError("optimizer.llrd_decay must be in (0, 1].")
    if opt["schedule"] not in ALLOWED_SCHEDULES:
        raise ContractValidationError(
            f"optimizer.schedule must be one of {sorted(ALLOWED_SCHEDULES)}."
        )
    if not _is_real_num(opt["warmup_ratio"]) or not (0.0 <= float(opt["warmup_ratio"]) < 1.0):
        raise ContractValidationError("optimizer.warmup_ratio must be in [0, 1).")
    betas = opt["betas"]
    if (
        not isinstance(betas, list)
        or len(betas) != 2
        or not all(_is_real_num(b) and 0.0 < float(b) < 1.0 for b in betas)
    ):
        raise ContractValidationError("optimizer.betas must be two floats strictly in (0, 1).")

    reg = cfg["regularization"]
    if not isinstance(reg, dict):
        raise ContractValidationError("regularization must be a mapping.")
    _reject_unknown_keys(reg, _REG_KEYS, "regularization")
    ls = reg["label_smoothing"]
    if not _is_real_num(ls) or float(ls) not in EXPECTED_LABEL_SMOOTHING_VALUES:
        raise ContractValidationError(
            f"regularization.label_smoothing must be in {EXPECTED_LABEL_SMOOTHING_VALUES}, got {ls!r}."
        )
    alpha = reg["rdrop_alpha"]
    if not _is_real_num(alpha) or float(alpha) < 0.0:
        raise ContractValidationError("regularization.rdrop_alpha must be >= 0.")

    cw = cfg["class_weighting"]
    if not isinstance(cw, dict):
        raise ContractValidationError("class_weighting must be a mapping.")
    _reject_unknown_keys(cw, _CLASS_WEIGHT_KEYS, "class_weighting")
    if cw["mode"] not in ALLOWED_CLASS_WEIGHT_MODES:
        raise ContractValidationError(
            f"class_weighting.mode must be one of {sorted(ALLOWED_CLASS_WEIGHT_MODES)}."
        )

    aug = cfg["augmentation"]
    if not isinstance(aug, dict):
        raise ContractValidationError("augmentation must be a mapping.")
    _reject_unknown_keys(aug, _AUG_KEYS, "augmentation")
    if not isinstance(aug["enabled"], bool):
        raise ContractValidationError("augmentation.enabled must be a boolean.")
    if aug["applied_to"] != "train_fold_only":
        raise ContractValidationError("augmentation.applied_to must be 'train_fold_only'.")
    if aug["never_on"] != ["val", "test", "oos"]:
        raise ContractValidationError("augmentation.never_on must be ['val', 'test', 'oos'].")
    expected_methods = {"typo/keyboard-neighbor", "contraction/expansion", "dropped_punctuation"}
    if not isinstance(aug["methods"], list) or set(aug["methods"]) != expected_methods:
        raise ContractValidationError(
            f"augmentation.methods must match {sorted(expected_methods)}."
        )
    for k in ("rate", "min_rate", "max_rate"):
        if not _is_real_num(aug[k]) or not (0.0 <= float(aug[k]) <= 1.0):
            raise ContractValidationError(f"augmentation.{k} must be in [0, 1].")
    if not (float(aug["min_rate"]) <= float(aug["rate"]) <= float(aug["max_rate"])):
        raise ContractValidationError("augmentation requires min_rate <= rate <= max_rate.")
    if aug["enabled"] and not (0.10 <= float(aug["rate"]) <= 0.15):
        raise ContractValidationError("Enabled augmentation rate must be within [0.10, 0.15].")

    paths = cfg["paths"]
    if not isinstance(paths, dict):
        raise ContractValidationError("paths must be a mapping.")
    _reject_unknown_keys(paths, _PATH_KEYS, "paths")
    for ro_key in ("label_map", "queue_map", "splits_schema", "splits_contract", "splits_manifest"):
        if not isinstance(paths[ro_key], str) or not paths[ro_key].strip():
            raise ContractValidationError(f"paths.{ro_key} must be a non-empty string.")
    for out_key in ("output_dir", "cache_dir", "training_log_out", "augmentation_report_out"):
        _check_safe_output_path(paths[out_key], f"paths.{out_key}")
    if (
        Path(paths["training_log_out"]).resolve()
        == Path(paths["augmentation_report_out"]).resolve()
    ):
        raise ContractValidationError(
            "paths.training_log_out and paths.augmentation_report_out must be distinct files."
        )

    if not allow_non_standard_budget and (tr["batch_size"] != 32 or tr["grad_accum_steps"] != 1):
        raise ContractValidationError(
            "The fast ladder requires batch_size 32 and one update per batch."
        )
    if opt["weight_decay"] != 0.01 or opt["lr"] != opt["head_lr"]:
        raise ContractValidationError("Expected weight_decay 0.01 and matching lr/head_lr.")
    if rung >= 1 and not (
        opt["schedule"] == "cosine"
        and 0.08 <= opt["warmup_ratio"] <= 0.10
        and opt["llrd_decay"] == 0.90
        and 2e-5 <= opt["head_lr"] <= 3e-5
    ):
        raise ContractValidationError("Rungs 1-4 require the documented LLRD and cosine settings.")
    if rung >= 2 and (alpha not in (0.5, 1.0) or ls not in (0.0, 0.05)):
        raise ContractValidationError(
            "Rungs 2-4 require R-Drop and the eligible smoothing setting."
        )

    # Enforce frozen rung recipe invariants.
    if rung == 0:
        if (
            float(opt["lr"]) != 2e-5
            or float(opt["head_lr"]) != 2e-5
            or float(opt["llrd_decay"]) != 1.0
            or opt["schedule"] != "linear"
            or float(opt["warmup_ratio"]) != 0.0
            or float(ls) != 0.0
            or float(alpha) != 0.0
            or cw["mode"] != "none"
            or aug["enabled"] is not False
        ):
            raise ContractValidationError(
                "Rung 0 vanilla baseline must use lr=2e-5, llrd=1.0, linear, warmup=0, "
                "ls=0, rdrop=0, class_weighting=none, augmentation=false."
            )
    elif rung == 1:
        if (
            float(alpha) != 0.0
            or cw["mode"] != "none"
            or aug["enabled"] is not False
            or float(opt["llrd_decay"]) != 0.90
            or opt["schedule"] != "cosine"
        ):
            raise ContractValidationError(
                "Rung 1 must use llrd_decay=0.90, cosine schedule, no R-Drop, no class weighting, no aug."
            )
    elif rung == 2:
        if float(alpha) <= 0.0 or cw["mode"] != "none" or aug["enabled"] is not False:
            raise ContractValidationError(
                "Rung 2 must enable R-Drop without class weighting or aug."
            )
    elif rung == 3:
        if cw["mode"] != "inverse_sqrt_normalized" or aug["enabled"] is not False:
            raise ContractValidationError(
                "Rung 3 must use inverse_sqrt_normalized class weighting without aug."
            )
    elif rung == 4 and (cw["mode"] != "inverse_sqrt_normalized" or aug["enabled"] is not True):
        raise ContractValidationError("Rung 4 must enable augmentation with class weighting.")


def load_training_config(
    path: Path | str, *, allow_non_standard_budget: bool = False
) -> TrainingConfig:
    """Load, strictly validate, and hash a training YAML config."""
    cfg_path = Path(path)
    raw = load_yaml_config(cfg_path)
    validate_training_config(raw, allow_non_standard_budget=allow_non_standard_budget)
    return TrainingConfig(
        raw=raw, config_hash=compute_config_hash(raw), config_path=cfg_path.as_posix()
    )
