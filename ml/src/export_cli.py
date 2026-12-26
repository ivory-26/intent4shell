"""Isolated CLI for Issue #6 export dry-run, candidate verification, illustrative E2E, and production.

Strict safety boundaries:
- A CLI boolean flag alone NEVER authorizes a production run or activation.
- `--dry-run` checks deps and evidence validity without ever claiming readiness from file paths alone.
- `--verify-candidate` runs non-activating pre-freeze verification (requires approved identity record,
  never requires a freeze flag, never emits `provenance="measured"` activation).
- `--illustrative-e2e` always emits `provenance="illustrative"` in a fresh temp directory.
- `--production` delegates to the real orchestrator and fails closed if any trusted record,
  freeze authorization, or replay binding is absent.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

if __package__ in (None, ""):
    from contracts_io import load_json, sha256_file
    from export_guards import (
        EXPECTED_NUM_LABELS,
        require_hex64,
        require_strict_int,
        validate_approved_run_record,
    )
    from export_orchestrator import run_production_export, validate_checkpoint_descriptor
else:
    from .contracts_io import load_json, sha256_file
    from .export_guards import (
        EXPECTED_NUM_LABELS,
        require_hex64,
        require_strict_int,
        validate_approved_run_record,
    )
    from .export_orchestrator import run_production_export, validate_checkpoint_descriptor

ALLOWED_PRODUCTION_ADAPTERS = frozenset({"native"})
_GIT_SHA_RE = re.compile(r"^[0-9a-f]{7,40}$")
_REQUIRED_SEALED_RECEIPT_HEX = (
    "results_sha256",
    "freeze_sha256",
    "split_manifest_sha256",
    "paired_ids_sha256",
)


def _inspect_evidence_files(args: argparse.Namespace) -> dict[str, Any]:
    """Check presence AND structural validity indicators (never trust existence alone)."""
    missing: list[str] = []
    invalid: list[str] = []
    for attr, label in (
        ("plan", "--plan"),
        ("descriptor", "--descriptor"),
        ("approval_record", "--approval-record"),
        ("policy_fp32", "--policy-fp32"),
        ("policy_fp32_runtime_record", "--policy-fp32-runtime-record"),
        ("val_replay_bundle", "--val-replay-bundle"),
    ):
        val = getattr(args, attr, None)
        if not val or not Path(val).is_file():
            missing.append(label)
    if args.approval_record and Path(args.approval_record).is_file():
        try:
            doc = load_json(Path(args.approval_record))
            if doc.get("status") != "approved" or not str(doc.get("approved_by") or "").strip():
                invalid.append("--approval-record (status != 'approved' or missing approved_by)")
        except Exception as exc:
            invalid.append(f"--approval-record ({exc})")
    return {"missing": missing, "invalid": invalid}


def _cmd_dry_run(args: argparse.Namespace) -> int:
    deps = {
        pkg: bool(importlib.util.find_spec(pkg))
        for pkg in ("torch", "transformers", "onnx", "onnxruntime")
    }
    check = _inspect_evidence_files(args)
    report: dict[str, Any] = {
        "mode": "dry_run",
        "models": args.models,
        "gate_split": args.gate_split,
        "deps": deps,
        "missing_production_evidence": check["missing"],
        "invalid_evidence": check["invalid"],
        # Path existence alone NEVER proves readiness; full cryptographic/replay checks run at execution time.
        "ready_for_production_export": False,
        "note": (
            "Dry-run loads zero checkpoints, writes zero artifacts, and never claims readiness "
            "from file path existence alone."
        ),
    }
    print(json.dumps(report, indent=2))
    return 0


def run_candidate_verification_orchestration(
    *,
    descriptor: dict[str, Any],
    approval_record: dict[str, Any],
    contract_root: Path,
    out_dir: Path,
    policy_fp32_path: Path,
    val_eval_inputs: dict[str, Any],
    git_sha: str,
    config_sha256: str,
    model_version: str,
    training_rung: int,
    export_fn: Any,
    quantize_fn: Any | None = None,
) -> dict[str, Any]:
    """Non-activating pre-freeze candidate verification (no freeze flag required; never 'measured')."""
    if __package__ in (None, ""):
        from export_orchestrator import run_fixture_export_for_tests
    else:
        from .export_orchestrator import run_fixture_export_for_tests

    lm = load_json(contract_root / "label_map.json")
    splits = load_json(contract_root / "splits.json")
    id2label = dict(lm["id2label"])
    verified = validate_checkpoint_descriptor(descriptor, expected_id2label=id2label)
    validate_approved_run_record(
        approval_record,
        descriptor={**descriptor, **verified},
        expected_model_version=model_version,
        expected_training_rung=training_rung,
        expected_label_map_sha256=sha256_file(contract_root / "label_map.json"),
        expected_split_manifest_sha256=splits["split_manifest_sha256"],
        expected_config_sha256=config_sha256,
    )
    res = run_fixture_export_for_tests(
        descriptor=descriptor,
        contract_root=contract_root,
        out_dir=out_dir,
        policy_fp32_path=policy_fp32_path,
        val_eval_inputs=val_eval_inputs,
        git_sha=git_sha,
        config_sha256=config_sha256,
        model_version=model_version,
        training_rung=training_rung,
        export_fn=export_fn,
        quantize_fn=quantize_fn,
    )
    return {**res, "activation": False, "verification_mode": "non_activating_pre_freeze"}


def _cmd_verify_candidate(args: argparse.Namespace) -> int:
    conflicting = [
        flag
        for flag, present in (
            ("--checkpoint-identity-confirmed", args.checkpoint_identity_confirmed),
            ("--model-freeze-confirmed", args.model_freeze_confirmed),
            ("--freeze-record", args.freeze_record is not None),
            ("--val-replay-bundle", args.val_replay_bundle is not None),
            ("--policy-fp32", args.policy_fp32 is not None),
            ("--policy-fp32-runtime-record", args.policy_fp32_runtime_record is not None),
        )
        if present
    ]
    if conflicting:
        print(
            json.dumps(
                {
                    "status": "BLOCKED",
                    "reason": "conflicting_flags_for_verify_candidate",
                    "conflicting": conflicting,
                    "activation": False,
                },
                indent=2,
            ),
            file=sys.stderr,
        )
        return 2
    for attr, flag in (
        ("out_dir", "--out-dir"),
        ("descriptor", "--descriptor"),
        ("approval_record", "--approval-record"),
        ("model_version", "--model-version"),
        ("config_sha256", "--config-sha256"),
    ):
        if getattr(args, attr, None) is None or (
            isinstance(getattr(args, attr), str) and not str(getattr(args, attr)).strip()
        ):
            print(
                json.dumps({"status": "BLOCKED", "reason": f"missing {flag}", "activation": False}),
                file=sys.stderr,
            )
            return 2
    if args.training_rung is None:
        print(
            json.dumps(
                {"status": "BLOCKED", "reason": "missing --training-rung", "activation": False}
            ),
            file=sys.stderr,
        )
        return 2
    for attr, flag in (("descriptor", "--descriptor"), ("approval_record", "--approval-record")):
        path = Path(getattr(args, attr))
        if not path.is_file() or path.is_symlink():
            print(
                json.dumps(
                    {
                        "status": "BLOCKED",
                        "reason": f"{flag} missing or symlink",
                        "activation": False,
                    }
                ),
                file=sys.stderr,
            )
            return 2
    try:
        desc = load_json(Path(args.descriptor))
        approval = load_json(Path(args.approval_record))
        if __package__ in (None, ""):
            from candidate_verify import verify_fp32_candidate
        else:
            from .candidate_verify import verify_fp32_candidate

        report = verify_fp32_candidate(
            descriptor=desc,
            approval_record=approval,
            contract_root=Path(args.contracts),
            out_dir=Path(args.out_dir),
            model_version=str(args.model_version),
            training_rung=int(args.training_rung),
            config_sha256=str(args.config_sha256),
            smoke_texts_path=Path(args.smoke_texts_json) if args.smoke_texts_json else None,
            config_json_path=Path(args.config_json) if args.config_json else None,
        )
    except Exception as exc:
        print(
            json.dumps(
                {
                    "status": "BLOCKED",
                    "reason": str(exc),
                    "error_type": type(exc).__name__,
                    "activation": False,
                },
                indent=2,
            ),
            file=sys.stderr,
        )
        return 2
    print(json.dumps(report, indent=2))
    return 0 if report.get("status") == "GRAPH_SMOKE_VERIFIED" else 1


def _require_regular_file(path: Path | None, flag: str) -> Path:
    if path is None or not path.is_file() or path.is_symlink():
        raise ValueError(f"{flag} must be an existing regular non-symlink file.")
    return path


def _load_json_dict(path: Path | None, flag: str) -> dict[str, Any]:
    checked = _require_regular_file(path, flag)
    doc = load_json(checked)
    if not isinstance(doc, dict):
        raise ValueError(f"{flag} must contain a JSON object.")
    return doc


def _read_sealed_test_count(sealed_state_path: Path) -> dict[str, Any]:
    """Validate optional sealed-test state/receipt without reading official test rows."""
    doc = _load_json_dict(sealed_state_path, "--sealed-state")
    status = doc.get("status")
    cnt = doc.get("test_eval_count")
    if isinstance(cnt, bool) or not isinstance(cnt, int) or cnt not in (0, 1):
        raise ValueError(f"Invalid --sealed-state test_eval_count: {cnt!r} (expected 0 or 1).")
    if status in ("not_run", "unrun"):
        if cnt != 0:
            raise ValueError(f"--sealed-state status={status!r} requires test_eval_count == 0.")
        return {
            "test_eval_count_checked": True,
            "test_eval_count": 0,
            "sealed_test_status": status,
        }
    if status == "completed":
        if cnt != 1:
            raise ValueError("--sealed-state status='completed' requires test_eval_count == 1.")
        if doc.get("results_saved") is not True:
            raise ValueError("--sealed-state status='completed' requires results_saved == true.")
        if not str(doc.get("release_captain") or "").strip():
            raise ValueError("--sealed-state status='completed' missing release_captain.")
        for key in _REQUIRED_SEALED_RECEIPT_HEX:
            require_hex64(doc.get(key), f"--sealed-state.{key}")
        return {
            "test_eval_count_checked": True,
            "test_eval_count": 1,
            "sealed_test_status": "completed",
        }
    raise ValueError(
        f"Invalid or locked --sealed-state status={status!r}; cannot verify test_eval_count."
    )


def _validate_freeze_record(
    freeze_doc: Mapping[str, Any],
    *,
    model_name: str,
    model_version: str,
    training_rung: int,
    checkpoint_sha256: str,
    config_sha256: str,
    split_manifest_sha256: str,
    label_map_sha256: str,
    git_sha: str,
) -> str:
    if freeze_doc.get("status") != "frozen":
        raise ValueError("freeze_record_not_frozen")
    if not str(freeze_doc.get("release_captain") or "").strip():
        raise ValueError("freeze_record missing release_captain.")
    freeze_sha = require_hex64(freeze_doc.get("freeze_sha256"), "freeze_record.freeze_sha256")
    if freeze_doc.get("split_manifest_sha256") != split_manifest_sha256:
        raise ValueError("freeze_record split_manifest_sha256 mismatch.")
    if freeze_doc.get("label_map_sha256") != label_map_sha256:
        raise ValueError("freeze_record label_map_sha256 mismatch.")
    if freeze_doc.get("git_sha") is not None and freeze_doc.get("git_sha") != git_sha:
        raise ValueError("freeze_record git_sha mismatch.")
    models = freeze_doc.get("models")
    if not isinstance(models, Mapping) or model_name not in models:
        raise ValueError(f"freeze_record missing entry for model role {model_name!r}.")
    entry = models[model_name]
    if not isinstance(entry, Mapping):
        raise ValueError(f"freeze_record.models.{model_name} must be an object.")
    if entry.get("model_version") != model_version:
        raise ValueError("freeze_record model_version mismatch.")
    if (
        require_strict_int(
            entry.get("training_rung"),
            f"freeze_record.models.{model_name}.training_rung",
            min_value=0,
        )
        != training_rung
    ):
        raise ValueError("freeze_record training_rung mismatch.")
    if entry.get("checkpoint_sha256") != checkpoint_sha256:
        raise ValueError("freeze_record checkpoint_sha256 mismatch.")
    if entry.get("config_sha256") != config_sha256:
        raise ValueError("freeze_record config_sha256 mismatch.")
    return freeze_sha


def _load_val_replay_bundle(bundle_path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load non-pickle JSON + NPZ validation replay bundle with strict key checks."""
    doc = _load_json_dict(bundle_path, "--val-replay-bundle")
    npz_ref = doc.get("val_logits_npz")
    prov = doc.get("provenance")
    if not isinstance(npz_ref, str) or not npz_ref.strip() or not isinstance(prov, dict):
        raise ValueError("--val-replay-bundle must contain 'val_logits_npz' and 'provenance'.")
    raw_npz = Path(npz_ref)
    npz_path = raw_npz if raw_npz.is_absolute() else (bundle_path.parent / raw_npz)
    if not npz_path.is_file() or npz_path.is_symlink():
        raise ValueError("--val-replay-bundle val_logits_npz missing or symlink.")
    with np.load(npz_path, allow_pickle=False) as ar:
        for req in ("val_ids_fp32", "labels", "fp32_logits"):
            if req not in ar.files:
                raise ValueError(f"val_logits_npz missing required array: {req!r}.")
        val_eval_inputs: dict[str, Any] = {
            "val_ids_fp32": [str(x) for x in ar["val_ids_fp32"].tolist()],
            "labels": np.asarray(ar["labels"]),
            "fp32_logits": np.asarray(ar["fp32_logits"], dtype=np.float64),
        }
        has_ids_i = "val_ids_int8" in ar.files
        has_z_i = "int8_logits" in ar.files
        if has_ids_i != has_z_i:
            raise ValueError(
                "val_logits_npz must include both val_ids_int8 and int8_logits or neither."
            )
        if has_ids_i and has_z_i:
            val_eval_inputs["val_ids_int8"] = [str(x) for x in ar["val_ids_int8"].tolist()]
            val_eval_inputs["int8_logits"] = np.asarray(ar["int8_logits"], dtype=np.float64)
    return val_eval_inputs, prov


def _load_supervised_labels_json(path: Path) -> dict[str, int]:
    raw = _load_json_dict(path, "--supervised-labels-json")
    out: dict[str, int] = {}
    for k, v in raw.items():
        if not isinstance(k, str) or not k.strip():
            raise ValueError("--supervised-labels-json keys must be non-empty strings.")
        lbl = require_strict_int(v, f"supervised_labels[{k}]", min_value=0)
        if lbl >= EXPECTED_NUM_LABELS:
            raise ValueError(f"supervised_labels[{k}] out of range 0..{EXPECTED_NUM_LABELS - 1}.")
        out[k] = lbl
    return out


def _build_production_adapters(
    *,
    adapter: str,
    descriptor: Mapping[str, Any],
    approval_record: Mapping[str, Any],
    expected_id2label: Mapping[str, str],
    expected_label_map_sha256: str,
    expected_split_manifest_sha256: str,
    expected_config_sha256: str,
    expected_model_version: str,
    expected_training_rung: int,
    config_json_path: Path | None,
    include_int8: bool,
) -> tuple[Any, Any | None]:
    """Construct trusted allowlisted CPU export/quantization adapters after all checks pass."""
    if adapter not in ALLOWED_PRODUCTION_ADAPTERS:
        raise ValueError(
            f"Unsupported --adapter {adapter!r}; allowed: {sorted(ALLOWED_PRODUCTION_ADAPTERS)}."
        )
    if __package__ in (None, ""):
        from export_adapters import (
            build_real_fp32_export_fn,
            build_real_int8_quantize_fn,
            load_approved_distilbert_cpu,
        )
    else:
        from .export_adapters import (
            build_real_fp32_export_fn,
            build_real_int8_quantize_fn,
            load_approved_distilbert_cpu,
        )
    cfg_override = None
    if config_json_path is not None:
        from transformers import DistilBertConfig

        cfg_override = DistilBertConfig.from_json_file(
            str(_require_regular_file(config_json_path, "--config-json"))
        )
    model, _tok = load_approved_distilbert_cpu(
        descriptor=descriptor,
        approval_record=approval_record,
        expected_id2label=expected_id2label,
        expected_label_map_sha256=expected_label_map_sha256,
        expected_split_manifest_sha256=expected_split_manifest_sha256,
        expected_config_sha256=expected_config_sha256,
        expected_model_version=expected_model_version,
        expected_training_rung=expected_training_rung,
        config_override=cfg_override,
    )
    export_fn = build_real_fp32_export_fn(model)
    quantize_fn = build_real_int8_quantize_fn() if include_int8 else None
    return export_fn, quantize_fn


def _cmd_prefreeze_stage(args: argparse.Namespace) -> int:
    """Validate and stage pre-freeze manifest/inventory WITHOUT requiring a final freeze tag."""
    if args.out_dir is None:
        print(json.dumps({"status": "BLOCKED", "reason": "missing --out-dir"}), file=sys.stderr)
        return 2
    out_dir = Path(args.out_dir).resolve()
    if not out_dir.is_dir():
        print(
            json.dumps(
                {
                    "status": "BLOCKED",
                    "reason": "out_dir_must_be_existing_staged_bundle_directory",
                }
            ),
            file=sys.stderr,
        )
        return 2
    if __package__ in (None, ""):
        from bundle_manifest import build_root_artifact_manifest, verify_root_artifact_manifest
    else:
        from .bundle_manifest import build_root_artifact_manifest, verify_root_artifact_manifest
    mode = "postfreeze" if args.require_full_reports else "prefreeze"
    if args.build_manifest:
        try:
            man_path = build_root_artifact_manifest(out_dir, include_reports=True, mode=mode)
        except Exception as exc:
            print(
                json.dumps(
                    {"status": "BLOCKED", "reason": str(exc), "error_type": type(exc).__name__}
                ),
                file=sys.stderr,
            )
            return 2
    else:
        man_path = out_dir / "MANIFEST.prefreeze.sha256"
        if not man_path.is_file():
            man_path = out_dir / "MANIFEST.sha256"
        if not man_path.is_file():
            print(
                json.dumps(
                    {
                        "status": "BLOCKED",
                        "reason": "missing MANIFEST.prefreeze.sha256 or MANIFEST.sha256 in --out-dir",
                    }
                ),
                file=sys.stderr,
            )
            return 2
    try:
        res = verify_root_artifact_manifest(
            man_path,
            out_dir,
            include_reports=True,
            mode=mode,
        )
        sealed_info: dict[str, Any] = (
            _read_sealed_test_count(Path(args.sealed_state))
            if args.sealed_state is not None
            else {"test_eval_count_checked": False, "test_eval_count": None}
        )
    except Exception as exc:
        print(
            json.dumps({"status": "BLOCKED", "reason": str(exc), "error_type": type(exc).__name__}),
            file=sys.stderr,
        )
        return 2
    print(
        json.dumps(
            {
                "status": "PREFREEZE_BUNDLE_VERIFIED",
                "activation": False,
                "freeze_tag_required": False,
                **sealed_info,
                **res,
            },
            indent=2,
        )
    )
    return 0


def _cmd_production(args: argparse.Namespace) -> int:
    def _block(reason: str, *, error_type: str = "BlockedError", **extra: Any) -> int:
        print(
            json.dumps(
                {"status": "BLOCKED", "reason": reason, "error_type": error_type, **extra}, indent=2
            ),
            file=sys.stderr,
        )
        return 2

    if args.adapter not in ALLOWED_PRODUCTION_ADAPTERS:
        return _block(
            f"Unsupported --adapter {args.adapter!r}; allowed: {sorted(ALLOWED_PRODUCTION_ADAPTERS)}."
        )
    if args.runtime_override is not None:
        if args.runtime_override not in ("onnx_fp32", "onnx_int8"):
            return _block(f"Unsupported --runtime-override: {args.runtime_override!r}.")
        if not str(args.runtime_override_reason or "").strip():
            return _block("--runtime-override requires a non-empty --runtime-override-reason.")
    elif args.runtime_override_reason is not None and not str(args.runtime_override_reason).strip():
        return _block("--runtime-override-reason must be non-empty when provided.")

    required_paths = (
        ("descriptor", "--descriptor"),
        ("approval_record", "--approval-record"),
        ("freeze_record", "--freeze-record"),
        ("policy_fp32", "--policy-fp32"),
        ("policy_fp32_runtime_record", "--policy-fp32-runtime-record"),
        ("val_replay_bundle", "--val-replay-bundle"),
    )
    missing = [
        flag
        for attr, flag in required_paths
        if getattr(args, attr, None) is None
        or not Path(getattr(args, attr)).is_file()
        or Path(getattr(args, attr)).is_symlink()
    ]
    for attr, flag in (
        ("out_dir", "--out-dir"),
        ("model_version", "--model-version"),
        ("config_sha256", "--config-sha256"),
        ("git_sha", "--git-sha"),
    ):
        val = getattr(args, attr, None)
        if val is None or (isinstance(val, str) and not val.strip()):
            missing.append(flag)
    if args.training_rung is None:
        missing.append("--training-rung")
    if missing:
        return _block("missing_or_invalid_production_evidence", missing=missing)

    int8_flags = (
        ("policy_int8", "--policy-int8"),
        ("policy_int8_runtime_record", "--policy-int8-runtime-record"),
        ("runtime_oof_provenance", "--runtime-oof-provenance"),
        ("supervised_labels_json", "--supervised-labels-json"),
    )
    present_int8 = [flag for attr, flag in int8_flags if getattr(args, attr, None) is not None]
    if 0 < len(present_int8) < len(int8_flags):
        return _block(
            "partial_int8_evidence_flags",
            present=present_int8,
            required=[flag for _, flag in int8_flags],
        )
    has_int8_bundle = len(present_int8) == len(int8_flags)

    out_dir = Path(args.out_dir)
    if out_dir.exists() or out_dir.is_symlink():
        return _block(f"Refusing to overwrite existing --out-dir: {out_dir}")

    try:
        model_version = str(args.model_version).strip()
        training_rung = require_strict_int(args.training_rung, "--training-rung", min_value=0)
        if training_rung > 5:
            raise ValueError(f"--training-rung must be 0..5, got {training_rung}.")
        config_sha256 = require_hex64(str(args.config_sha256).strip(), "--config-sha256")
        git_sha = str(args.git_sha).strip()
        if not _GIT_SHA_RE.match(git_sha):
            raise ValueError("--git-sha must be 7-40 lowercase hex characters.")

        contract_root = Path(args.contracts)
        lm = _load_json_dict(contract_root / "label_map.json", "contracts/label_map.json")
        splits = _load_json_dict(contract_root / "splits.json", "contracts/splits.json")
        lm_sha = sha256_file(contract_root / "label_map.json")
        split_sha = str(splits["split_manifest_sha256"])
        id2label = dict(lm["id2label"])

        desc = _load_json_dict(Path(args.descriptor), "--descriptor")
        approval = _load_json_dict(Path(args.approval_record), "--approval-record")
        freeze_doc = _load_json_dict(Path(args.freeze_record), "--freeze-record")
        pol_fp32_path = _require_regular_file(Path(args.policy_fp32), "--policy-fp32")
        pol_rt_fp32 = _load_json_dict(
            Path(args.policy_fp32_runtime_record), "--policy-fp32-runtime-record"
        )
        verified = validate_checkpoint_descriptor(desc, expected_id2label=id2label)
        validate_approved_run_record(
            approval,
            descriptor={**desc, **verified},
            expected_model_version=model_version,
            expected_training_rung=training_rung,
            expected_label_map_sha256=lm_sha,
            expected_split_manifest_sha256=split_sha,
            expected_config_sha256=config_sha256,
        )
        freeze_sha = _validate_freeze_record(
            freeze_doc,
            model_name=verified["model_name"],
            model_version=model_version,
            training_rung=training_rung,
            checkpoint_sha256=verified["checkpoint_sha256"],
            config_sha256=config_sha256,
            split_manifest_sha256=split_sha,
            label_map_sha256=lm_sha,
            git_sha=git_sha,
        )
        if pol_rt_fp32.get("policy_sha256") != sha256_file(pol_fp32_path):
            raise ValueError("policy_fp32_runtime_record policy_sha256 mismatch.")
        if pol_rt_fp32.get("runtime") != "onnx_fp32":
            raise ValueError("policy_fp32_runtime_record runtime must be 'onnx_fp32'.")
        if pol_rt_fp32.get("model_name") != verified["model_name"]:
            raise ValueError("policy_fp32_runtime_record model_name mismatch.")
        if pol_rt_fp32.get("model_version") != model_version:
            raise ValueError("policy_fp32_runtime_record model_version mismatch.")
        if pol_rt_fp32.get("model_sha256") != verified["checkpoint_sha256"]:
            raise ValueError("policy_fp32_runtime_record model_sha256 mismatch.")
        if pol_rt_fp32.get("split_manifest_sha256") != split_sha:
            raise ValueError("policy_fp32_runtime_record split_manifest_sha256 mismatch.")

        val_eval_inputs, val_replay_prov = _load_val_replay_bundle(Path(args.val_replay_bundle))

        pol_int8_path: Path | None = None
        pol_rt_int8: dict[str, Any] | None = None
        oof_prov: dict[str, Any] | None = None
        supervised_labels: dict[str, int] | None = None
        if has_int8_bundle:
            pol_int8_path = _require_regular_file(Path(args.policy_int8), "--policy-int8")
            pol_rt_int8 = _load_json_dict(
                Path(args.policy_int8_runtime_record), "--policy-int8-runtime-record"
            )
            oof_prov = _load_json_dict(
                Path(args.runtime_oof_provenance), "--runtime-oof-provenance"
            )
            supervised_labels = _load_supervised_labels_json(Path(args.supervised_labels_json))

        include_int8_adapter = has_int8_bundle or (val_eval_inputs.get("int8_logits") is not None)
        export_fn, quantize_fn = _build_production_adapters(
            adapter=str(args.adapter),
            descriptor={**desc, **verified},
            approval_record=approval,
            expected_id2label=id2label,
            expected_label_map_sha256=lm_sha,
            expected_split_manifest_sha256=split_sha,
            expected_config_sha256=config_sha256,
            expected_model_version=model_version,
            expected_training_rung=training_rung,
            config_json_path=Path(args.config_json) if args.config_json else None,
            include_int8=include_int8_adapter,
        )
        result = run_production_export(
            descriptor=desc,
            contract_root=contract_root,
            out_dir=out_dir,
            checkpoint_identity_confirmed=True,
            model_freeze_confirmed=True,
            policy_fp32_path=pol_fp32_path,
            policy_fp32_runtime_record=pol_rt_fp32,
            policy_int8_path=pol_int8_path,
            policy_int8_runtime_record=pol_rt_int8,
            val_eval_inputs=val_eval_inputs,
            val_replay_provenance=val_replay_prov,
            runtime_oof_provenance=oof_prov,
            approval_record=approval,
            supervised_labels_by_id=supervised_labels,
            git_sha=git_sha,
            config_sha256=config_sha256,
            model_version=model_version,
            training_rung=training_rung,
            export_fn=export_fn,
            quantize_fn=quantize_fn,
            require_measured_policy=True,
            runtime_override=args.runtime_override,
            runtime_override_reason=args.runtime_override_reason,
        )
    except Exception as exc:
        return _block(str(exc), error_type=type(exc).__name__)

    print(
        json.dumps(
            {
                "status": "PRODUCTION_EXPORT_COMPLETE",
                "freeze_sha256": freeze_sha,
                **result,
            },
            indent=2,
        )
    )
    return 0


def _cmd_illustrative_e2e(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir).resolve()
    if out_dir.exists():
        raise ValueError(f"Refusing to overwrite existing --out-dir: {out_dir}")
    if "artifacts" in out_dir.parts and "tmp" not in out_dir.parts:
        raise ValueError(
            "Refusing to write illustrative fixtures under a canonical artifacts/ directory."
        )
    if __package__ in (None, ""):
        from illustrative_e2e import run_illustrative_e2e_bundle
    else:
        from .illustrative_e2e import run_illustrative_e2e_bundle

    summary = run_illustrative_e2e_bundle(out_dir=out_dir, contract_root=Path(args.contracts))
    print(json.dumps(summary, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Issue #6 fail-closed ONNX export CLI.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true", help="Inspect deps and evidence status.")
    mode.add_argument(
        "--verify-candidate",
        action="store_true",
        help="Non-activating pre-freeze candidate verification (no freeze flag required).",
    )
    mode.add_argument(
        "--illustrative-e2e",
        action="store_true",
        help="Run isolated synthetic two-model illustrative bundle rehearsal.",
    )
    mode.add_argument(
        "--prefreeze-stage",
        action="store_true",
        help="Verify non-activating pre-freeze bundle manifest (no freeze tag required).",
    )
    mode.add_argument(
        "--production",
        action="store_true",
        help="Fail-closed production activation check (requires trusted freeze record).",
    )
    parser.add_argument("--require-full-reports", action="store_true", default=False)
    parser.add_argument(
        "--build-manifest",
        action="store_true",
        default=False,
        help="Generate MANIFEST.prefreeze.sha256 (or MANIFEST.sha256) before verifying in --prefreeze-stage.",
    )
    parser.add_argument("--models", type=str, default="baseline,tuned")
    parser.add_argument("--gate-split", type=str, default="val", choices=("val",))
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument(
        "--contracts", type=Path, default=Path(__file__).resolve().parents[2] / "contracts"
    )
    parser.add_argument("--plan", type=Path, default=None)
    parser.add_argument("--descriptor", type=Path, default=None)
    parser.add_argument("--approval-record", type=Path, default=None)
    parser.add_argument("--freeze-record", type=Path, default=None)
    parser.add_argument("--policy-fp32", type=Path, default=None)
    parser.add_argument("--policy-fp32-runtime-record", type=Path, default=None)
    parser.add_argument("--policy-int8", type=Path, default=None)
    parser.add_argument("--policy-int8-runtime-record", type=Path, default=None)
    parser.add_argument("--runtime-oof-provenance", type=Path, default=None)
    parser.add_argument("--supervised-labels-json", type=Path, default=None)
    parser.add_argument("--val-replay-bundle", type=Path, default=None)
    parser.add_argument("--model-version", type=str, default=None)
    parser.add_argument("--training-rung", type=int, default=None)
    parser.add_argument("--config-sha256", type=str, default=None)
    parser.add_argument("--git-sha", type=str, default=None)
    parser.add_argument("--runtime-override", type=str, default=None)
    parser.add_argument("--runtime-override-reason", type=str, default=None)
    parser.add_argument("--adapter", type=str, default="native")
    parser.add_argument("--sealed-state", type=Path, default=None)
    parser.add_argument("--smoke-texts-json", type=Path, default=None)
    parser.add_argument("--config-json", type=Path, default=None)
    parser.add_argument("--checkpoint-identity-confirmed", action="store_true", default=False)
    parser.add_argument("--model-freeze-confirmed", action="store_true", default=False)
    args = parser.parse_args(argv)

    if args.illustrative_e2e:
        if args.out_dir is None:
            parser.error("--illustrative-e2e requires --out-dir pointing to fresh temp storage.")
        if args.checkpoint_identity_confirmed or args.model_freeze_confirmed:
            parser.error("Conflicting flags: illustrative mode cannot accept production flags.")
        return _cmd_illustrative_e2e(args)
    if args.verify_candidate:
        return _cmd_verify_candidate(args)
    if args.prefreeze_stage:
        return _cmd_prefreeze_stage(args)
    if args.dry_run:
        return _cmd_dry_run(args)
    return _cmd_production(args)


if __name__ == "__main__":
    sys.exit(main())
