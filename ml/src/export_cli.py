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
import sys
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    from contracts_io import load_json
    from export_guards import validate_approved_run_record
else:
    from .contracts_io import load_json
    from .export_guards import validate_approved_run_record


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
    from .contracts_io import sha256_file
    from .export_orchestrator import run_fixture_export_for_tests, validate_checkpoint_descriptor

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


def _cmd_prefreeze_stage(args: argparse.Namespace) -> int:
    """Validate and stage pre-freeze manifest/inventory WITHOUT requiring a final freeze tag."""
    for attr, flag in (("out_dir", "--out-dir"),):
        if getattr(args, attr, None) is None:
            print(json.dumps({"status": "BLOCKED", "reason": f"missing {flag}"}), file=sys.stderr)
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
                "test_eval_count": 0,
                **res,
            },
            indent=2,
        )
    )
    return 0


def _cmd_production(args: argparse.Namespace) -> int:
    check = _inspect_evidence_files(args)
    missing = list(check["missing"])
    if not args.freeze_record or not Path(args.freeze_record).is_file():
        missing.append("--freeze-record")
    if missing or check["invalid"]:
        print(
            json.dumps(
                {
                    "status": "BLOCKED",
                    "reason": "missing_or_invalid_production_evidence",
                    "missing": missing,
                    "invalid": check["invalid"],
                },
                indent=2,
            ),
            file=sys.stderr,
        )
        return 2
    if args.out_dir is None:
        print(json.dumps({"status": "BLOCKED", "reason": "missing --out-dir"}), file=sys.stderr)
        return 2
    # Fail closed if no real freeze authorization service is confirmed.
    freeze_doc = load_json(Path(args.freeze_record))
    if (
        freeze_doc.get("status") != "frozen"
        or not str(freeze_doc.get("release_captain") or "").strip()
    ):
        print(
            json.dumps(
                {
                    "status": "BLOCKED",
                    "reason": "freeze_record_not_frozen",
                },
                indent=2,
            ),
            file=sys.stderr,
        )
        return 2
    print(
        json.dumps(
            {
                "status": "BLOCKED",
                "reason": "production_activation_requires_orchestrator_with_verified_runtime_adapters",
            },
            indent=2,
        ),
        file=sys.stderr,
    )
    return 2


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
    parser.add_argument("--val-replay-bundle", type=Path, default=None)
    parser.add_argument("--model-version", type=str, default=None)
    parser.add_argument("--training-rung", type=int, default=None)
    parser.add_argument("--config-sha256", type=str, default=None)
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
