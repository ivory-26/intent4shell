"""Isolated CLI for Issue #6 export dry-run, illustrative end-to-end demo, and fail-closed production.

Strict safety boundaries:
- A CLI boolean flag alone NEVER authorizes a production run.
- `--illustrative-e2e` always emits `provenance="illustrative"` in a fresh temp directory.
- `--production` fails closed before reading weights unless all trusted records are supplied.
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
else:
    from .contracts_io import load_json


def _missing_production_evidence(args: argparse.Namespace) -> list[str]:
    missing: list[str] = []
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
    if args.checkpoint_identity_confirmed is not True:
        missing.append("trusted checkpoint identity approval (CLI flag alone is insufficient)")
    if args.model_freeze_confirmed is not True:
        missing.append("trusted model freeze authorization (CLI flag alone is insufficient)")
    return missing


def _cmd_dry_run(args: argparse.Namespace) -> int:
    deps = {
        pkg: bool(importlib.util.find_spec(pkg))
        for pkg in ("torch", "transformers", "onnx", "onnxruntime")
    }
    missing = _missing_production_evidence(args)
    report: dict[str, Any] = {
        "mode": "dry_run",
        "models": args.models,
        "gate_split": args.gate_split,
        "deps": deps,
        "missing_production_evidence": missing,
        "ready_for_production_export": (len(missing) == 0 and all(deps.values())),
        "note": "Dry-run loads zero checkpoints and writes zero artifacts.",
    }
    print(json.dumps(report, indent=2))
    return 0


def _cmd_production(args: argparse.Namespace) -> int:
    missing = _missing_production_evidence(args)
    if missing:
        print(
            json.dumps(
                {
                    "status": "BLOCKED",
                    "reason": "missing_trusted_production_evidence",
                    "missing": missing,
                },
                indent=2,
            ),
            file=sys.stderr,
        )
        return 2
    # Production invocation must still pass through trusted approval record validation
    # and never authorize itself from a CLI boolean alone.
    approval = load_json(Path(args.approval_record))
    if approval.get("status") != "approved" or not str(approval.get("approved_by") or "").strip():
        print(
            json.dumps(
                {
                    "status": "BLOCKED",
                    "reason": "approval_record_not_approved",
                },
                indent=2,
            ),
            file=sys.stderr,
        )
        return 2
    raise RuntimeError(
        "Direct CLI production export requires executing the approved orchestrator script "
        "with live staged-graph replay verification."
    )


def _cmd_illustrative_e2e(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir).resolve()
    if out_dir.exists():
        raise ValueError(f"Refusing to overwrite existing --out-dir: {out_dir}")
    if "artifacts" in out_dir.parts and "tmp" not in out_dir.parts:
        raise ValueError(
            "Refusing to write illustrative fixtures under a canonical artifacts/ directory."
        )
    if __package__ in (None, ""):
        from report_eval_summary import run_illustrative_e2e_bundle
    else:
        from .report_eval_summary import run_illustrative_e2e_bundle

    summary = run_illustrative_e2e_bundle(out_dir=out_dir, contract_root=Path(args.contracts))
    print(json.dumps(summary, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Issue #6 fail-closed ONNX export CLI.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true", help="Inspect deps and missing evidence.")
    mode.add_argument(
        "--illustrative-e2e",
        action="store_true",
        help="Run isolated synthetic two-model illustrative bundle rehearsal.",
    )
    mode.add_argument(
        "--production",
        action="store_true",
        help="Fail-closed production check (never authorizes from CLI booleans alone).",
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
    parser.add_argument("--policy-fp32", type=Path, default=None)
    parser.add_argument("--policy-fp32-runtime-record", type=Path, default=None)
    parser.add_argument("--val-replay-bundle", type=Path, default=None)
    parser.add_argument("--checkpoint-identity-confirmed", action="store_true", default=False)
    parser.add_argument("--model-freeze-confirmed", action="store_true", default=False)
    args = parser.parse_args(argv)

    if args.illustrative_e2e:
        if args.out_dir is None:
            parser.error("--illustrative-e2e requires --out-dir pointing to fresh temp storage.")
        if args.checkpoint_identity_confirmed or args.model_freeze_confirmed:
            parser.error("Conflicting flags: illustrative mode cannot accept production flags.")
        return _cmd_illustrative_e2e(args)
    if args.dry_run:
        return _cmd_dry_run(args)
    return _cmd_production(args)


if __name__ == "__main__":
    sys.exit(main())

