#!/usr/bin/env python3
"""Frozen v1.2.0 contract checks for intent4shell.

Stdlib only. Run from the repo root or any cwd:
    python scripts/check_contracts.py
"""
from __future__ import annotations

import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from contracts_checks.data_groups import (  # noqa: E402
    group_json_files_schemas,
    group_label_map,
    group_queue_map,
)
from contracts_checks.naming_group import group_naming  # noqa: E402
from contracts_checks.openapi_group import group_openapi  # noqa: E402
from contracts_checks.policy_groups import group_routing_policy, group_splits  # noqa: E402
from contracts_checks.precedence_group import group_precedence  # noqa: E402


def main() -> int:
    ctx: dict = {}
    groups = [
        ("json files & schemas", group_json_files_schemas),
        ("label map", group_label_map),
        ("queue map", group_queue_map),
        ("splits", group_splits),
        ("routing policy", group_routing_policy),
        ("openapi", group_openapi),
        ("precedence cases", group_precedence),
        ("naming & canonical strings", group_naming),
    ]
    failed: list[tuple[str, list[str]]] = []
    passed = 0
    for name, fn in groups:
        try:
            errs, detail = fn(ctx)
        except Exception as exc:  # keep CI output readable on unexpected bugs
            errs, detail = [f"unexpected error: {type(exc).__name__}: {exc}"], ""
        if errs:
            failed.append((name, errs))
        else:
            passed += 1
            suffix = f" - {detail}" if detail else ""
            print(f"[ok] {name}{suffix}")
    if failed:
        print()
        for name, errs in failed:
            print(f"[FAIL] {name} ({len(errs)} error{'s' if len(errs) != 1 else ''})")
            for err in errs:
                for line in str(err).splitlines():
                    print(f"  - {line}")
        total_errors = sum(len(errs) for _, errs in failed)
        print(
            f"contracts-check: FAILED ({total_errors} error"
            f"{'s' if total_errors != 1 else ''} in {len(failed)} group"
            f"{'s' if len(failed) != 1 else ''})"
        )
        return 1
    print(f"contracts-check: OK ({len(groups)} checks)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
