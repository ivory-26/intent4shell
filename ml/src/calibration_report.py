"""Deterministic compact markdown summary builder for Issue #4 (ml/CALIBRATION.md).

Emits aggregate tables and SHA-256 digests only. Never embeds raw customer text,
row IDs joined to text, or per-row logit arrays.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    from contracts_io import atomic_write_text, load_json
else:
    from .contracts_io import atomic_write_text, load_json

FORBIDDEN_KEYS = frozenset({"text", "raw_text", "message", "logits", "oof_logits", "val_logits"})


def _reject_forbidden_payload(obj: Any, path: str = "$") -> None:
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            if str(k).lower() in FORBIDDEN_KEYS:
                raise ValueError(f"Forbidden raw field {k!r} found at {path}.{k}.")
            _reject_forbidden_payload(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, item in enumerate(obj):
            _reject_forbidden_payload(item, f"{path}[{i}]")


def _fmt(val: Any, digits: int = 4) -> str:
    if val is None:
        return "null"
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, (int, float)):
        return f"{float(val):.{digits}f}"
    return str(val)


def render_calibration_markdown(bundle: Mapping[str, Any]) -> str:
    """Render deterministic LF-normalized markdown summarizing Issue #4 aggregate evidence."""
    _reject_forbidden_payload(bundle)
    meta = bundle["meta"]
    soup = bundle["soup"]
    base = bundle["baseline"]
    tuned = bundle["tuned"]
    audit = bundle["nl_dw_audit"]
    delta = bundle["paired_policy_delta"]

    lines: list[str] = [
        "# Issue #4 Calibration, Policy & Audit Summary",
        "",
        "Aggregate metrics and SHA-256 digests only (no raw text, row IDs, or logits).",
        "",
        "## Provenance",
        "",
        f"- Contract version: `{meta['contract_version']}`",
        f"- Source SHA: `{meta['source_git_sha']}`",
        f"- Plan SHA-256: `{meta['plan_sha256']}`",
        f"- Split manifest SHA-256: `{meta['split_manifest_sha256']}`",
        f"- Official `test` evaluations: `{int(meta['test_eval_count'])}` (sealed)",
        "- Calibration / threshold fit split: `train_fit` (9,003 rows, 5-fold OOF)",
        "- Soup / fold selection split: `val` (1,000 rows, selection-only)",
        "",
        "## Model & Soup Selection (`val`, raw T=1)",
        "",
        "| Recipe | Best single acc | Uniform acc | Greedy acc | Statistical winner | Selected (D4/D20) | Reason |",
        "|---|---:|---:|---:|---|---|---|",
    ]
    for label, row in (("baseline (R0)", soup["baseline"]), ("tuned (R3)", soup["tuned"])):
        lines.append(
            f"| {label} | {_fmt(row['best_single_acc'])} | {_fmt(row['uniform_acc'])} | "
            f"{_fmt(row['greedy_acc'])} | `{row['statistical_winner']}` | "
            f"`{row['selected_candidate']}` | `{row['selection_reason']}` |"
        )

    lines += [
        "",
        "## Calibration & Outer-CV Policy Summary (`train_fit` OOF)",
        "",
        "| Model | Version | T_oof | Raw NLL | Scaled NLL | Raw ECE-15 | Scaled ECE-15 | Raw q95 energy | Auto cov | Mean cost (primary) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, m in (("Baseline (R0)", base), ("Tuned (R3)", tuned)):
        lines.append(
            f"| {label} | `{m['model_version']}` | {_fmt(m['temperature'])} | "
            f"{_fmt(m['raw_nll'])} | {_fmt(m['scaled_nll'])} | {_fmt(m['raw_ece_15'])} | "
            f"{_fmt(m['scaled_ece_15'])} | {_fmt(m['energy_threshold_q95'])} | "
            f"{_fmt(m['auto_coverage'])} | {_fmt(m['mean_cost_primary'])} |"
        )

    lines += [
        "",
        "## Cost Accounting & Paired Policy Delta",
        "",
        f"- Cost reduction (baseline - tuned): `{_fmt(delta['delta'])}` "
        f"[95% CI: `{_fmt(delta['ci_95_low'])}`, `{_fmt(delta['ci_95_high'])}`] "
        f"({int(delta['n_resamples'])} paired resamples, seed {int(delta['seed'])})",
        "",
        "| Model | Primary total (all reviews) | Counterfactual correct-only total | Diff | True-HIGH wrong autos |",
        "|---|---:|---:|---:|---:|",
    ]
    for label, m in (("Baseline (R0)", base), ("Tuned (R3)", tuned)):
        lines.append(
            f"| {label} | {_fmt(m['total_cost_primary'], 2)} | "
            f"{_fmt(m['counterfactual_correct_only_cost_total'], 2)} | "
            f"{_fmt(m['all_reviews_minus_correct_only_total'], 2)} | "
            f"{int(m['wrong_auto_true_high'])} |"
        )

    lines += [
        "",
        "## Per-Tier Outer-CV Metrics (Predicted Tier Lookup, True-Tier Harm)",
        "",
        "| Model | Tier | Support | Autos | Queue precision | Coverage | Mean cost |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for label, m in (("Baseline (R0)", base), ("Tuned (R3)", tuned)):
        for tier in ("HIGH", "MEDIUM", "LOW"):
            trow = m["by_predicted_tier"][tier]
            lines.append(
                f"| {label} | {tier} | {int(trow['n'])} | {int(trow['n_auto'])} | "
                f"{_fmt(trow['precision'])} | {_fmt(trow['coverage'])} | "
                f"{_fmt(trow['expected_cost'])} |"
            )

    lines += [
        "",
        "## NL-DW Human Audit (`noisy_train_audit.json`)",
        "",
        f"- Status: `{audit['status']}`",
        f"- Inspected / suspected / downweighted: "
        f"`{int(audit['n_inspected'])}` / `{int(audit['n_suspected'])}` / `{int(audit['n_downweighted'])}`",
        f"- Audit report SHA-256: `{audit['report_sha256']}`",
        "",
        "## Artifact Digests",
        "",
        f"- `routing_policy.baseline.json`: `{base['policy_sha256']}`",
        f"- `routing_policy.tuned.json`: `{tuned['policy_sha256']}`",
        f"- `noisy_train_audit.json`: `{audit['report_sha256']}`",
    ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Render deterministic ml/CALIBRATION.md summary.")
    parser.add_argument("--bundle-json", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    text = render_calibration_markdown(load_json(args.bundle_json))
    atomic_write_text(args.out, text)
    print(f"CALIBRATION_MD OK | out={args.out} | bytes={len(text.encode('utf-8'))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
