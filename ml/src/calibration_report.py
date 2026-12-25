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

    # Optional extended quantitative sections (explicit verified inputs only).
    ext = bundle.get("extended") or {}
    if isinstance(ext, Mapping) and ext:
        lines += ["", "## Extended Quantitative Diagnostics"]
        tr = ext.get("true_high_transitions")
        if isinstance(tr, Mapping):
            new_w = tr.get("r3_only_new_wrong_auto", {})
            fix_w = tr.get("r0_only_fixed_by_r3", {})
            prior = new_w.get("by_r0_prior_action", {})
            after = fix_w.get("by_r3_action", {})
            lines += [
                "",
                f"- True-HIGH (`n={int(tr['true_high_n'])}`): R0 wrong=`{int(tr['r0_wrong_auto'])}`, "
                f"R3 wrong=`{int(tr['r3_wrong_auto'])}`, both=`{int(tr['both_wrong_auto'])}`, "
                f"R3-only new=`{int(new_w.get('total', 0))}` "
                f"(R0 prior: auto=`{int(prior.get('R0_correct_auto', 0))}`, "
                f"assist=`{int(prior.get('R0_agent_assist', 0))}`, "
                f"escalate=`{int(prior.get('R0_human_escalate', 0))}`), "
                f"R0-only fixed=`{int(fix_w.get('total', 0))}` "
                f"(R3 action: auto=`{int(after.get('R3_correct_auto', 0))}`, "
                f"assist=`{int(after.get('R3_agent_assist', 0))}`, "
                f"escalate=`{int(after.get('R3_human_escalate', 0))}`).",
            ]
        else:
            lines += ["", "- True-HIGH paired transition reconciliation: `unavailable`"]

        sens = ext.get("cost_sensitivity")
        if isinstance(sens, Mapping):
            lines += [
                "",
                "| Wrong-auto weight | R0 mean cost | R3 mean cost |",
                "|---|---:|---:|",
            ]
            for label_w in (
                "wrong_auto_x0.2",
                "wrong_auto_x0.5",
                "wrong_auto_x1",
                "wrong_auto_x2",
                "wrong_auto_x5",
            ):
                r0_v = sens.get("baseline", {}).get(label_w, {}).get("mean_cost_primary")
                r3_v = sens.get("tuned", {}).get(label_w, {}).get("mean_cost_primary")
                lines.append(f"| `{label_w}` | {_fmt(r0_v)} | {_fmt(r3_v)} |")
        else:
            lines += ["", "- Cost sensitivity sweep: `unavailable`"]

        es = ext.get("energy_sweep")
        if isinstance(es, Mapping) and es.get("baseline") and es.get("tuned"):
            lines += [
                "",
                "| Quantile | R0 threshold | R0 ID flag rate | R3 threshold | R3 ID flag rate |",
                "|---|---:|---:|---:|---:|",
            ]
            for r0_row, r3_row in zip(es["baseline"], es["tuned"], strict=True):
                lines.append(
                    f"| `{_fmt(r0_row['quantile'], 2)}` | {_fmt(r0_row['energy_threshold'])} | "
                    f"{_fmt(r0_row['id_flag_rate'])} | {_fmt(r3_row['energy_threshold'])} | "
                    f"{_fmt(r3_row['id_flag_rate'])} |"
                )
        else:
            lines += ["", "- Energy quantile sweep: `unavailable`"]

        gt = ext.get("greedy_trace_status")
        if isinstance(gt, Mapping):
            lines += [
                "",
                f"- Greedy soup member trace: R0 len=`{int(gt.get('r0_greedy_trace_len', 0))}`, "
                f"R3 len=`{int(gt.get('r3_greedy_trace_len', 0))}` "
                f"({gt.get('limitation', 'recorded')})",
            ]
        else:
            lines += ["", "- Greedy soup member trace: `unavailable`"]

        wq = ext.get("wrong_queue_autos")
        if isinstance(wq, Mapping):
            lines += [
                "",
                f"- Wrong-queue auto-routes (`train_fit` OOF, `n=9003`): "
                f"R0=`{int(wq['baseline'])}` (true-HIGH=`{int(base['wrong_auto_true_high'])}`), "
                f"R3=`{int(wq['tuned'])}` (true-HIGH=`{int(tuned['wrong_auto_true_high'])}`).",
            ]
            if isinstance(sens, Mapping):
                r0_x5 = sens.get("baseline", {}).get("wrong_auto_x5", {}).get("mean_cost_primary")
                r3_x5 = sens.get("tuned", {}).get("wrong_auto_x5", {}).get("mean_cost_primary")
                if r0_x5 is not None and r3_x5 is not None and float(r0_x5) < float(r3_x5):
                    lines.append(
                        f"- Cost sensitivity reversal: at `wrong_auto_x5`, R0 (`{_fmt(r0_x5)}`) "
                        f"outperforms R3 (`{_fmt(r3_x5)}`) because R3 emits more true-HIGH wrong "
                        f"auto-routes (`{int(tuned['wrong_auto_true_high'])}` vs "
                        f"`{int(base['wrong_auto_true_high'])}`)."
                    )

        cp = ext.get("checkpoint_provenance")
        if isinstance(cp, Mapping):
            lines += [
                "",
                "## Selected Checkpoint Provenance (Best-Single, D4/D20)",
                "",
                f"- Baseline (`R0`): fold `{int(cp['baseline_fold'])}`, "
                f"`val` raw acc `{_fmt(cp['baseline_val_acc'])}`, "
                f"SHA-256 `{cp['baseline_sha256']}`",
                f"- Tuned (`R3`, LS `0.05`): fold `{int(cp['tuned_fold'])}`, "
                f"`val` raw acc `{_fmt(cp['tuned_val_acc'])}`, "
                f"SHA-256 `{cp['tuned_sha256']}`",
                f"- Selection confirmation: {cp['confirmation_note']}",
            ]

        bd = ext.get("bayes_diagnostic")
        if isinstance(bd, Mapping):
            lines += [
                "",
                "## Bayes Expected-Cost Diagnostic (`diagnostic_only=true`)",
                "",
                "| Model | Agreement vs Bayes | Bayes AUTO / ASSIST / ESC | Operational AUTO / ASSIST / ESC |",
                "|---|---:|---|---|",
            ]
            for label, key in (("Baseline (R0)", "baseline"), ("Tuned (R3)", "tuned")):
                b = bd[key]
                bc = b["bayes_action_counts"]
                oc = b["operational_action_counts"]
                lines.append(
                    f"| {label} | {_fmt(b['agreement_rate'])} ({int(b['agreement_count'])}/{int(b['n_compared'])}) | "
                    f"`{int(bc['AUTO_ROUTE'])}` / `{int(bc['AGENT_ASSIST'])}` / `{int(bc['HUMAN_ESCALATE'])}` | "
                    f"`{int(oc['AUTO_ROUTE'])}` / `{int(oc['AGENT_ASSIST'])}` / `{int(oc['HUMAN_ESCALATE'])}` |"
                )
            lines += [
                "",
                "- With default zero-cost optional cells, Bayes never selects `HUMAN_ESCALATE`; "
                "escalations in the operating 3-gate policy come from explicit safety gates.",
            ]

        hr = ext.get("high_risk_policy_cv_diagnostic")
        if isinstance(hr, Mapping):
            lines += [
                "",
                "## HIGH-Risk Target Status & Corrected Nested Policy-CV Diagnostic",
                "",
                f"- **Frozen operating policy (`R3`):** predicted-HIGH auto precision is "
                f"`{int(hr['op_correct'])}/{int(hr['op_auto'])}` (**{_fmt(hr['op_precision'] * 100, 2)}%**) "
                f"at {_fmt(hr['op_coverage'] * 100, 2)}% pred-HIGH coverage — **below the 99% target** "
                "(target not waived; operating policy unchanged).",
                f"- **Diagnostic only (corrected nested 5x4 policy-CV, `R3` FP32 `wilson_lb_99`):** "
                f"`{int(hr['diag_correct'])}/{int(hr['diag_auto'])}` "
                f"(**{_fmt(hr['diag_precision'] * 100, 2)}%** observed precision, "
                f"{_fmt(hr['diag_pred_high_coverage'] * 100, 2)}% pred-HIGH coverage, "
                f"Wilson 95% LB `{_fmt(hr['diag_wilson_lower'])}` — **remains below 99%**; "
                f"mean cost `{_fmt(hr['diag_mean_cost'])}`). "
                "Historical Phase 6C leakage-affected diagnostics are excluded; "
                "alternative thresholds were **not** adopted.",
            ]

    lines += [
        "",
        "## NL-DW Human Audit (`noisy_train_audit.json`)",
        "",
        f"- Status: `{audit['status']}`",
        f"- Inspected / suspected / downweighted: "
        f"`{int(audit['n_inspected'])}` / `{int(audit['n_suspected'])}` / `{int(audit['n_downweighted'])}`",
        f"- Audit report SHA-256: `{audit['report_sha256']}`",
    ]
    if isinstance(ext, Mapping) and isinstance(ext.get("nl_dw_provenance"), Mapping):
        npv = ext["nl_dw_provenance"]
        n_ins = int(audit["n_inspected"])
        n_sus = int(npv["suspect_mislabel"])
        pct_rev = (100.0 * n_sus / n_ins) if n_ins > 0 else 0.0
        pct_fit = 100.0 * n_sus / 9003.0
        lines += [
            f"- Aggregate decisions: `KEEP_HARD={int(npv['keep_hard'])}`, "
            f"`AMBIGUOUS={int(npv['ambiguous'])}`, "
            f"`SUSPECT_MISLABEL={n_sus}` "
            f"(targeted top-1% audit: `{n_sus}/{n_ins}` = `{pct_rev:.2f}%` reviewed; "
            f"`{n_sus}/9003` = `{pct_fit:.2f}%` of `train_fit`; "
            "not a dataset-wide error rate and not confirmed errors).",
            f"- Suspect profile: `{int(npv['distinct_true_intents'])}` distinct true intents, "
            f"`{int(npv['distinct_pairs'])}` unique true-to-predicted pairs (no repeated pair cluster), "
            f"risk tiers `HIGH={int(npv['high'])}`, `MEDIUM={int(npv['medium'])}`, `LOW={int(npv['low'])}`.",
            f"- Decision rationale: {npv['rationale']}",
            f"- Provenance: {npv['provenance_note']}",
            "- Treatment experiment: `not_run` (no weights applied; no treatment benefit or degradation claimed).",
            "- Privacy note: `noisy_train_audit.json` remains local/gitignored and is not published as a Release asset without separate privacy review.",
        ]

    if isinstance(ext, Mapping) and isinstance(ext.get("limitations"), list) and ext["limitations"]:
        lines += ["", "## Known Limitations & Unresolved Release Decisions", ""]
        for item in ext["limitations"]:
            lines.append(f"- {item}")

    lines += [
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
