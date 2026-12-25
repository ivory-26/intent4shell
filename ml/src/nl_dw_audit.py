"""NL-DW clean OOF loss ranking, offline human review tooling, and schema-valid audit report (Issue #4).

No raw customer messages are ever emitted into JSON reports, Git, or stdout logs.
Human decisions are strictly validated by hash binding; an LLM inspection never satisfies ADR-0007.
"""

from __future__ import annotations

import argparse
import html
import json
import math
import re
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from jsonschema import Draft202012Validator
from scipy.special import logsumexp

if __package__ in (None, ""):
    from contracts_io import (
        CONTRACT_VERSION,
        atomic_write_json,
        atomic_write_text,
        load_json,
        sha256_bytes,
        sha256_file,
        sha256_json,
    )
    from split_guard import GuardedSplitLoader
else:
    from .contracts_io import (
        CONTRACT_VERSION,
        atomic_write_json,
        atomic_write_text,
        load_json,
        sha256_bytes,
        sha256_file,
        sha256_json,
    )
    from .split_guard import GuardedSplitLoader

ALLOWED_HUMAN_DECISIONS = frozenset({"KEEP_HARD", "AMBIGUOUS", "SUSPECT_MISLABEL"})
DEFAULT_DOWNWEIGHT = 0.4
_HEX64_RE = re.compile(r"^[0-9a-fA-F]{64}$")


class NLDWAuditError(ValueError):
    """Raised on invalid review responses, missing coverage, hash mismatch, or bad factors."""


def rank_oof_loss_candidates(
    raw_logits: np.ndarray,
    labels: np.ndarray,
    ids: Sequence[str],
    folds: np.ndarray,
    *,
    id2label: Mapping[str, str],
    intent_to_queue: Mapping[str, str],
    queue_to_tier: Mapping[str, str],
    top_fraction: float = 0.01,
) -> dict[str, Any]:
    """Rank clean raw T=1 unweighted unsmoothed OOF loss via per-class population-SD z-score."""
    z = np.asarray(raw_logits, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    f = np.asarray(folds, dtype=np.int64)
    n = len(ids)
    if z.ndim != 2 or z.shape[0] != n or y.shape != (n,) or f.shape != (n,):
        raise NLDWAuditError("Shape mismatch in OOF loss ranking inputs.")
    if not np.all(np.isfinite(z)):
        raise NLDWAuditError("Non-finite logits in OOF loss ranking.")
    if not (0.0 < top_fraction <= 0.03):
        raise NLDWAuditError("top_fraction must be in (0, 0.03] per ADR-0007.")

    raw_loss = logsumexp(z, axis=1) - z[np.arange(n), y]
    preds = np.argmax(z, axis=1)
    z_score = np.zeros(n, dtype=np.float64)
    for cls in sorted(set(y.tolist())):
        mask = y == cls
        vals = raw_loss[mask]
        mu = float(np.mean(vals))
        sd = float(np.std(vals, ddof=0))
        z_score[mask] = 0.0 if (sd <= 1e-12 or np.all(vals == vals[0])) else (vals - mu) / sd

    order = sorted(
        range(n),
        key=lambda i: (-float(z_score[i]), -float(raw_loss[i]), str(ids[i])),
    )
    k = math.ceil(top_fraction * n)
    chosen = order[:k]

    candidates: list[dict[str, Any]] = []
    tier_mix: Counter[str] = Counter()
    fold_mix: Counter[int] = Counter()
    class_mix: Counter[str] = Counter()
    for rank, i in enumerate(chosen, start=1):
        t_name = str(id2label[str(int(y[i]))])
        p_name = str(id2label[str(int(preds[i]))])
        t_tier = str(queue_to_tier[intent_to_queue[t_name]])
        tier_mix[t_tier] += 1
        fold_mix[int(f[i])] += 1
        class_mix[t_name] += 1
        candidates.append(
            {
                "rank": rank,
                "sample_id": str(ids[i]),
                "fold": int(f[i]),
                "true_intent": t_name,
                "predicted_intent": p_name,
                "risk_tier": t_tier,
                "oof_loss": float(raw_loss[i]),
                "class_z_score": float(z_score[i]),
            }
        )

    return {
        "n_total": n,
        "n_selected": k,
        "actual_fraction": float(k / n),
        "candidates": candidates,
        "candidate_ids_sha256": sha256_json([c["sample_id"] for c in candidates]),
        "mix": {
            "by_risk_tier": dict(sorted(tier_mix.items())),
            "by_fold": {str(kf): vf for kf, vf in sorted(fold_mix.items())},
            "unique_classes": len(class_mix),
        },
    }


def generate_offline_review_html(
    candidates: Sequence[Mapping[str, Any]],
    texts_by_id: Mapping[str, str],
    *,
    out_path: Path | str,
    input_digest: str,
) -> Path:
    """Write a self-contained escaped offline HTML review sheet (zero remote resources)."""
    if not isinstance(input_digest, str) or not _HEX64_RE.fullmatch(input_digest):
        raise NLDWAuditError("input_digest must be a 64-character hexadecimal SHA-256 string.")
    digest_js = json.dumps(input_digest)
    rows_html: list[str] = []
    for c in candidates:
        sid = str(c["sample_id"])
        text = str(texts_by_id[sid])
        t_sha = sha256_bytes(text.encode("utf-8"))
        # Show message + given label FIRST, predicted alternative hidden in <details> to cut anchoring.
        rows_html.append(
            f'<section class="card" data-id="{html.escape(sid)}" data-sha="{t_sha}">'
            f"<h3>#{int(c['rank'])} · {html.escape(sid)} · fold {int(c['fold'])} · {html.escape(str(c['risk_tier']))}</h3>"
            f'<p class="msg">{html.escape(text)}</p>'
            f"<p><strong>Given label:</strong> <code>{html.escape(str(c['true_intent']))}</code> "
            f"(loss={float(c['oof_loss']):.4f}, z={float(c['class_z_score']):.2f})</p>"
            f"<details><summary>Show model alternative (view after reading message)</summary>"
            f"<p>Predicted: <code>{html.escape(str(c['predicted_intent']))}</code></p></details>"
            f'<div class="controls">'
            f'<label><input type="radio" name="dec_{html.escape(sid)}" value="KEEP_HARD"> KEEP_HARD</label> '
            f'<label><input type="radio" name="dec_{html.escape(sid)}" value="AMBIGUOUS"> AMBIGUOUS</label> '
            f'<label><input type="radio" name="dec_{html.escape(sid)}" value="SUSPECT_MISLABEL"> SUSPECT_MISLABEL</label>'
            f'<br><input type="text" class="note" placeholder="Short safe rationale (no customer PII)">'
            f"</div></section>"
        )

    doc = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>IntentFit Private NL-DW Audit</title>
<style>
body{{font-family:system-ui,sans-serif;max-width:860px;margin:2rem auto;padding:0 1rem;background:#f7f8fa;color:#111}}
.card{{background:#fff;border:1px solid #d0d7de;border-radius:8px;padding:1rem;margin:1rem 0}}
.msg{{background:#f1f5f9;padding:.75rem;border-radius:6px;white-space:pre-wrap}}
.note{{width:95%;margin-top:.5rem;padding:.4rem}}
button{{padding:.6rem 1rem;font-size:1rem;cursor:pointer}}
</style></head><body>
<h1>Private NL-DW Training Audit ({len(candidates)} rows)</h1>
<p>Input digest: <code>{html.escape(input_digest)}</code></p>
<p>Offline only. Do not share this file or raw messages externally. High loss alone is not proof of a mislabel.</p>
<label>Reviewer name: <input id="reviewer" type="text"></label>
<label>Review date (YYYY-MM-DD): <input id="rdate" type="text"></label>
{"".join(rows_html)}
<p><button onclick="exportAnswers()">Export answers JSON</button></p>
<script>
function exportAnswers(){{
  const reviewer=document.getElementById('reviewer').value.trim();
  const date=document.getElementById('rdate').value.trim();
  const out=[];
  for(const card of document.querySelectorAll('.card')){{
    const sid=card.dataset.id, sha=card.dataset.sha;
    const sel=card.querySelector('input[type=radio]:checked');
    const note=card.querySelector('.note').value.trim();
    out.push({{sample_id:sid,text_sha256:sha,decision:sel?sel.value:'',note:note}});
  }}
  const blob=new Blob([JSON.stringify({{input_digest:{digest_js},reviewer,date,answers:out}},null,2)],{{type:'application/json'}});
  const a=document.createElement('a'); a.href=URL.createObjectURL(blob); a.download='nl_dw_answers.json'; a.click();
}}
</script></body></html>
"""
    target = Path(out_path)
    atomic_write_text(target, doc)
    return target


def validate_human_answers(
    answers_doc: Mapping[str, Any],
    candidates: Sequence[Mapping[str, Any]],
    texts_by_id: Mapping[str, str],
    *,
    expected_input_digest: str,
) -> list[dict[str, Any]]:
    """Strictly validate human review response file against frozen candidate list and text hashes."""
    if answers_doc.get("input_digest") != expected_input_digest:
        raise NLDWAuditError("Human answers input_digest does not match frozen candidate list.")
    reviewer = str(answers_doc.get("reviewer") or "").strip()
    date_str = str(answers_doc.get("date") or "").strip()
    if not reviewer or not date_str:
        raise NLDWAuditError("Human answers must include non-empty reviewer and date.")
    raw_answers = answers_doc.get("answers")
    if not isinstance(raw_answers, list):
        raise NLDWAuditError("answers must be a list.")

    exp_ids = [str(c["sample_id"]) for c in candidates]
    seen: set[str] = set()
    validated: list[dict[str, Any]] = []
    for row in raw_answers:
        if not isinstance(row, dict):
            raise NLDWAuditError("Each answer row must be an object.")
        sid = str(row.get("sample_id") or "")
        if sid in seen:
            raise NLDWAuditError(f"Duplicate answer for {sid!r}.")
        if sid not in texts_by_id:
            raise NLDWAuditError(f"Unexpected/substituted sample_id {sid!r}.")
        expected_sha = sha256_bytes(str(texts_by_id[sid]).encode("utf-8"))
        if row.get("text_sha256") != expected_sha:
            raise NLDWAuditError(f"text_sha256 mismatch for {sid!r}.")
        dec = str(row.get("decision") or "")
        if dec not in ALLOWED_HUMAN_DECISIONS:
            raise NLDWAuditError(f"Invalid or blank decision {dec!r} for {sid!r}.")
        if not isinstance(row.get("note"), str):
            raise NLDWAuditError("An answer rationale must be text.")
        note = row["note"].strip()
        if not note:
            raise NLDWAuditError(f"Blank rationale note for {sid!r}.")
        seen.add(sid)
        validated.append(
            {"sample_id": sid, "text_sha256": expected_sha, "decision": dec, "note": note}
        )

    if seen != set(exp_ids):
        missing = sorted(set(exp_ids) - seen)[:5]
        raise NLDWAuditError(f"Incomplete human review coverage; missing {missing}.")
    return validated


def _audit_answer_index(
    candidates: Sequence[Mapping[str, Any]],
    answers: Sequence[Mapping[str, Any]] | None,
    status: str | None,
    notes: str,
) -> dict[str, Mapping[str, Any]]:
    """Recheck coverage at the report boundary after validate_human_answers."""
    if answers is None:
        if status not in (None, "not_run"):
            raise NLDWAuditError("A completed audit requires validated answers.")
        return {}
    if status == "not_run" or not candidates or len(answers) != len(candidates):
        raise NLDWAuditError("A measured audit requires complete answer coverage.")
    expected: dict[str, str] = {}
    for c in candidates:
        sid = c.get("sample_id")
        digest = c.get("text_sha256")
        if not isinstance(sid, str) or not sid.strip() or sid in expected:
            raise NLDWAuditError("Invalid or duplicate frozen candidate ID.")
        if (
            not isinstance(digest, str)
            or len(digest) != 64
            or any(ch not in "0123456789abcdef" for ch in digest)
        ):
            raise NLDWAuditError("Attach a verified text digest to every frozen candidate.")
        expected[sid] = digest
    indexed: dict[str, Mapping[str, Any]] = {}
    for row in answers:
        if not isinstance(row, Mapping):
            raise NLDWAuditError("Invalid validated answer.")
        sid = row.get("sample_id")
        if not isinstance(sid, str) or sid in indexed or sid not in expected:
            raise NLDWAuditError("Duplicate or substituted answer ID.")
        if row.get("text_sha256") != expected[sid]:
            raise NLDWAuditError("Candidate and answer text digests disagree.")
        note = row.get("note")
        decision = row.get("decision")
        if not isinstance(note, str) or not note.strip():
            raise NLDWAuditError("Missing answer rationale.")
        if not isinstance(decision, str) or decision not in ALLOWED_HUMAN_DECISIONS:
            raise NLDWAuditError("Invalid answer decision.")
        indexed[sid] = row
    if set(indexed) != set(expected):
        raise NLDWAuditError("Incomplete validated answer coverage.")
    if any(a["decision"] == "SUSPECT_MISLABEL" for a in indexed.values()) and (
        status is None or (status == "audited_no_downweighting" and not notes.strip())
    ):
        raise NLDWAuditError("Suspects require an explicit documented treatment decision.")
    return indexed


def enrich_candidates_with_text_hashes(
    candidates: Sequence[Mapping[str, Any]],
    texts_by_id: Mapping[str, str],
) -> list[dict[str, Any]]:
    """Return an in-memory copy of candidates enriched with verified text_sha256 values.

    Never mutates the frozen input list. Computes digests strictly from guarded training
    texts (never from untrusted answer files) and rejects missing IDs or digest mismatches.
    """
    enriched: list[dict[str, Any]] = []
    for c in candidates:
        row = dict(c)
        sid = str(row.get("sample_id") or "")
        if sid not in texts_by_id:
            raise NLDWAuditError(f"Missing guarded training text for candidate {sid!r}.")
        exp_sha = sha256_bytes(str(texts_by_id[sid]).encode("utf-8"))
        if (
            "text_sha256" in row
            and row["text_sha256"] is not None
            and row["text_sha256"] != exp_sha
        ):
            raise NLDWAuditError(f"Existing candidate text_sha256 mismatch for {sid!r}.")
        row["text_sha256"] = exp_sha
        enriched.append(row)
    return enriched


def _validated_import(
    answers_doc: Mapping[str, Any],
    candidates: Sequence[Mapping[str, Any]],
    texts_by_id: Mapping[str, str],
    *,
    expected_input_digest: str,
    inspected_top_fraction: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Verify the same evidence for preview counts and a real disposition."""
    if not isinstance(expected_input_digest, str) or not expected_input_digest.strip():
        raise NLDWAuditError("Missing trusted input digest.")
    # Never derive the expected size from the incoming sheet or the supplied rows.
    plan = load_json(Path(__file__).resolve().parents[1] / "configs/issue4_plan.json")
    expected = plan["nl_dw_audit"]["review_count"]
    if type(expected) is not int or expected <= 0 or len(candidates) != expected:
        raise NLDWAuditError("Frozen candidate count disagrees with the Issue 4 plan.")
    if not math.isclose(inspected_top_fraction, expected / 9003, rel_tol=0, abs_tol=1e-12):
        raise NLDWAuditError("Inspected fraction disagrees with the planned candidate count.")
    if not isinstance(answers_doc.get("reviewer"), str):
        raise NLDWAuditError("Reviewer must be a non-empty string.")
    date_raw = str(answers_doc.get("date") or "").strip()
    try:
        if datetime.strptime(date_raw, "%Y-%m-%d").date().isoformat() != date_raw:
            raise ValueError("Use zero-padded ISO date components.")
    except ValueError as exc:
        raise NLDWAuditError(f"Invalid review date {date_raw!r}; expected YYYY-MM-DD.") from exc
    enriched = enrich_candidates_with_text_hashes(candidates, texts_by_id)
    validated = validate_human_answers(
        answers_doc,
        enriched,
        texts_by_id,
        expected_input_digest=expected_input_digest,
    )
    return enriched, validated


def build_report_from_human_answers(
    answers_doc: Mapping[str, Any],
    candidates: Sequence[Mapping[str, Any]],
    texts_by_id: Mapping[str, str],
    *,
    expected_input_digest: str,
    git_sha: str,
    config_sha256: str,
    inspected_top_fraction: float,
    schema_path: Path | str,
    status: str | None = None,
    notes: str = "",
) -> dict[str, Any]:
    """Validate an exported human answer doc end-to-end and emit a schema-valid report."""
    enriched, validated = _validated_import(
        answers_doc,
        candidates,
        texts_by_id,
        expected_input_digest=expected_input_digest,
        inspected_top_fraction=inspected_top_fraction,
    )
    return build_noisy_train_audit_report(
        git_sha=git_sha,
        config_sha256=config_sha256,
        inspected_top_fraction=inspected_top_fraction,
        candidates=enriched,
        validated_answers=validated,
        schema_path=schema_path,
        status=status,
        notes=notes,
    )


def build_noisy_train_audit_report(
    *,
    git_sha: str,
    config_sha256: str,
    inspected_top_fraction: float,
    candidates: Sequence[Mapping[str, Any]],
    validated_answers: Sequence[Mapping[str, Any]] | None,
    schema_path: Path | str,
    status: str | None = None,
    seed: int = 42,
    n_train_fit: int = 9003,
    downweight_factor: float = DEFAULT_DOWNWEIGHT,
    treatment_delta: Mapping[str, Any] | None = None,
    guardrails: Mapping[str, Any] | None = None,
    notes: str = "",
) -> dict[str, Any]:
    """Build and schema-validate artifacts/reports/noisy_train_audit.json."""
    if not (0.0 < downweight_factor < 1.0):
        raise NLDWAuditError(f"downweight_factor must be in (0, 1), got {downweight_factor}.")
    ans_by_id = _audit_answer_index(candidates, validated_answers, status, notes)
    items: list[dict[str, Any]] = []
    n_suspected = 0
    n_downweighted = 0

    for c in candidates:
        sid = str(c["sample_id"])
        ans = ans_by_id.get(sid)
        suspected = bool(ans is not None and ans["decision"] == "SUSPECT_MISLABEL")
        if suspected:
            n_suspected += 1
        apply_w = bool(status == "downweighted" and suspected)
        dw_val: float | None = float(downweight_factor) if apply_w else None
        if apply_w:
            n_downweighted += 1
        items.append(
            {
                "sample_id": sid,
                "text_sha256": str(ans["text_sha256"] if ans else c["text_sha256"]),
                "true_intent": str(c["true_intent"]),
                "predicted_intent": str(c["predicted_intent"]),
                "oof_loss": float(c["oof_loss"]),
                "genuine_suspected_mislabel": suspected,
                "downweight": dw_val,
                "note": str(ans["note"] if ans else "Pending human inspection."),
            }
        )

    eff_status = status or ("not_run" if validated_answers is None else "audited_no_downweighting")
    if eff_status == "audited_no_downweighting" and n_downweighted != 0:
        raise NLDWAuditError("audited_no_downweighting cannot record non-zero downweighted count.")
    if eff_status == "downweighted" and n_downweighted == 0:
        raise NLDWAuditError("downweighted status requires at least one downweighted example.")

    if eff_status == "downweighted":
        if not 0.3 <= downweight_factor <= 0.5:
            raise NLDWAuditError("Treatment factor must be within [0.3, 0.5].")
        if treatment_delta is None or guardrails is None:
            raise NLDWAuditError("Measured treatment requires control and guardrail results.")
        for data, keys in (
            (treatment_delta, ("control_value", "treatment_value", "delta", "ci_low", "ci_high")),
            (guardrails, ("tail_class_recall_delta", "high_tier_recall_delta")),
        ):
            if any(data.get(k) is None or not math.isfinite(float(data[k])) for k in keys):
                raise NLDWAuditError("Treatment evidence is incomplete.")

    report = {
        "schema_version": CONTRACT_VERSION,
        "contract_version": CONTRACT_VERSION,
        "generated_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_sha": git_sha,
        "split": {
            "name": "train_fit",
            "role": "OOF audit (5-fold, seed 42)",
            "n": n_train_fit,
            "source": "PolyAI/banking77 train",
        },
        "config_sha256": config_sha256,
        "seed": seed,
        "provenance": "measured" if validated_answers is not None else "illustrative",
        "status": eff_status,
        "inspected_top_fraction": float(inspected_top_fraction),
        "downweight_factor_range": {"min": 0.3, "max": 0.5}
        if eff_status == "downweighted"
        else None,
        "candidates_inspected": items,
        "summary": {
            "n_inspected": len(ans_by_id),
            "n_suspected": n_suspected,
            "n_downweighted": n_downweighted,
        },
        "treatment_control_delta": dict(treatment_delta)
        if treatment_delta is not None
        else {
            "split": "val",
            "metric": "macro_f1",
            "control_value": None,
            "treatment_value": None,
            "delta": None,
            "ci_low": None,
            "ci_high": None,
            "conclusion": "not_run: awaiting human audit or authorized treatment run.",
        },
        "guardrails": dict(guardrails)
        if guardrails is not None
        else {"tail_class_recall_delta": None, "high_tier_recall_delta": None},
        "notes": notes,
    }
    schema = load_json(schema_path)
    errors = sorted(Draft202012Validator(schema).iter_errors(report), key=lambda e: list(e.path))
    if errors:
        raise NLDWAuditError(f"noisy_train_audit schema error: {errors[0].message}")
    return report


def apply_sample_downweights(
    per_example_losses: np.ndarray,
    sample_ids: Sequence[str],
    suspect_weights: Mapping[str, float],
    *,
    fit_ids: set[str] | frozenset[str] | None = None,
) -> np.ndarray:
    """Apply soft per-example loss multipliers (never deletes rows; rejects non-fit IDs)."""
    losses = np.asarray(per_example_losses, dtype=np.float64)
    if losses.ndim != 1 or len(losses) != len(sample_ids):
        raise NLDWAuditError("per_example_losses and sample_ids length mismatch.")
    if fit_ids is not None:
        leaked = set(suspect_weights.keys()) - set(fit_ids)
        if leaked:
            raise NLDWAuditError(
                f"suspect_weights contains IDs outside fold FIT set: {sorted(leaked)[:3]}"
            )
    weights = np.ones(len(sample_ids), dtype=np.float64)
    for i, sid in enumerate(sample_ids):
        if sid in suspect_weights:
            w = float(suspect_weights[sid])
            if not (0.0 < w <= 1.0):
                raise NLDWAuditError(f"Invalid downweight {w} for {sid!r}; expected (0, 1].")
            weights[i] = w
    return losses * weights


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="NL-DW audit ranker, HTML exporter, importer, and validator."
    )
    sub = parser.add_subparsers(dest="command", required=True)
    p_chk = sub.add_parser(
        "validate", help="Validate a noisy_train_audit.json file against schema."
    )
    p_chk.add_argument("--report", type=Path, required=True)
    p_chk.add_argument(
        "--schema",
        type=Path,
        default=Path(__file__).resolve().parents[2]
        / "contracts/schemas/noisy_train_audit.schema.json",
    )

    p_imp = sub.add_parser(
        "import",
        help="Validate human answers against frozen candidates & guarded train_fit texts.",
    )
    p_imp.add_argument("--answers", type=Path, required=True)
    p_imp.add_argument("--candidates", type=Path, required=True)
    p_imp.add_argument("--expected-candidates-sha256", type=str, required=True)
    p_imp.add_argument("--expected-input-digest", type=str, required=True)
    p_imp.add_argument("--splits", type=Path, required=True)
    p_imp.add_argument("--train-texts-json", type=Path, required=True)
    p_imp.add_argument("--git-sha", type=str, required=True)
    p_imp.add_argument("--config-sha256", type=str, required=True)
    dest = p_imp.add_mutually_exclusive_group(required=True)
    dest.add_argument("--out", type=Path)
    dest.add_argument(
        "--counts-only", action="store_true", help="Validate and count without writing."
    )
    p_imp.add_argument(
        "--status",
        type=str,
        choices=("audited_no_downweighting", "downweighted"),
        default=None,
    )
    p_imp.add_argument("--notes", type=str, default="")
    p_imp.add_argument(
        "--contract",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "contracts/splits.json",
    )
    p_imp.add_argument(
        "--splits-schema",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "contracts/splits.schema.json",
    )
    p_imp.add_argument(
        "--schema",
        type=Path,
        default=Path(__file__).resolve().parents[2]
        / "contracts/schemas/noisy_train_audit.schema.json",
    )

    args = parser.parse_args(argv)
    if args.command == "validate":
        doc = load_json(args.report)
        schema = load_json(args.schema)
        errors = sorted(Draft202012Validator(schema).iter_errors(doc), key=lambda e: list(e.path))
        if errors:
            print(f"AUDIT_INVALID | {errors[0].message}")
            return 1
        print(f"AUDIT_OK | status={doc['status']} | n_inspected={doc['summary']['n_inspected']}")
        return 0

    plan_path = Path(__file__).resolve().parents[1] / "configs/issue4_plan.json"
    if args.out is not None:
        protected = (
            args.answers,
            args.candidates,
            args.splits,
            args.train_texts_json,
            args.contract,
            args.splits_schema,
            args.schema,
            plan_path,
        )
        if args.out.resolve() in {path.resolve() for path in protected}:
            raise NLDWAuditError("Output path collides with a protected input.")
        if args.out.exists() or args.out.is_symlink():
            raise NLDWAuditError("Use a fresh report path to preserve prior audit evidence.")
    if args.counts_only and (args.status is not None or args.notes):
        raise NLDWAuditError("Counts-only mode does not accept a disposition.")
    if args.config_sha256 != sha256_json(load_json(plan_path)):
        raise NLDWAuditError("Audit plan digest mismatch.")

    # Verify frozen candidates file SHA against caller-supplied trusted anchor.
    got_cand_sha = sha256_file(args.candidates)
    if got_cand_sha != args.expected_candidates_sha256.lower():
        raise NLDWAuditError(
            f"Frozen candidates SHA-256 mismatch: got {got_cand_sha}, "
            f"expected {args.expected_candidates_sha256}."
        )
    cands_doc = load_json(args.candidates)
    candidates = cands_doc["candidates"] if isinstance(cands_doc, dict) else cands_doc
    loader = GuardedSplitLoader(
        args.splits,
        schema_path=args.splits_schema,
        contract_path=args.contract,
    )
    expected = load_json(plan_path)["nl_dw_audit"]["review_count"]
    chosen = {row["sample_id"] for row in candidates}
    if len(chosen) != expected or len(candidates) != expected:
        raise NLDWAuditError("Candidate list does not match planned unique review count.")

    def reader(req_ids: tuple[str, ...]) -> list[dict[str, str]]:
        allowed = set(req_ids)
        if not chosen <= allowed:
            raise NLDWAuditError("Audit candidate outside train_fit.")
        # Accept a minimal private map or the original full train_fit map.
        raw = load_json(args.train_texts_json)
        if not isinstance(raw, dict) or set(raw) not in (chosen, allowed):
            raise NLDWAuditError("Text map must match exactly the candidates or train_fit.")
        if any(not isinstance(raw[sid], str) or not raw[sid].strip() for sid in chosen):
            raise NLDWAuditError("Invalid candidate text.")
        return [{"id": sid, "text": raw[sid]} if sid in chosen else {"id": sid} for sid in req_ids]

    loaded = loader.load_examples("noisy_label_audit", reader, role="train_fit")
    texts_by_id = {row["id"]: row["text"] for row in loaded if row["id"] in chosen}
    answers_doc = load_json(args.answers)
    if args.counts_only:
        validated = _validated_import(
            answers_doc,
            candidates,
            texts_by_id,
            expected_input_digest=args.expected_input_digest,
            inspected_top_fraction=len(candidates) / 9003,
        )[1]
        counts = Counter(row["decision"] for row in validated)
        print(
            "AUDIT_COUNTS_ONLY | "
            + " | ".join(f"{kind}={counts[kind]}" for kind in sorted(ALLOWED_HUMAN_DECISIONS))
        )
        return 0

    report = build_report_from_human_answers(
        answers_doc,
        candidates,
        texts_by_id,
        expected_input_digest=args.expected_input_digest,
        git_sha=args.git_sha,
        config_sha256=args.config_sha256,
        inspected_top_fraction=len(candidates) / 9003,
        schema_path=args.schema,
        status=args.status,
        notes=args.notes,
    )
    atomic_write_json(args.out, report)
    s = report["summary"]
    print(
        f"AUDIT_IMPORTED | status={report['status']} | inspected={s['n_inspected']} | "
        f"suspected={s['n_suspected']} | downweighted={s['n_downweighted']}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
