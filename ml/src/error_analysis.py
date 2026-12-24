"""OOF-only error taxonomy, confusable pairs, slices, and failure gallery builder (Issue #5).

Strictly consumes clean train_fit OOF predictions + reconciled outer actions.
Never reads val, sealed test, or reserved probe_eval. Never emits raw customer text
in public artifacts (uses hashed IDs and text_sha256 only; text_preview defaults to None).
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from jsonschema import Draft202012Validator
from sklearn.metrics import f1_score

if __package__ in (None, ""):
    from contracts_io import (
        CONTRACT_VERSION,
        load_json,
        sha256_bytes,
        sha256_json,
    )
    from policy_core import build_queue_lookup, extract_signals
else:
    from .contracts_io import (
        CONTRACT_VERSION,
        load_json,
        sha256_bytes,
        sha256_json,
    )
    from .policy_core import build_queue_lookup, extract_signals

ACTION_NAMES = {0: "AUTO_ROUTE", 1: "AGENT_ASSIST", 2: "HUMAN_ESCALATE"}

# Polarity/entity confusable intent clusters inside BANKING77
POLARITY_CLUSTERS = (
    frozenset({"Refund_not_showing_up", "request_refund"}),
    frozenset({"card_arrival", "card_delivery_estimate", "lost_or_stolen_card"}),
    frozenset({"pending_card_payment", "declined_card_payment", "reverted_card_payment?"}),
    frozenset(
        {
            "pending_transfer",
            "declined_transfer",
            "failed_transfer",
            "transfer_not_received_by_recipient",
        }
    ),
    frozenset({"pending_top_up", "top_up_failed", "top_up_reverted"}),
    frozenset({"change_pin", "pin_blocked"}),
    frozenset({"card_not_working", "contactless_not_working", "virtual_card_not_working"}),
)


def _classify_error_family(
    *,
    true_intent: str,
    pred_intent: str,
    true_queue: str,
    pred_queue: str,
    token_len: int | None,
    has_typo_or_slang: bool,
    oof_loss: float,
    loss_p98: float,
) -> tuple[str, str]:
    """Deterministic precedence classifier mapping one OOF error to a frozen FailureFamily."""
    if token_len is not None and token_len <= 5:
        return "short_underspecified_input", "Short input (<=5 whitespace tokens); limited context."
    if token_len is not None and token_len >= 40:
        return "long_truncated_input", "Long input (>=40 tokens); complex or multi-clause phrasing."
    if has_typo_or_slang:
        return (
            "informal_language_typo_failure",
            "Contains informal phrasing, abbreviation, or typo cue.",
        )
    if any(true_intent in cl and pred_intent in cl for cl in POLARITY_CLUSTERS):
        return (
            "entity_or_polarity_mismatch",
            "Direction/status/entity confusion between closely related banking intents.",
        )
    if true_queue != pred_queue:
        return (
            "cross_queue_semantic_confusion",
            "Predicted intent routes to a different support queue than the true intent.",
        )
    if oof_loss >= loss_p98:
        return (
            "ambiguous_or_noisy_ground_truth",
            "Extreme clean OOF loss relative to peer errors; candidate for human audit only.",
        )
    return "other", "Same-queue confusion without a dominant surface-form cue."


def build_error_taxonomy(
    *,
    raw_logits: np.ndarray,
    labels: np.ndarray,
    ids: Sequence[str],
    outer_actions: np.ndarray,
    temperature: float,
    energy_threshold: float,
    id2label: Mapping[str, str],
    queue_map: Mapping[str, Any],
    schema_path: Path | str,
    git_sha: str,
    config_sha256: str,
    policy_sha256: str,
    texts_by_id: Mapping[str, str] | None = None,
    rare_class_ids: Sequence[int] = (),
    seed: int = 42,
    provenance: str = "measured",
) -> dict[str, Any]:
    """Build schema-valid error_taxonomy.json (v1.1.0) strictly from clean train_fit OOF errors."""
    z = np.asarray(raw_logits, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    act = np.asarray(outer_actions, dtype=np.int8)
    n = len(ids)
    if z.shape[0] != n or y.shape != (n,) or act.shape != (n,):
        raise ValueError("Shape mismatch in OOF error taxonomy inputs.")
    if len(set(ids)) != n:
        raise ValueError("Duplicate sample IDs in OOF error taxonomy inputs.")

    ql = build_queue_lookup(id2label, queue_map)
    sigs = extract_signals(z, temperature=temperature, queue_lookup=ql)
    preds = sigs["top1"]
    probs = sigs["probs"]
    p_true = np.clip(probs[np.arange(n), y], 1e-15, 1.0)
    oof_loss = -np.log(p_true)

    err_indices = [i for i in range(n) if int(preds[i]) != int(y[i])]
    loss_p98 = float(np.quantile(oof_loss[err_indices], 0.98)) if err_indices else float("inf")
    itq = ql["intent_to_queue"]
    q2t = ql["queue_to_tier"]

    records: list[dict[str, Any]] = []
    family_counts: Counter[str] = Counter()
    pair_counts: Counter[tuple[str, str]] = Counter()
    pair_hi_counts: Counter[tuple[str, str]] = Counter()
    impact_by_fam: dict[str, dict[str, int]] = defaultdict(
        lambda: {
            "n": 0,
            "wrong_auto_route": 0,
            "unnecessary_agent_assist": 0,
            "unnecessary_human_escalate": 0,
        }
    )

    slang_cues = {
        "pls",
        "plz",
        "u",
        "ur",
        "idk",
        "asap",
        "thx",
        "wanna",
        "gonna",
        "cant",
        "dont",
        "didnt",
        "havent",
    }
    short_mask = np.zeros(n, dtype=bool)
    long_mask = np.zeros(n, dtype=bool)
    token_lens = np.full(n, -1, dtype=np.int64)
    if texts_by_id is not None:
        for i, sid in enumerate(ids):
            toks = str(texts_by_id.get(sid, "")).split()
            token_lens[i] = len(toks)
        valid_lens = token_lens[token_lens >= 0]
        p95_len = float(np.quantile(valid_lens, 0.95)) if len(valid_lens) else 40.0
        short_mask = (token_lens >= 0) & (token_lens <= 5)
        long_mask = token_lens > p95_len

    for i in err_indices:
        sid = str(ids[i])
        t_name = str(id2label[str(int(y[i]))])
        p_name = str(id2label[str(int(preds[i]))])
        t_q, p_q = str(itq[t_name]), str(itq[p_name])
        t_tier, p_tier = str(q2t[t_q]), str(q2t[p_q])
        a_int = int(act[i])
        a_str = ACTION_NAMES[a_int]
        raw_text = str(texts_by_id.get(sid, "")) if texts_by_id else None
        t_sha = sha256_bytes((raw_text if raw_text is not None else sid).encode("utf-8"))
        toks = raw_text.lower().split() if raw_text is not None else None
        has_slang = bool(toks and any(tok.strip(".,!?") in slang_cues for tok in toks))
        fam, note = _classify_error_family(
            true_intent=t_name,
            pred_intent=p_name,
            true_queue=t_q,
            pred_queue=p_q,
            token_len=len(toks) if toks is not None else None,
            has_typo_or_slang=has_slang,
            oof_loss=float(oof_loss[i]),
            loss_p98=loss_p98,
        )
        oos_flag = bool(float(sigs["energy_score"][i]) > float(energy_threshold))
        xq_flag = bool(t_q != p_q and float(sigs["margin"][i]) <= 0.10)
        family_counts[fam] += 1
        pair_counts[(t_name, p_name)] += 1
        if t_q != p_q and (t_tier == "HIGH" or p_tier == "HIGH"):
            pair_hi_counts[(t_name, p_name)] += 1

        imp = impact_by_fam[fam]
        imp["n"] += 1
        if a_int == 0 and t_q != p_q:
            imp["wrong_auto_route"] += 1
        elif a_int == 1 and t_q == p_q:
            imp["unnecessary_agent_assist"] += 1
        elif a_int == 2 and t_q == p_q:
            imp["unnecessary_human_escalate"] += 1

        records.append(
            {
                "sample_id": sid,
                "text_sha256": t_sha,
                "text_preview": None,
                "true_intent": t_name,
                "true_queue_id": t_q,
                "true_risk_tier": t_tier,
                "predicted_intent": p_name,
                "predicted_queue_id": p_q,
                "predicted_risk_tier": p_tier,
                "action": a_str,
                "p1": round(float(sigs["p1"][i]), 6),
                "margin": round(float(sigs["margin"][i]), 6),
                "entropy_norm": round(float(sigs["entropy_norm"][i]), 6),
                "energy_score": round(float(sigs["energy_score"][i]), 6),
                "oos_flagged": oos_flag,
                "cross_queue_conflict": xq_flag,
                "failure_family": fam,
                "note": note,
            }
        )

    # Sort confusable pairs: cross-queue HIGH count desc, then total OOF count desc, then names asc.
    pairs = [
        {
            "intent_a": a,
            "intent_b": b,
            "queue_a": str(itq[a]),
            "queue_b": str(itq[b]),
            "cross_queue_high_count": int(pair_hi_counts[(a, b)]),
            "oof_count": int(cnt),
        }
        for (a, b), cnt in sorted(
            pair_counts.items(),
            key=lambda kv: (-int(pair_hi_counts[kv[0]]), -int(kv[1]), kv[0][0], kv[0][1]),
        )[:50]
    ]

    def _slice(name: str, mask: np.ndarray, notes: str, synthetic: bool = False) -> dict[str, Any]:
        cnt = int(np.sum(mask))
        if cnt == 0:
            return {
                "name": name,
                "n": 0,
                "accuracy_top1": None,
                "macro_f1": None,
                "notes": notes,
                "synthetic": synthetic,
                "error_count": 0,
            }
        yt, pt = y[mask], preds[mask]
        present = sorted(set(yt.tolist()))
        return {
            "name": name,
            "n": cnt,
            "accuracy_top1": round(float(np.mean(pt == yt)), 6),
            "macro_f1": round(
                float(f1_score(yt, pt, labels=present, average="macro", zero_division=0)), 6
            ),
            "notes": notes,
            "synthetic": synthetic,
            "error_count": int(np.sum(pt != yt)),
        }

    rare_set = set(int(c) for c in rare_class_ids)
    rare_mask = np.array([int(c) in rare_set for c in y], dtype=bool)
    hi_mask = ql["class_to_tier"][y] == 0
    slices = [
        _slice("all_train_fit_oof", np.ones(n, dtype=bool), "All clean train_fit OOF rows."),
        _slice("high_risk_true_tier", hi_mask, "Ground-truth HIGH-risk queue intents."),
        _slice("rare_classes_lt50", rare_mask, "Intents with fewer than 50 train_fit rows."),
        _slice(
            "short_le_5_tokens", short_mask, "Whitespace token count <= 5 (if texts available)."
        ),
        _slice(
            "long_gt_p95_tokens", long_mask, "Whitespace token count > p95 (if texts available)."
        ),
        _slice(
            "near_oos_probe_companion",
            np.zeros(n, dtype=bool),
            "Eval-only synthetic near-OOS belongs in companion section, never OOF.",
            synthetic=True,
        ),
    ]

    # Deterministic failure gallery: up to 2 top-confidence wrong cases per family (>=5 families, >=10 rows if evidenced).
    by_fam: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        by_fam[rec["failure_family"]].append(rec)
    gallery: list[dict[str, str]] = []
    for fam in sorted(by_fam.keys()):
        chosen = sorted(
            by_fam[fam],
            key=lambda r: (0 if r["action"] == "AUTO_ROUTE" else 1, -r["p1"], r["sample_id"]),
        )[:2]
        for rec in chosen:
            gallery.append(
                {
                    "sample_id": rec["sample_id"],
                    "failure_family": fam,
                    "reason": (
                        f"{rec['true_intent']} -> {rec['predicted_intent']} "
                        f"({rec['action']}, p1={rec['p1']:.3f}, {rec['note']})"
                    ),
                }
            )

    doc = {
        "schema_version": CONTRACT_VERSION,
        "contract_version": CONTRACT_VERSION,
        "generated_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_sha": git_sha,
        "split": {
            "name": "train_fit",
            "role": "OOF error analysis (5-fold, seed 42; no val/test/probe rows)",
            "n": n,
            "source": "PolyAI/banking77 train",
            "ids_sha256": sha256_json(list(ids)),
        },
        "config_sha256": config_sha256,
        "seed": seed,
        "provenance": provenance,
        "records": records,
        "family_counts": dict(sorted(family_counts.items())),
        "confusable_pairs": pairs,
        "slices": slices,
        "decision_impact": {
            "by_family": [
                {"failure_family": fam, **impact_by_fam[fam]}
                for fam in sorted(impact_by_fam.keys())
            ],
            "note": (
                f"Derived from reconciled outer-CV actions (policy_sha256={policy_sha256}). "
                "Note: Issue #5 mentions near-OOS failures, which are synthetic eval-only "
                "and strictly excluded from this train_fit OOF taxonomy."
            ),
        },
        "failure_gallery": gallery,
    }
    schema = load_json(schema_path)
    errors = sorted(Draft202012Validator(schema).iter_errors(doc), key=lambda e: list(e.path))
    if errors:
        raise ValueError(f"error_taxonomy schema error: {errors[0].message}")
    return doc


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build OOF-only error_taxonomy.json (v1.1.0).")
    parser.add_argument("--validate", type=Path, help="Validate an existing error_taxonomy.json.")
    parser.add_argument(
        "--schema",
        type=Path,
        default=Path(__file__).resolve().parents[2]
        / "contracts/schemas/error_taxonomy.schema.json",
    )
    args = parser.parse_args(argv)
    if args.validate:
        doc = load_json(args.validate)
        schema = load_json(args.schema)
        errors = sorted(Draft202012Validator(schema).iter_errors(doc), key=lambda e: list(e.path))
        if errors:
            print(f"TAXONOMY_INVALID | {errors[0].message}")
            return 1
        print(
            f"TAXONOMY_OK | records={len(doc['records'])} | "
            f"families={len(doc['family_counts'])} | gallery={len(doc['failure_gallery'])}"
        )
        return 0
    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
