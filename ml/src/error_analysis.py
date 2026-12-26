"""OOF-only error taxonomy, confusable pairs, slices, and failure gallery builder (Issue #5).

Strictly consumes clean train_fit OOF predictions + reconciled outer actions.
Never reads val, sealed test, or reserved probe_eval. Never emits raw customer text
in public artifacts (uses hashed IDs and text_sha256 only; text_preview defaults to None).

CLI:
    python ml/src/error_analysis.py --validate artifacts/reports/error_taxonomy.json
    python ml/src/error_analysis.py --oof artifacts/oof/r3 --policy artifacts/policy/routing_policy.tuned.json \\
        --sidecar tmp/issue-4/r3_policy_sidecar.json --out tmp/issue-5/error_taxonomy.v2.json
"""

from __future__ import annotations

import argparse
import json
import re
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
        atomic_write_json,
        load_json,
        sha256_bytes,
        sha256_file,
        sha256_json,
    )
    from policy_core import build_queue_lookup, decide_vectorized, extract_signals
else:
    from .contracts_io import (
        CONTRACT_VERSION,
        atomic_write_json,
        load_json,
        sha256_bytes,
        sha256_file,
        sha256_json,
    )
    from .policy_core import build_queue_lookup, decide_vectorized, extract_signals

ACTION_NAMES = {0: "AUTO_ROUTE", 1: "AGENT_ASSIST", 2: "HUMAN_ESCALATE"}
SLANG_CUES = frozenset(
    {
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
)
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
    word_count: int | None,
    actual_token_count: int | None,
    max_token_length: int,
    has_typo_or_slang: bool,
    oof_loss: float,
    loss_p98: float,
) -> tuple[str, str]:
    """Deterministic precedence classifier mapping one OOF error to a frozen FailureFamily."""
    if actual_token_count is not None and actual_token_count > max_token_length:
        return (
            "long_truncated_input",
            f"Untruncated token count {actual_token_count} exceeded max_length {max_token_length}.",
        )
    if word_count is not None and word_count <= 5:
        return "short_underspecified_input", "Short input (<=5 whitespace tokens); limited context."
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
            "Extreme clean OOF loss relative to peer errors; not proof of mislabel without human audit.",
        )
    return "other", "Same-queue confusion without a dominant surface-form cue."


def _compute_per_row_signals(
    *,
    raw_logits: np.ndarray,
    folds: np.ndarray | None,
    per_fold_policies: Mapping[int, Mapping[str, Any]] | None,
    temperature: float,
    energy_threshold: float,
    conflict_margin_cap: float,
    ql: Mapping[str, Any],
    outer_actions: np.ndarray | None = None,
    verify_actions: bool = False,
) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray, np.ndarray]:
    """Compute full-precision per-row signals using held-out fold policies when available."""
    n = raw_logits.shape[0]
    row_e_thr = np.full(n, float(energy_threshold), dtype=np.float64)
    row_cap = np.full(n, float(conflict_margin_cap), dtype=np.float64)

    if per_fold_policies is None or folds is None:
        sigs = extract_signals(raw_logits, temperature=temperature, queue_lookup=ql)
        return sigs, row_e_thr, row_cap, np.full(n, float(temperature), dtype=np.float64)

    row_temp = np.empty(n, dtype=np.float64)
    merged: dict[str, np.ndarray] | None = None
    replayed_actions = np.full(n, -1, dtype=np.int8)
    for k in sorted(per_fold_policies.keys()):
        mask = folds == int(k)
        if not np.any(mask):
            continue
        pol_k = per_fold_policies[k]
        tk = float(pol_k["calibration"]["temperature"])
        ek = float(pol_k["oos_guardrail"]["energy_threshold"])
        ck = float(pol_k["cross_queue_check"]["max_margin_for_dual_intent_flag"])
        sk = extract_signals(raw_logits[mask], temperature=tk, queue_lookup=ql)
        if merged is None:
            merged = {
                key: np.empty((n, *val.shape[1:]), dtype=val.dtype) for key, val in sk.items()
            }
        for key, val in sk.items():
            merged[key][mask] = val
        row_temp[mask] = tk
        row_e_thr[mask] = ek
        row_cap[mask] = ck
        replayed_actions[mask] = decide_vectorized(sk, pol_k)

    assert merged is not None and np.all(replayed_actions >= 0)
    if (
        verify_actions
        and outer_actions is not None
        and not np.array_equal(replayed_actions, outer_actions)
    ):
        n_diff = int(np.sum(replayed_actions != outer_actions))
        raise ValueError(
            f"Per-fold policy replay disagreed with supplied outer_actions on {n_diff} rows."
        )
    return merged, row_e_thr, row_cap, row_temp


def _find_top_near_duplicate_pair(
    records: Sequence[Mapping[str, Any]],
    texts_by_id: Mapping[str, str],
    *,
    min_jaccard: float = 0.80,
    max_df: int = 250,
) -> tuple[dict[str, Any], dict[str, Any], float, bool] | None:
    """Bounded inverted-index char 3-gram Jaccard scan over OOF error records (no dense O(N^2))."""
    if len(records) < 2:
        return None
    norm_by_id: dict[str, str] = {}
    grams_by_id: dict[str, set[str]] = {}
    rec_by_id: dict[str, dict[str, Any]] = {}
    for rec in records:
        sid = str(rec["sample_id"])
        if sid not in texts_by_id:
            continue
        norm = re.sub(
            r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", str(texts_by_id[sid]).lower())
        ).strip()
        if not norm:
            continue
        norm_by_id[sid] = norm
        grams_by_id[sid] = (
            {norm} if len(norm) < 3 else {norm[i : i + 3] for i in range(len(norm) - 2)}
        )
        rec_by_id[sid] = dict(rec)
    inv: dict[str, list[str]] = defaultdict(list)
    for sid, gs in grams_by_id.items():
        for g in gs:
            inv[g].append(sid)
    cand_hits: dict[tuple[str, str], int] = defaultdict(int)
    for _g, sids in inv.items():
        if 1 < len(sids) <= max_df:
            sids_sorted = sorted(sids)
            for i_a in range(len(sids_sorted)):
                a = sids_sorted[i_a]
                for i_b in range(i_a + 1, len(sids_sorted)):
                    cand_hits[(a, sids_sorted[i_b])] += 1
    best: tuple[float, int, str, str, bool] | None = None
    for (a, b), hits in cand_hits.items():
        if hits < 4 and norm_by_id[a] != norm_by_id[b]:
            continue
        ga, gb = grams_by_id[a], grams_by_id[b]
        jacc = len(ga & gb) / max(1, len(ga | gb))
        is_exact = norm_by_id[a] == norm_by_id[b]
        if jacc < min_jaccard and not is_exact:
            continue
        # Deterministic rank: highest Jaccard, prefer exact normalized dup, then lexicographically smallest IDs.
        if (
            best is None
            or (jacc, 1 if is_exact else 0) > (best[0], best[1])
            or (
                jacc == best[0]
                and (1 if is_exact else 0) == best[1]
                and (a, b) < (best[2], best[3])
            )
        ):
            best = (jacc, 1 if is_exact else 0, a, b, is_exact)
    if best is None:
        return None
    jacc, _ex, a, b, is_exact = best
    return rec_by_id[a], rec_by_id[b], float(jacc), is_exact


def _select_gallery(
    records: Sequence[Mapping[str, Any]],
    texts_by_id: Mapping[str, str] | None,
) -> list[dict[str, str]]:
    by_fam: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        by_fam[str(rec["failure_family"])].append(dict(rec))
    gallery: list[dict[str, str]] = []
    seen_ids: set[str] = set()
    for fam in sorted(by_fam.keys()):
        chosen = sorted(
            by_fam[fam],
            key=lambda r: (
                0
                if (r["action"] == "AUTO_ROUTE" and r["true_queue_id"] != r["predicted_queue_id"])
                else 1,
                -r["p1"],
                r["sample_id"],
            ),
        )[:2]
        for rec in chosen:
            seen_ids.add(rec["sample_id"])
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
    if texts_by_id is not None:
        nd = _find_top_near_duplicate_pair(records, texts_by_id)
        if nd is not None:
            ra, rb, jacc, is_exact = nd
            pair_hash = sha256_bytes(f"{ra['sample_id']}|{rb['sample_id']}".encode())[:12]
            kind = (
                "exact normalized duplicate"
                if is_exact
                else f"near-duplicate char3 Jaccard={jacc:.3f}"
            )
            for rec in (ra, rb):
                if rec["sample_id"] in seen_ids:
                    continue
                gallery.append(
                    {
                        "sample_id": rec["sample_id"],
                        "failure_family": str(rec["failure_family"]),
                        "reason": (
                            f"Near-duplicate pair [{pair_hash}] ({kind}): "
                            f"{rec['true_intent']} -> {rec['predicted_intent']} "
                            f"({rec['action']}, p1={rec['p1']:.3f})"
                        ),
                    }
                )
    return gallery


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
    conflict_margin_cap: float = 0.10,
    folds: np.ndarray | None = None,
    per_fold_policies: Mapping[int, Mapping[str, Any]] | None = None,
    verify_replayed_actions: bool = False,
    texts_by_id: Mapping[str, str] | None = None,
    text_hashes_by_id: Mapping[str, str] | None = None,
    token_counts_by_id: Mapping[str, int] | None = None,
    max_token_length: int = 128,
    rare_class_ids: Sequence[int] = (),
    seed: int = 42,
    provenance: str = "measured",
    upstream_provenance: Mapping[str, str] | None = None,
    contract_splits_path: Path | str | None = None,
    split_manifest_path: Path | str | None = None,
) -> dict[str, Any]:
    """Build schema-valid error_taxonomy.json (v1.1.0) strictly from clean train_fit OOF errors."""
    z = np.asarray(raw_logits)
    y = np.asarray(labels)
    act = np.asarray(outer_actions)
    n = len(ids)
    if z.ndim != 2 or z.shape != (n, len(id2label)) or not np.all(np.isfinite(z)):
        raise ValueError("raw_logits must be a finite 2D array [N, num_labels].")
    if y.ndim != 1 or y.shape != (n,) or y.dtype.kind not in "iu":
        raise ValueError("labels must be a 1D integer array matching ids.")
    if np.any((y < 0) | (y >= len(id2label))):
        raise ValueError("labels contain out-of-range class indices.")
    if act.ndim != 1 or act.shape != (n,) or act.dtype.kind not in "iu":
        raise ValueError("outer_actions must be a 1D integer array matching ids.")
    if np.any((act < 0) | (act > 2)):
        raise ValueError("outer_actions values must be integers in {0, 1, 2}.")
    if len(set(ids)) != n:
        raise ValueError("Duplicate sample IDs in OOF error taxonomy inputs.")
    if not (0.0 <= float(conflict_margin_cap) <= 1.0):
        raise ValueError("conflict_margin_cap must be in [0, 1].")

    if provenance == "measured":
        if n != 9003:
            raise ValueError(f"Measured train_fit OOF taxonomy requires 9,003 rows, got {n}.")
        if texts_by_id is None and text_hashes_by_id is None:
            raise ValueError(
                "Measured taxonomy requires verified texts_by_id or text_hashes_by_id "
                "(never hashes sample IDs as text_sha256)."
            )
        if not all(str(sid).startswith("banking77:train:") for sid in ids):
            raise ValueError("Measured taxonomy requires namespaced banking77:train:* IDs.")
        if folds is None or per_fold_policies is None or not verify_replayed_actions:
            raise ValueError(
                "Measured taxonomy requires folds, per_fold_policies, and "
                "verify_replayed_actions=True for outer-fold proof."
            )
        f_arr = np.asarray(folds)
        if f_arr.ndim != 1 or f_arr.shape != (n,) or f_arr.dtype.kind not in "iu":
            raise ValueError("Measured taxonomy requires a 1D integer folds array of length 9003.")
        if {int(x) for x in np.unique(f_arr)} != {0, 1, 2, 3, 4}:
            raise ValueError("Measured taxonomy requires all 5 outer folds {0, 1, 2, 3, 4}.")
        if {int(k) for k in per_fold_policies} != {0, 1, 2, 3, 4}:
            raise ValueError("Measured taxonomy requires per_fold_policies for all 5 folds.")
        c_path = (
            Path(contract_splits_path)
            if contract_splits_path is not None
            else Path(__file__).resolve().parents[2] / "contracts/splits.json"
        )
        c_splits = load_json(c_path)
        exp_train_fit_sha = c_splits["roles"]["train_fit"]["ids_sha256"]
        ids_str = [str(s) for s in ids]
        if sha256_json(ids_str) != exp_train_fit_sha:
            raise ValueError("Measured taxonomy row order does not match contracts/splits.json.")
        # Generated IDs are zero padded and stored in ascending source order.
        # Bind every row to its actual holdout, even without the expanded manifest.
        holdouts = {str(k): [] for k in range(5)}
        for sid, fold_number in zip(ids_str, f_arr, strict=True):
            holdouts[str(int(fold_number))].append(sid)
        fold_contract = c_splits["folds"]
        if sha256_json(holdouts) != fold_contract["fold_assignment_sha256"]:
            raise ValueError("OOF holdout assignment disagrees with contracts/splits.json.")
        for entry in fold_contract["folds"]:
            if sha256_json(holdouts[str(entry["fold"])]) != entry["ids_sha256"]:
                raise ValueError("OOF holdout checksum disagrees with contracts/splits.json.")
        if split_manifest_path is not None:
            sm = load_json(split_manifest_path)
            expected_holdout: dict[str, int] = {}
            fold_entries = sm["folds"]["folds"]
            if len(fold_entries) != 5:
                raise ValueError(f"Split manifest must contain 5 folds, got {len(fold_entries)}.")
            for entry in fold_entries:
                k = int(entry["fold"])
                for sid_h in entry["ids"]:
                    sid_hs = str(sid_h)
                    if sid_hs in expected_holdout:
                        raise ValueError(f"Duplicate holdout ID {sid_hs!r} across folds.")
                    expected_holdout[sid_hs] = k
            if set(expected_holdout) != set(ids_str):
                raise ValueError("Measured IDs do not match split manifest holdout union.")
            for idx, sid_s in enumerate(ids_str):
                if int(f_arr[idx]) != expected_holdout[sid_s]:
                    raise ValueError(
                        f"Fold mismatch for {sid_s!r}: got {int(f_arr[idx])}, "
                        f"expected {expected_holdout[sid_s]}."
                    )

    z64 = z.astype(np.float64)
    y64 = y.astype(np.int64)
    act8 = act.astype(np.int8)
    ql = build_queue_lookup(id2label, queue_map)
    sigs, row_e_thr, row_cap, _row_temp = _compute_per_row_signals(
        raw_logits=z64,
        folds=None if folds is None else np.asarray(folds, dtype=np.int64),
        per_fold_policies=per_fold_policies,
        temperature=temperature,
        energy_threshold=energy_threshold,
        conflict_margin_cap=conflict_margin_cap,
        ql=ql,
        outer_actions=act8,
        verify_actions=verify_replayed_actions,
    )
    preds = sigs["top1"]
    top2 = sigs["top2"]
    probs = sigs["probs"]
    p_true = np.clip(probs[np.arange(n), y64], 1e-15, 1.0)
    oof_loss = -np.log(p_true)

    err_indices = [i for i in range(n) if int(preds[i]) != int(y64[i])]
    loss_p98 = float(np.quantile(oof_loss[err_indices], 0.98)) if err_indices else float("inf")
    itq = ql["intent_to_queue"]
    q2t = ql["queue_to_tier"]
    q_ids = ql["queue_ids"]

    records: list[dict[str, Any]] = []
    family_counts: Counter[str] = Counter()
    pair_counts: Counter[tuple[str, str]] = Counter()
    pair_hi_counts: Counter[tuple[str, str]] = Counter()
    pair_actions: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    impact_by_fam: dict[str, dict[str, int]] = defaultdict(
        lambda: {
            "n": 0,
            "wrong_auto_route": 0,
            "unnecessary_agent_assist": 0,
            "unnecessary_human_escalate": 0,
        }
    )

    if texts_by_id is not None:
        id_set = {str(x) for x in ids}
        text_keys = {str(k) for k in texts_by_id}
        if provenance == "measured":
            missing_txt = id_set - text_keys
            extra_txt = text_keys - id_set
            if missing_txt or extra_txt:
                raise ValueError(
                    f"texts_by_id ID mismatch: missing={len(missing_txt)}, extra={len(extra_txt)}."
                )
        if text_hashes_by_id is not None:
            for sid in id_set & text_keys:
                if sid not in text_hashes_by_id:
                    raise ValueError(f"text_hashes_by_id missing sample {sid!r}.")
                got_h = sha256_bytes(str(texts_by_id[sid]).encode("utf-8"))
                if got_h != str(text_hashes_by_id[sid]):
                    raise ValueError(f"Text SHA-256 mismatch for sample {sid!r}.")
    elif provenance == "measured":
        raise ValueError(
            "provenance='measured' requires texts_by_id covering all train_fit rows "
            "(lexical/typo/word-length slices cannot be reproduced from hashes alone)."
        )

    if token_counts_by_id is not None:
        for k, v in token_counts_by_id.items():
            if isinstance(v, bool) or not isinstance(v, int) or v < 0:
                raise ValueError(
                    f"token_counts_by_id[{k!r}] must be a non-negative integer (bool rejected), got {v!r}."
                )

    short_mask = np.zeros(n, dtype=bool)
    long_mask = np.zeros(n, dtype=bool)
    typo_mask = np.zeros(n, dtype=bool)
    dual_mask = np.zeros(n, dtype=bool)
    word_lens = np.full(n, -1, dtype=np.int64)
    for i, sid in enumerate(ids):
        s_str = str(sid)
        p1_q_i = str(q_ids[int(sigs["top1_queue"][i])])
        p2_q_i = str(q_ids[int(sigs["top2_queue"][i])])
        dual_mask[i] = (p1_q_i != p2_q_i) and (float(sigs["margin"][i]) <= float(row_cap[i]))
        if texts_by_id is not None and s_str in texts_by_id:
            toks = str(texts_by_id[s_str]).split()
            word_lens[i] = len(toks)
            short_mask[i] = len(toks) <= 5
            typo_mask[i] = any(tok.lower().strip(".,!?") in SLANG_CUES for tok in toks)
    valid_lens = word_lens[word_lens >= 0]
    if len(valid_lens):
        p95_len = float(np.quantile(valid_lens, 0.95))
        long_mask = word_lens > p95_len

    for i in err_indices:
        sid = str(ids[i])
        t_name = str(id2label[str(int(y64[i]))])
        p_name = str(id2label[str(int(preds[i]))])
        p2_name = str(id2label[str(int(top2[i]))])
        t_q, p_q, p2_q = str(itq[t_name]), str(itq[p_name]), str(itq[p2_name])
        t_tier, p_tier = str(q2t[t_q]), str(q2t[p_q])
        a_int = int(act8[i])
        a_str = ACTION_NAMES[a_int]

        if text_hashes_by_id is not None and sid in text_hashes_by_id:
            t_sha = str(text_hashes_by_id[sid])
        elif texts_by_id is not None and sid in texts_by_id:
            t_sha = sha256_bytes(str(texts_by_id[sid]).encode("utf-8"))
        else:
            if provenance == "measured":
                raise ValueError(f"Missing verified text hash for measured sample {sid!r}.")
            t_sha = sha256_bytes(f"illustrative:{sid}".encode())

        wc = int(word_lens[i]) if word_lens[i] >= 0 else None
        tok_cnt = (
            int(token_counts_by_id[sid])
            if (token_counts_by_id and sid in token_counts_by_id)
            else None
        )
        fam, note = _classify_error_family(
            true_intent=t_name,
            pred_intent=p_name,
            true_queue=t_q,
            pred_queue=p_q,
            word_count=wc,
            actual_token_count=tok_cnt,
            max_token_length=max_token_length,
            has_typo_or_slang=bool(typo_mask[i]),
            oof_loss=float(oof_loss[i]),
            loss_p98=loss_p98,
        )
        # Full-precision routing diagnostic: top-1 vs top-2 predicted queues (NEVER truth vs pred!).
        oos_flag = bool(float(sigs["energy_score"][i]) > float(row_e_thr[i]))
        xq_flag = bool(p_q != p2_q and float(sigs["margin"][i]) <= float(row_cap[i]))

        family_counts[fam] += 1
        pair_counts[(t_name, p_name)] += 1
        pair_actions[(t_name, p_name)][a_str] += 1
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
        yt, pt = y64[mask], preds[mask]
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
    if provenance == "measured":
        # Frequency in all of train_fit, before filtering down to mistakes.
        counts = np.bincount(y64, minlength=len(id2label))
        if np.any(counts == 0):
            raise ValueError("Measured train_fit must contain all 77 intents.")
        observed = set(np.flatnonzero(counts < 50).tolist())
        if rare_set and rare_set != observed:
            raise ValueError("Provided rare class IDs disagree with train_fit frequencies.")
        rare_set = observed
    rare_mask = np.array([int(c) in rare_set for c in y64], dtype=bool)
    hi_mask = ql["class_to_tier"][y64] == 0
    slices = [
        _slice("all_train_fit_oof", np.ones(n, dtype=bool), "All clean train_fit OOF rows."),
        _slice("high_risk_true_tier", hi_mask, "Ground-truth HIGH-risk queue intents."),
        _slice("rare_classes_lt50", rare_mask, "Intents with fewer than 50 train_fit rows."),
        _slice("short_le_5_tokens", short_mask, "Whitespace word count <= 5."),
        _slice(
            "long_gt_p95_tokens",
            long_mask,
            "Whitespace word count > p95 (not proof of truncation).",
        ),
        _slice("typo_slang_cue", typo_mask, "Surface informal/slang cue in train_fit text."),
        _slice(
            "dual_intent_cross_queue",
            dual_mask,
            "Predicted top-1 != top-2 queue within margin cap.",
        ),
        _slice(
            "near_oos_probe_companion",
            np.zeros(n, dtype=bool),
            "Eval-only synthetic near-OOS belongs in companion section, never OOF.",
            synthetic=True,
        ),
    ]

    gallery = _select_gallery(records, texts_by_id)

    prov_note = f"policy_sha256={policy_sha256}"
    if upstream_provenance:
        prov_note += ", " + ", ".join(f"{k}={v}" for k, v in sorted(upstream_provenance.items()))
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
            "ids_sha256": sha256_json([str(x) for x in ids]),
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
                f"Per-row signals matched held-out fold policies ({prov_note}). "
                "cross_queue_conflict uses predicted top-1 vs top-2 queues only."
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
    parser = argparse.ArgumentParser(
        description="Build or validate OOF-only error_taxonomy.json (v1.1.0)."
    )
    parser.add_argument("--validate", type=Path, help="Validate an existing error_taxonomy.json.")
    parser.add_argument("--oof", type=Path, help="OOF directory containing oof_logits.npz.")
    parser.add_argument("--policy", type=Path, help="Fitted routing_policy JSON.")
    parser.add_argument("--sidecar", type=Path, help="Policy sidecar JSON with outer_fold_details.")
    parser.add_argument("--outer-actions", type=Path, help="Optional NPZ containing outer_actions.")
    parser.add_argument(
        "--text-hashes", type=Path, help="Optional JSON mapping sample_id->text_sha256."
    )
    parser.add_argument(
        "--texts-json",
        type=Path,
        help=(
            "JSON mapping train_fit sample_id->raw text for lexical/typo/word-length slices "
            "(required for --provenance measured; raw text is never emitted)."
        ),
    )
    parser.add_argument(
        "--token-counts-json",
        type=Path,
        help="Optional JSON mapping train_fit sample_id->pre-truncation token count (non-negative int).",
    )
    parser.add_argument(
        "--max-token-length",
        type=int,
        default=128,
        help="Model max token length for truncation classification (default: 128).",
    )
    parser.add_argument(
        "--splits", type=Path, help="Optional complete gitignored artifacts/splits.json manifest."
    )
    parser.add_argument("--git-sha", type=str, default="0" * 40)
    parser.add_argument("--out", type=Path, help="Output path for error_taxonomy.json.")
    parser.add_argument(
        "--provenance",
        choices=("measured", "illustrative"),
        default="measured",
    )
    parser.add_argument(
        "--schema",
        type=Path,
        default=Path(__file__).resolve().parents[2]
        / "contracts/schemas/error_taxonomy.schema.json",
    )
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    args = parser.parse_args(argv)
    return _run_main(args, parser)


def _run_main(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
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

    if args.oof and args.out:
        root = args.root.resolve()
        lm = load_json(root / "contracts/label_map.json")
        qm = load_json(root / "contracts/queue_map.json")
        pol = (
            load_json(args.policy)
            if args.policy
            else load_json(root / "contracts/routing_policy.json")
        )
        sc = load_json(args.sidecar) if args.sidecar else None
        oof_npz = args.oof / "oof_logits.npz"
        with np.load(oof_npz, allow_pickle=False) as ar:
            z = np.asarray(ar["logits"], dtype=np.float64)
            y = np.asarray(ar["labels"])
            ids = [str(x) for x in ar["ids"].tolist()]
            folds = np.asarray(ar["folds"]) if "folds" in ar.files else None
        if args.outer_actions:
            with np.load(args.outer_actions, allow_pickle=False) as ar:
                key = "r3_actions" if "r3_actions" in ar.files else "outer_actions"
                acts = np.asarray(ar[key])
        else:
            raise ValueError("--outer-actions NPZ is required for CLI generation.")
        per_fold = None
        if sc and "outer_fold_details" in sc:
            per_fold = {
                int(fd["fold"]): {
                    "calibration": {"temperature": fd["temperature"]},
                    "oos_guardrail": {
                        "enabled": bool(pol["oos_guardrail"]["enabled"]),
                        "energy_threshold": fd["energy_threshold"],
                    },
                    "cross_queue_check": pol["cross_queue_check"],
                    "tier_thresholds": fd["tier_thresholds"],
                }
                for fd in sc["outer_fold_details"]
            }
        th_map = load_json(args.text_hashes) if args.text_hashes else None
        tx_map = load_json(args.texts_json) if args.texts_json else None
        tc_map = load_json(args.token_counts_json) if args.token_counts_json else None
        if args.provenance == "measured" and tx_map is None:
            raise ValueError(
                "--texts-json is required when --provenance measured "
                "(token counts or hashes alone cannot reproduce lexical/typo/word-length slices)."
            )
        if tx_map is not None and not isinstance(tx_map, dict):
            raise ValueError("--texts-json must be a JSON object mapping sample_id -> text.")
        if tc_map is not None and not isinstance(tc_map, dict):
            raise ValueError("--token-counts-json must be a JSON object mapping sample_id -> int.")
        doc = build_error_taxonomy(
            raw_logits=z,
            labels=y,
            ids=ids,
            outer_actions=acts,
            temperature=float(pol["calibration"]["temperature"]),
            energy_threshold=float(pol["oos_guardrail"]["energy_threshold"]),
            conflict_margin_cap=float(pol["cross_queue_check"]["max_margin_for_dual_intent_flag"]),
            folds=folds,
            per_fold_policies=per_fold,
            verify_replayed_actions=per_fold is not None,
            id2label=dict(lm["id2label"]),
            queue_map=qm,
            schema_path=args.schema,
            git_sha=args.git_sha,
            config_sha256=sha256_file(oof_npz),
            policy_sha256=sha256_file(args.policy) if args.policy else "0" * 64,
            texts_by_id=tx_map,
            text_hashes_by_id=th_map,
            token_counts_by_id=tc_map,
            max_token_length=args.max_token_length,
            provenance=args.provenance,
            contract_splits_path=root / "contracts/splits.json",
            split_manifest_path=args.splits,
        )
        atomic_write_json(args.out, doc)
        print(f"TAXONOMY_WROTE | out={args.out} | records={len(doc['records'])}")
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (FileNotFoundError, ValueError, KeyError, json.JSONDecodeError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(1)
