"""Reusable v1.2.0 schema-validated validation_logits.json (+ deterministic gzip) writer (Issue #6).

Aligns records by exact ordered split & IDs, rejects label/order mismatches, preserves exact
77 canonical intent spellings, omits `text_preview` and raw message text, and reuses
`policy_core.extract_signals` and `decide_vectorized`.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

if __package__ in (None, ""):
    from contracts_io import CONTRACT_VERSION, atomic_write_text, sha256_json
    from policy_core import decide_vectorized, extract_signals
    from report_ablation import ReportValidationError, _validate_against_schema
else:
    from .contracts_io import CONTRACT_VERSION, atomic_write_text, sha256_json
    from .policy_core import decide_vectorized, extract_signals
    from .report_ablation import ReportValidationError, _validate_against_schema

ACTION_NAMES = ("AUTO_ROUTE", "AGENT_ASSIST", "HUMAN_ESCALATE")
EXPECTED_NUM_LABELS = 77


def _sha256_text_placeholder(raw_id: str) -> str:
    return hashlib.sha256(raw_id.encode("utf-8")).hexdigest()


def build_validation_logits(
    *,
    ids_baseline: Sequence[str],
    ids_tuned: Sequence[str],
    labels: np.ndarray,
    logits_baseline: np.ndarray,
    logits_tuned: np.ndarray,
    split_name: str,
    id2label: Mapping[str, str],
    queue_lookup: Mapping[str, Any],
    policy_baseline: Mapping[str, Any],
    policy_tuned: Mapping[str, Any],
    generated_at: str,
    git_sha: str,
    config_sha256: str,
    seed: int,
    provenance: str,
    schema_path: Path | str,
    text_sha256s: Sequence[str] | None = None,
    split_meta: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble and schema-validate validation_logits.json (never includes raw text/preview)."""
    if split_name not in ("val", "test"):
        raise ReportValidationError(f"split_name must be 'val' or 'test', got {split_name!r}.")
    if provenance not in ("measured", "projected", "illustrative"):
        raise ReportValidationError(f"Invalid provenance: {provenance!r}.")

    ids_b = [str(x) for x in ids_baseline]
    ids_t = [str(x) for x in ids_tuned]
    if ids_b != ids_t:
        raise ReportValidationError("Baseline and tuned ID ordering mismatch.")
    n = len(ids_b)
    if n == 0 or len(set(ids_b)) != n:
        raise ReportValidationError("IDs must be non-empty and unique.")

    y = np.asarray(labels)
    zb = np.asarray(logits_baseline, dtype=np.float64)
    zt = np.asarray(logits_tuned, dtype=np.float64)
    if y.ndim != 1 or len(y) != n or y.dtype.kind not in "iu":
        raise ReportValidationError("labels must be 1D integers matching ID count.")
    if np.any((y < 0) | (y >= EXPECTED_NUM_LABELS)):
        raise ReportValidationError("labels out of range 0..76.")
    if zb.shape != (n, EXPECTED_NUM_LABELS) or zt.shape != (n, EXPECTED_NUM_LABELS):
        raise ReportValidationError(f"Expected logits shape ({n}, {EXPECTED_NUM_LABELS}).")
    if not (np.all(np.isfinite(zb)) and np.all(np.isfinite(zt))):
        raise ReportValidationError("Non-finite logits detected.")

    if text_sha256s is not None:
        if len(text_sha256s) != n:
            raise ReportValidationError("text_sha256s length mismatch.")
        t_shas = [str(s) for s in text_sha256s]
    else:
        t_shas = [_sha256_text_placeholder(eid) for eid in ids_b]

    sig_b = extract_signals(
        zb,
        temperature=float(policy_baseline["calibration"]["temperature"]),
        queue_lookup=queue_lookup,
    )
    sig_t = extract_signals(
        zt, temperature=float(policy_tuned["calibration"]["temperature"]), queue_lookup=queue_lookup
    )
    act_b = decide_vectorized(sig_b, policy_baseline)
    act_t = decide_vectorized(sig_t, policy_tuned)
    qids = queue_lookup["queue_ids"]
    e_thr_b = float(policy_baseline["oos_guardrail"]["energy_threshold"])
    e_thr_t = float(policy_tuned["oos_guardrail"]["energy_threshold"])
    xq_b = policy_baseline.get("cross_queue_check") or {}
    xq_t = policy_tuned.get("cross_queue_check") or {}
    xq_en_b = bool(xq_b.get("enabled", False))
    xq_en_t = bool(xq_t.get("enabled", False))
    xq_cap_b = float(xq_b["max_margin_for_dual_intent_flag"]) if xq_en_b else 0.0
    xq_cap_t = float(xq_t["max_margin_for_dual_intent_flag"]) if xq_en_t else 0.0

    def _sig_block(
        sigs: Mapping[str, np.ndarray],
        acts: np.ndarray,
        idx: int,
        e_thr: float,
        xq_enabled: bool,
        xq_cap: float,
    ) -> dict[str, Any]:
        top1 = int(sigs["top1"][idx])
        top1_q = int(sigs["top1_queue"][idx])
        top2_q = int(sigs["top2_queue"][idx])
        margin = float(sigs["margin"][idx])
        return {
            "p1": float(sigs["p1"][idx]),
            "p2": float(sigs["p2"][idx]),
            "margin": margin,
            "entropy_norm": float(sigs["entropy_norm"][idx]),
            "energy_score": float(sigs["energy_score"][idx]),
            "predicted_intent": str(id2label[str(top1)]),
            "predicted_queue_id": str(qids[top1_q]),
            "action": ACTION_NAMES[int(acts[idx])],
            "oos_flagged": bool(float(sigs["energy_score"][idx]) > e_thr),
            "cross_queue_conflict": bool(xq_enabled and top1_q != top2_q and margin <= xq_cap),
        }

    records: list[dict[str, Any]] = []
    for i in range(n):
        lbl = int(y[i])
        records.append(
            {
                "id": ids_b[i],
                "split": split_name,
                "intent": str(id2label[str(lbl)]),
                "label_id": lbl,
                "text_sha256": t_shas[i],
                "logits_baseline": [float(v) for v in zb[i].tolist()],
                "logits_tuned": [float(v) for v in zt[i].tolist()],
                "signals_baseline": _sig_block(sig_b, act_b, i, e_thr_b, xq_en_b, xq_cap_b),
                "signals_tuned": _sig_block(sig_t, act_t, i, e_thr_t, xq_en_t, xq_cap_t),
            }
        )

    split_obj: dict[str, Any] = {
        "name": split_name,
        "n": n,
        "ids_sha256": sha256_json(ids_b),
    }
    if split_meta:
        for k in ("role", "source"):
            if k in split_meta:
                split_obj[k] = split_meta[k]

    doc: dict[str, Any] = {
        "schema_version": CONTRACT_VERSION,
        "contract_version": CONTRACT_VERSION,
        "generated_at": generated_at,
        "git_sha": git_sha,
        "split": split_obj,
        "config_sha256": config_sha256,
        "seed": int(seed),
        "provenance": provenance,
        "gzip": False,
        "records": records,
    }
    _validate_against_schema(doc, schema_path, "validation_logits")
    return doc


def write_validation_logits_pair(
    doc: Mapping[str, Any],
    out_json_path: Path | str,
    *,
    schema_path: Path | str,
    write_gzip: bool = True,
) -> dict[str, Path]:
    """Write canonical validation_logits.json and optional deterministic .json.gz (mtime=0)."""
    _validate_against_schema(doc, schema_path, "validation_logits")
    target = Path(out_json_path)
    try:
        payload = (json.dumps(doc, indent=2, allow_nan=False) + "\n").encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise ReportValidationError(f"Failed to serialize logits report {target}: {exc}") from exc
    try:
        atomic_write_text(target, payload.decode("utf-8"))
    except OSError as exc:
        raise OSError(f"Failed to write logits report {target}: {exc}") from exc
    out = {"json": target}
    if write_gzip:
        gz_path = target.with_name(target.name + ".gz")
        gz_doc = {**doc, "gzip": True}
        _validate_against_schema(gz_doc, schema_path, "validation_logits.gz")
        try:
            gz_bytes = (
                json.dumps(gz_doc, separators=(",", ":"), allow_nan=False) + "\n"
            ).encode("utf-8")
        except (TypeError, ValueError) as exc:
            raise ReportValidationError(
                f"Failed to serialize gzipped logits report {target}: {exc}"
            ) from exc
        buf = io.BytesIO()
        with gzip.GzipFile(filename="", mode="wb", fileobj=buf, mtime=0) as gz:
            gz.write(gz_bytes)
        gz_path.parent.mkdir(parents=True, exist_ok=True)
        gz_path.write_bytes(buf.getvalue())
        out["gz"] = gz_path
    return out
