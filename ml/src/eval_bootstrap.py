"""Chunked paired bootstrap CIs and exact discrete prefix AURC / E-AURC helpers (Issue #6).

Follows docs/EVALUATION.md §8:
- Identical paired resample indices (with replacement) shared across both models and all
  7 headline deltas (`accuracy_top1`, `macro_f1`, `ece15_calibrated`, `expected_cost`,
  `auto_route_precision_{70,80,90}`), recomputing nonlinear metrics per resample on the
  full 77-label universe and equal-width 15-bin ECE.
- Deterministic tie-breaking (`kind="mergesort"`) for ranked precision@coverage and AURC.
- Never widens genuinely degenerate intervals (identical models produce exact 0, 0, 0).
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

if __package__ in (None, ""):
    from eval_metrics import compute_ece_equal_width
else:
    from .eval_metrics import compute_ece_equal_width


def compute_canonical_array_sha256(arr: np.ndarray) -> str:
    """Compute SHA-256 over canonical dtype/shape header plus C-contiguous little-endian bytes."""
    a = np.ascontiguousarray(arr)
    dt = a.dtype.newbyteorder("<") if a.dtype.byteorder not in ("<", "|") else a.dtype
    if dt != a.dtype:
        a = a.astype(dt, copy=False)
    header = f"{a.dtype.str}|{tuple(a.shape)}\n".encode("ascii")
    h = hashlib.sha256()
    h.update(header)
    h.update(a.tobytes(order="C"))
    return h.hexdigest()


def validate_paired_inputs(
    *,
    ids: Sequence[str],
    labels: np.ndarray,
    logits_baseline: np.ndarray,
    logits_tuned: np.ndarray,
    num_labels: int = 77,
    ids_tuned: Sequence[str] | None = None,
) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray]:
    """Validate IDs, labels, and finite 77-wide paired logits BEFORE dtype coercion."""
    if not isinstance(ids, Sequence) or isinstance(ids, (str, bytes)) or len(ids) == 0:
        raise ValueError("ids must be a non-empty sequence.")
    ids_b = [str(x) for x in ids]
    if any(not x.strip() for x in ids_b):
        raise ValueError("ids must not contain blank entries.")
    if len(set(ids_b)) != len(ids_b):
        raise ValueError("Duplicate IDs detected in paired evaluation inputs.")
    if ids_tuned is not None and (
        not isinstance(ids_tuned, Sequence)
        or isinstance(ids_tuned, (str, bytes))
        or [str(x) for x in ids_tuned] != ids_b
    ):
        raise ValueError("Baseline and tuned ID ordering mismatch.")

    y_raw = np.asarray(labels)
    if y_raw.ndim != 1 or len(y_raw) != len(ids_b):
        raise ValueError("labels must be a 1D array matching len(ids).")
    if y_raw.dtype == np.bool_ or y_raw.dtype.kind not in "iu":
        raise ValueError("labels must have integer dtype (booleans/floats rejected).")
    if np.any((y_raw < 0) | (y_raw >= num_labels)):
        raise ValueError(f"labels out of valid range 0..{num_labels - 1}.")

    zb_raw = np.asarray(logits_baseline)
    zt_raw = np.asarray(logits_tuned)
    exp_shape = (len(ids_b), num_labels)
    for name, arr in (("logits_baseline", zb_raw), ("logits_tuned", zt_raw)):
        if arr.shape != exp_shape:
            raise ValueError(f"{name} must have shape {exp_shape}, got {arr.shape}.")
        if arr.dtype == np.bool_ or arr.dtype.kind not in "fiu":
            raise ValueError(f"{name} must have numeric dtype (booleans rejected).")
    zb = zb_raw.astype(np.float64, copy=False)
    zt = zt_raw.astype(np.float64, copy=False)
    if not (np.all(np.isfinite(zb)) and np.all(np.isfinite(zt))):
        raise ValueError("Non-finite values detected in paired logits.")
    return ids_b, y_raw.astype(np.int64, copy=False), zb, zt


def discrete_prefix_risk_coverage(
    probs: np.ndarray,
    correct_q: np.ndarray,
    correct_i: np.ndarray,
    *,
    max_display_points: int = 10,
) -> dict[str, Any]:
    """Compute exact discrete prefix AURC, oracle AURC, and E-AURC across k = 1..N.

    Convention (finite-sample discrete prefix):
    - Sort examples by descending max probability with deterministic stable tie-breaking
      (`kind="mergesort"`).
    - Compute cumulative error rate `e(k) = (1 / k) * sum_{j=1..k} (1 - correct_i[order[j]])`
      for EVERY retained count `k = 1..N`.
    - `AURC = mean_{k=1..N} e(k)`.
    - `oracle_AURC` uses the identical measure with all correct predictions ranked first.
    - `E-AURC = AURC - oracle_AURC`.
    - Only display `points` are decimated to at most `max_display_points`.
    """
    p = np.asarray(probs, dtype=np.float64)
    cq = np.asarray(correct_q, dtype=np.float64)
    ci = np.asarray(correct_i, dtype=np.float64)
    n = len(ci)
    if n == 0 or p.shape[0] != n or cq.shape != (n,) or ci.shape != (n,):
        raise ValueError("Non-empty aligned probs, correct_q, and correct_i required.")

    conf = np.max(p, axis=1)
    # Stable mergesort for deterministic tie-breaking preserving input order on equal confidence.
    order = np.argsort(-conf, kind="mergesort")
    ks = np.arange(1, n + 1, dtype=np.float64)
    cum_err = np.cumsum(1.0 - ci[order]) / ks
    aurc = float(np.mean(cum_err))

    # Oracle ranks all correct predictions first (1.0 before 0.0).
    oracle_ci = np.sort(ci)[::-1]
    oracle_cum_err = np.cumsum(1.0 - oracle_ci) / ks
    oracle_aurc = float(np.mean(oracle_cum_err))
    e_aurc = float(max(0.0, aurc - oracle_aurc))

    # Decimate ONLY display points (always includes final full-coverage point k=N).
    if n <= max_display_points:
        display_ks = list(range(1, n + 1))
    else:
        raw_ks = [max(1, round(float(f) * n)) for f in np.linspace(0.1, 1.0, max_display_points)]
        display_ks = sorted(set(raw_ks))
        if display_ks[-1] != n:
            display_ks.append(n)

    points = [
        {
            "threshold": float(conf[order[k - 1]]),
            "coverage": float(k / n),
            "accuracy": float(np.mean(ci[order[:k]])),
            "precision_queue": float(np.mean(cq[order[:k]])),
        }
        for k in display_ks
    ]
    return {
        "points": points,
        "aurc": aurc,
        "e_aurc": e_aurc,
        "oracle_aurc": oracle_aurc,
    }


def _macro_f1_from_cm_counts(y: np.ndarray, pred: np.ndarray, num_labels: int) -> float:
    """Fast exact Macro-F1 across the full `num_labels` universe (matches sklearn zero_division=0)."""
    tp = np.bincount(y[y == pred], minlength=num_labels).astype(np.float64)
    fp = np.bincount(pred[y != pred], minlength=num_labels).astype(np.float64)
    fn = np.bincount(y[y != pred], minlength=num_labels).astype(np.float64)
    denom = 2.0 * tp + fp + fn
    f1 = np.divide(2.0 * tp, denom, out=np.zeros(num_labels, dtype=np.float64), where=denom > 0.0)
    return float(np.mean(f1))


def _ranked_precision_at_coverage(conf: np.ndarray, correct_q: np.ndarray, cov: float) -> float:
    """Confidence-ranked queue precision proxy at fixed coverage (deterministic mergesort ties)."""
    k = max(1, round(cov * len(correct_q)))
    order = np.argsort(-conf, kind="mergesort")[:k]
    return float(np.mean(correct_q[order]))


def _ci_summary(observed: float, samples: np.ndarray) -> dict[str, float]:
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return {"value": float(observed), "ci_low": float(lo), "ci_high": float(hi)}


def compute_paired_bootstrap_deltas(
    *,
    y: np.ndarray,
    probs_baseline: np.ndarray,
    probs_tuned: np.ndarray,
    cost_baseline: np.ndarray,
    cost_tuned: np.ndarray,
    class_to_queue: np.ndarray,
    num_labels: int = 77,
    n_resamples: int = 10000,
    seed: int = 42,
    chunk_size: int = 500,
    coverages: tuple[float, ...] = (0.7, 0.8, 0.9),
) -> dict[str, dict[str, float]]:
    """Compute exact chunked paired bootstrap 95% CIs (tuned_minus_baseline) on shared draws."""
    if isinstance(n_resamples, bool) or not isinstance(n_resamples, int) or n_resamples < 1:
        raise ValueError("n_resamples must be a positive integer.")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer.")

    n = len(y)
    conf_b = np.max(probs_baseline, axis=1)
    conf_t = np.max(probs_tuned, axis=1)
    pred_b = np.argmax(probs_baseline, axis=1)
    pred_t = np.argmax(probs_tuned, axis=1)
    corr_b = (pred_b == y).astype(np.float64)
    corr_t = (pred_t == y).astype(np.float64)
    cq_b = (class_to_queue[pred_b] == class_to_queue[y]).astype(np.float64)
    cq_t = (class_to_queue[pred_t] == class_to_queue[y]).astype(np.float64)

    # Observed point estimates (tuned minus baseline)
    obs: dict[str, float] = {
        "accuracy_top1": float(np.mean(corr_t - corr_b)),
        "macro_f1": _macro_f1_from_cm_counts(y, pred_t, num_labels)
        - _macro_f1_from_cm_counts(y, pred_b, num_labels),
        "ece15_calibrated": compute_ece_equal_width(probs_tuned, y, n_bins=15)
        - compute_ece_equal_width(probs_baseline, y, n_bins=15),
        "expected_cost": float(np.mean(cost_tuned - cost_baseline)),
    }
    for cov in coverages:
        pct = round(cov * 100)
        obs[f"auto_route_precision_{pct}"] = _ranked_precision_at_coverage(
            conf_t, cq_t, cov
        ) - _ranked_precision_at_coverage(conf_b, cq_b, cov)

    # Fast exact shortcut when BOTH models have identical prediction/confidence/cost vectors:
    # every single resample produces delta == 0.0, so never artificially widen.
    cost_b = np.asarray(cost_baseline, dtype=np.float64)
    cost_t = np.asarray(cost_tuned, dtype=np.float64)
    identical_pair = (
        np.array_equal(pred_b, pred_t)
        and np.array_equal(conf_b, conf_t)
        and np.array_equal(cost_b, cost_t)
    )
    if identical_pair:
        return {k: {"value": 0.0, "ci_low": 0.0, "ci_high": 0.0} for k in obs}

    # Pre-allocate per-metric bootstrap delta arrays; sample in chunks with shared RNG draws.
    draws: dict[str, np.ndarray] = {k: np.empty(n_resamples, dtype=np.float64) for k in obs}
    rng = np.random.default_rng(seed)
    acc_diff = corr_t - corr_b
    cost_diff = cost_t - cost_b
    pos = 0
    while pos < n_resamples:
        m = min(chunk_size, n_resamples - pos)
        idx_mat = rng.integers(0, n, size=(m, n))
        # Vectorized linear deltas for this chunk
        draws["accuracy_top1"][pos : pos + m] = np.mean(acc_diff[idx_mat], axis=1)
        draws["expected_cost"][pos : pos + m] = np.mean(cost_diff[idx_mat], axis=1)
        # Recompute nonlinear metrics per resample on the exact SAME drawn indices!
        for r in range(m):
            idx = idx_mat[r]
            yi = y[idx]
            pb_i, pt_i = probs_baseline[idx], probs_tuned[idx]
            prb_i, prt_i = pred_b[idx], pred_t[idx]
            draws["macro_f1"][pos + r] = _macro_f1_from_cm_counts(
                yi, prt_i, num_labels
            ) - _macro_f1_from_cm_counts(yi, prb_i, num_labels)
            draws["ece15_calibrated"][pos + r] = compute_ece_equal_width(
                pt_i, yi, n_bins=15
            ) - compute_ece_equal_width(pb_i, yi, n_bins=15)
            cb_i, ct_i = conf_b[idx], conf_t[idx]
            cqb_i, cqt_i = cq_b[idx], cq_t[idx]
            for cov in coverages:
                pct = round(cov * 100)
                draws[f"auto_route_precision_{pct}"][pos + r] = _ranked_precision_at_coverage(
                    ct_i, cqt_i, cov
                ) - _ranked_precision_at_coverage(cb_i, cqb_i, cov)
        pos += m

    return {k: _ci_summary(obs[k], draws[k]) for k in obs}


def _require_hex64(value: Any, field: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(ch not in "0123456789abcdef" for ch in value)
    ):
        raise ValueError(f"{field} must be a 64-char lowercase hex SHA-256.")
    return value


def validate_sealed_eval_receipt(
    receipt: Mapping[str, Any] | None,
    *,
    expected_freeze_sha256: str | None = None,
    expected_split_manifest_sha256: str | None = None,
    expected_paired_ids_sha256: str | None = None,
    expected_model_digests: Mapping[str, str] | None = None,
    expected_policy_digests: Mapping[str, str] | None = None,
    expected_labels_sha256: str | None = None,
    expected_logits_baseline_sha256: str | None = None,
    expected_logits_tuned_sha256: str | None = None,
    require_independent_anchors: bool = True,
) -> dict[str, Any]:
    """Verify a completed single-pass sealed-test receipt AND bind array content digests."""
    if not isinstance(receipt, Mapping):
        raise ValueError(
            "Measured eval_summary requires a validated completed sealed-test receipt."
        )
    if receipt.get("status") != "completed":
        raise ValueError(
            f"Sealed-test receipt status must be 'completed', got {receipt.get('status')!r}."
        )
    cnt = receipt.get("test_eval_count")
    if isinstance(cnt, bool) or cnt != 1:
        raise ValueError(f"Sealed-test receipt test_eval_count must be integer 1, got {cnt!r}.")
    if receipt.get("split") != "test":
        raise ValueError(f"Sealed-test receipt split must be 'test', got {receipt.get('split')!r}.")

    for field in (
        "freeze_sha256",
        "split_manifest_sha256",
        "results_sha256",
        "paired_ids_sha256",
        "labels_sha256",
        "logits_baseline_sha256",
        "logits_tuned_sha256",
    ):
        _require_hex64(receipt.get(field), f"Sealed-test receipt {field}")

    if require_independent_anchors:
        for exp_val, field in (
            (expected_freeze_sha256, "expected_freeze_sha256"),
            (expected_split_manifest_sha256, "expected_split_manifest_sha256"),
            (expected_paired_ids_sha256, "expected_paired_ids_sha256"),
            (expected_labels_sha256, "expected_labels_sha256"),
            (expected_logits_baseline_sha256, "expected_logits_baseline_sha256"),
            (expected_logits_tuned_sha256, "expected_logits_tuned_sha256"),
        ):
            _require_hex64(exp_val, field)
        for exp_map, field in (
            (expected_model_digests, "expected_model_digests"),
            (expected_policy_digests, "expected_policy_digests"),
        ):
            if not isinstance(exp_map, Mapping) or set(exp_map.keys()) != {"baseline", "tuned"}:
                raise ValueError(f"Missing independent anchor {field} for baseline and tuned.")
            for role in ("baseline", "tuned"):
                _require_hex64(exp_map[role], f"{field}.{role}")

    for exp_val, rec_key in (
        (expected_freeze_sha256, "freeze_sha256"),
        (expected_split_manifest_sha256, "split_manifest_sha256"),
        (expected_paired_ids_sha256, "paired_ids_sha256"),
        (expected_labels_sha256, "labels_sha256"),
        (expected_logits_baseline_sha256, "logits_baseline_sha256"),
        (expected_logits_tuned_sha256, "logits_tuned_sha256"),
    ):
        if exp_val is not None and receipt[rec_key] != exp_val:
            raise ValueError(f"Sealed-test receipt {rec_key} mismatch.")

    for key, exp in (
        ("model_digests", expected_model_digests),
        ("policy_digests", expected_policy_digests),
    ):
        got = receipt.get(key)
        if not isinstance(got, Mapping) or set(got.keys()) != {"baseline", "tuned"}:
            raise ValueError(f"Sealed-test receipt missing exact {key} for baseline and tuned.")
        for role in ("baseline", "tuned"):
            _require_hex64(got[role], f"Sealed-test receipt {key}.{role}")
        if exp is not None and dict(got) != dict(exp):
            raise ValueError(f"Sealed-test receipt {key} mismatch.")
    return dict(receipt)
