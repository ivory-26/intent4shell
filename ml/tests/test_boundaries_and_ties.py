"""CPU boundary, numerical stability, and real production parity-gate tests (Issue #7)."""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.src import export_onnx as ex_onnx  # noqa: E402
from ml.src.contracts_io import load_json  # noqa: E402
from ml.src.eval_metrics import compute_energy_scores, softmax_fp64  # noqa: E402
from ml.src.policy_core import build_queue_lookup, decide_vectorized, extract_signals  # noqa: E402


def test_softmax_and_energy_stable_for_extreme_logits() -> None:
    z = np.full((2, 77), -1000.0, dtype=np.float64)
    z[0, 0] = 1000.0
    z[1, 5] = 1000.0
    p = softmax_fp64(z, temperature=0.05)
    assert np.all(np.isfinite(p))
    np.testing.assert_allclose(np.sum(p, axis=1), [1.0, 1.0], atol=1e-12)
    np.testing.assert_allclose(p[0, 0], 1.0, atol=1e-12)
    np.testing.assert_allclose(p[1, 5], 1.0, atol=1e-12)

    e = compute_energy_scores(z)
    assert np.all(np.isfinite(e))
    np.testing.assert_allclose(e, [-1000.0, -1000.0], atol=1e-6)


def test_energy_threshold_strict_greater_than_boundary() -> None:
    lm = load_json(ROOT / "contracts/label_map.json")
    qm = load_json(ROOT / "contracts/queue_map.json")
    pol = load_json(ROOT / "contracts/routing_policy.json")
    ql = build_queue_lookup(dict(lm["id2label"]), qm)

    low_cls = next(
        int(k)
        for k, v in lm["id2label"].items()
        if qm["queues"][
            next(i for i, q in enumerate(qm["queues"]) if q["id"] == qm["intent_to_queue"][v])
        ]["risk_tier"]
        == "LOW"
    )
    z = np.full((1, 77), -5.0, dtype=np.float64)
    z[0, low_cls] = 10.0
    sig = extract_signals(z, temperature=1.0, queue_lookup=ql)
    exact_e = float(sig["energy_score"][0])

    pol_eq = {
        **pol,
        "oos_guardrail": {**pol["oos_guardrail"], "enabled": True, "energy_threshold": exact_e},
    }
    pol_below = {
        **pol,
        "oos_guardrail": {
            **pol["oos_guardrail"],
            "enabled": True,
            "energy_threshold": exact_e - 1e-6,
        },
    }
    assert int(decide_vectorized(sig, pol_eq)[0]) == 0  # equal -> NOT flagged OOS (strict '>')
    assert int(decide_vectorized(sig, pol_below)[0]) == 2  # strictly greater -> HUMAN_ESCALATE


def test_parity_gate_schema_constants_match_production() -> None:
    schema = load_json(ROOT / "contracts/schemas/active_model.schema.json")
    pg_props = schema["properties"]["parity_gate"]["properties"]
    assert float(pg_props["macro_f1_drop_max"]["const"]) == ex_onnx.MACRO_F1_DROP_MAX == 0.005
    assert float(pg_props["ece_increase_max"]["const"]) == ex_onnx.ECE_INCREASE_MAX == 0.015


def _gate_base_inputs() -> dict[str, Any]:
    lm = load_json(ROOT / "contracts/label_map.json")
    qm = load_json(ROOT / "contracts/queue_map.json")
    pol = load_json(ROOT / "contracts/routing_policy.json")
    ql = build_queue_lookup(dict(lm["id2label"]), qm)
    zf = np.zeros((4, 77), dtype=np.float64)
    zf[:, 0] = 5.0
    zi = zf.copy()
    zi[:, 1] = 0.2
    y = np.zeros(4, dtype=np.int64)
    return {
        "fp32_logits": zf,
        "int8_logits": zi,
        "labels": y,
        "queue_lookup": ql,
        "policy_fp32": pol,
        "temp_fp32": 1.0,
    }


def _patch_gate_metrics(
    monkeypatch: pytest.MonkeyPatch,
    *,
    f1_fp32: float,
    f1_int8: float,
    ece_fp32: float,
    ece_int8: float,
) -> None:
    """Isolate metric-producing deps ONLY; never monkeypatch evaluate_int8_parity_gate itself."""
    f1_vals = iter([f1_fp32, f1_int8])
    ece_vals = iter([ece_fp32, ece_int8])
    monkeypatch.setattr(ex_onnx, "f1_score", lambda *_a, **_kw: next(f1_vals))
    monkeypatch.setattr(ex_onnx, "compute_ece_equal_width", lambda *_a, **_kw: next(ece_vals))


@pytest.mark.parametrize(
    "case_id,f1_fp32,f1_int8,ece_fp32,ece_int8,exp_passed,exp_runtime,exp_reason",
    [
        # 1. Macro-F1 drop exactly 0.005 (exact IEEE-754 subtraction: 0.005 - 0.0 == 0.005)
        ("f1_exact_limit", 0.005, 0.0, 0.0, 0.0, True, "onnx_int8", None),
        # 2. Macro-F1 drop immediately above 0.005
        (
            "f1_just_above",
            math.nextafter(0.005, 1.0),
            0.0,
            0.0,
            0.0,
            False,
            "onnx_fp32",
            "macro_f1_drop_exceeded",
        ),
        # 3. Macro-F1 drop immediately below 0.005
        ("f1_just_below", math.nextafter(0.005, 0.0), 0.0, 0.0, 0.0, True, "onnx_int8", None),
        # 4. ECE increase exactly 0.015 (exact IEEE-754 subtraction: 0.015 - 0.0 == 0.015)
        ("ece_exact_limit", 0.0, 0.0, 0.0, 0.015, True, "onnx_int8", None),
        # 5. ECE increase immediately above 0.015
        (
            "ece_just_above",
            0.0,
            0.0,
            0.0,
            math.nextafter(0.015, 1.0),
            False,
            "onnx_fp32",
            "ece_increase_exceeded",
        ),
        # 6. ECE increase immediately below 0.015
        ("ece_just_below", 0.0, 0.0, 0.0, math.nextafter(0.015, 0.0), True, "onnx_int8", None),
        # 7. Both thresholds exactly at their limits
        ("both_exact_limits", 0.005, 0.0, 0.0, 0.015, True, "onnx_int8", None),
        # 8. Only Macro-F1 failure
        ("only_f1_fail", 0.006, 0.0, 0.0, 0.0, False, "onnx_fp32", "macro_f1_drop_exceeded"),
        # 9. Only ECE failure
        ("only_ece_fail", 0.0, 0.0, 0.0, 0.016, False, "onnx_fp32", "ece_increase_exceeded"),
        # 10. Both failures
        ("both_fail", 0.006, 0.0, 0.0, 0.016, False, "onnx_fp32", "macro_f1_drop_exceeded"),
        # 11. Improvements in both metrics
        ("both_improve", 0.5, 0.51, 0.05, 0.04, True, "onnx_int8", None),
    ],
)
def test_production_parity_gate_exact_boundaries(
    monkeypatch: pytest.MonkeyPatch,
    case_id: str,
    f1_fp32: float,
    f1_int8: float,
    ece_fp32: float,
    ece_int8: float,
    exp_passed: bool,
    exp_runtime: str,
    exp_reason: str | None,
) -> None:
    base = _gate_base_inputs()
    _patch_gate_metrics(
        monkeypatch, f1_fp32=f1_fp32, f1_int8=f1_int8, ece_fp32=ece_fp32, ece_int8=ece_int8
    )
    res = ex_onnx.evaluate_int8_parity_gate(
        **base,
        head_check_result={"passed": True},
        runtime_oof_verified=True,
        temp_int8=1.0,
        policy_int8=base["policy_fp32"],
    )
    assert res["parity_gate"]["passed"] is exp_passed, case_id
    assert res["selected_runtime"] == exp_runtime, case_id
    assert res["fallback_reason"] == exp_reason, case_id


def test_production_parity_gate_invalid_missing_override_and_cal_guards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    base = _gate_base_inputs()

    # 12. Non-finite / invalid inputs
    bad_nan = base["int8_logits"].copy()
    bad_nan[0, 0] = np.nan
    with pytest.raises(ValueError, match="Non-finite"):
        ex_onnx.evaluate_int8_parity_gate(
            **{**base, "int8_logits": bad_nan}, head_check_result={"passed": True}
        )
    with pytest.raises(ValueError, match="shape mismatch"):
        ex_onnx.evaluate_int8_parity_gate(
            **{**base, "labels": np.zeros(2, dtype=np.int64)}, head_check_result={"passed": True}
        )
    with pytest.raises(ValueError, match="temp_fp32"):
        ex_onnx.evaluate_int8_parity_gate(
            **{**base, "temp_fp32": 0.0}, head_check_result={"passed": True}
        )

    # 13. Missing / failed head check -> cannot pass parity or select INT8
    _patch_gate_metrics(monkeypatch, f1_fp32=0.5, f1_int8=0.5, ece_fp32=0.02, ece_int8=0.02)
    r_miss = ex_onnx.evaluate_int8_parity_gate(
        **base,
        head_check_result=None,
        runtime_oof_verified=True,
        temp_int8=1.0,
        policy_int8=base["policy_fp32"],
    )
    assert r_miss["parity_gate"]["passed"] is False
    assert r_miss["selected_runtime"] == "onnx_fp32"
    assert r_miss["fallback_reason"] == "fp32_classifier_head_verification_failed"

    # 14. Failed gate cannot force onnx_int8 even with verified runtime cal
    _patch_gate_metrics(monkeypatch, f1_fp32=0.01, f1_int8=0.0, ece_fp32=0.0, ece_int8=0.0)
    with pytest.raises(ValueError, match="Cannot force onnx_int8"):
        ex_onnx.evaluate_int8_parity_gate(
            **base,
            head_check_result={"passed": True},
            runtime_oof_verified=True,
            temp_int8=1.0,
            policy_int8=base["policy_fp32"],
            runtime_override="onnx_int8",
        )

    # 15. Numerical parity passed with explicit FP32 override
    _patch_gate_metrics(monkeypatch, f1_fp32=0.5, f1_int8=0.5, ece_fp32=0.02, ece_int8=0.02)
    r_ovr = ex_onnx.evaluate_int8_parity_gate(
        **base,
        head_check_result={"passed": True},
        runtime_oof_verified=True,
        temp_int8=1.0,
        policy_int8=base["policy_fp32"],
        runtime_override="onnx_fp32",
        runtime_override_reason="maintainer_approved_fp32_selection",
    )
    assert r_ovr["parity_gate"]["passed"] is True
    assert r_ovr["selected_runtime"] == "onnx_fp32"
    assert r_ovr["fallback_reason"] == "maintainer_approved_fp32_selection"

    # 16. Missing runtime-specific calibration cannot silently authorize INT8
    _patch_gate_metrics(monkeypatch, f1_fp32=0.5, f1_int8=0.5, ece_fp32=0.02, ece_int8=0.02)
    r_nocal = ex_onnx.evaluate_int8_parity_gate(
        **base,
        head_check_result={"passed": True},
        runtime_oof_verified=False,
        temp_int8=1.0,
        policy_int8=base["policy_fp32"],
    )
    assert r_nocal["parity_gate"]["passed"] is True
    assert r_nocal["selected_runtime"] == "onnx_fp32"
    assert r_nocal["fallback_reason"] == "runtime_specific_oof_calibration_unverified"
    _patch_gate_metrics(monkeypatch, f1_fp32=0.5, f1_int8=0.5, ece_fp32=0.02, ece_int8=0.02)
    with pytest.raises(ValueError, match="Cannot force onnx_int8"):
        ex_onnx.evaluate_int8_parity_gate(
            **base,
            head_check_result={"passed": True},
            runtime_oof_verified=False,
            temp_int8=None,
            policy_int8=None,
            runtime_override="onnx_int8",
        )


def test_entropy_norm_bounded_and_finite_on_degenerate_probs() -> None:
    lm = load_json(ROOT / "contracts/label_map.json")
    qm = load_json(ROOT / "contracts/queue_map.json")
    ql = build_queue_lookup(dict(lm["id2label"]), qm)
    z = np.full((1, 77), -500.0, dtype=np.float64)
    z[0, 0] = 500.0
    sig = extract_signals(z, temperature=1.0, queue_lookup=ql)
    h = float(sig["entropy_norm"][0])
    assert math.isfinite(h) and 0.0 <= h <= 1.0
    assert h == pytest.approx(0.0, abs=1e-12)
