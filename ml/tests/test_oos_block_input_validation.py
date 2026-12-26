"""Regression tests: build_eval_summary_oos_block validates probe_info/threshold_sweep (Issue #5)."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from jsonschema import Draft202012Validator

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.src.oos_bakeoff import (  # noqa: E402
    REQUIRED_DETECTORS,
    build_eval_summary_oos_block,
    run_oos_bakeoff,
)

GOOD_PROBE: dict[str, Any] = {
    "n": 50,
    "split": {"probe_calib": 25, "probe_eval": 25},
    "sources": ["synthetic_fixture"],
    "subtypes": ["far_oos"],
    "synthetic": True,
}
GOOD_SWEEP: list[dict[str, Any]] = [
    {"quantile": 0.95, "threshold": -2.0, "id_flag_rate": 0.05, "oos_recall": 0.8, "selected": True}
]


@pytest.fixture(scope="module")
def bakeoff() -> dict[str, Any]:
    rng = np.random.default_rng(11)
    z_id = rng.normal(0.0, 1.0, size=(30, 5))
    z_id[:, 0] += 5.0
    z_oos = rng.normal(0.0, 0.3, size=(20, 5))
    return run_oos_bakeoff(
        id_logits=z_id,
        oos_logits=z_oos,
        operating_thresholds={name: 0.0 for name in REQUIRED_DETECTORS},
        evaluation_split_name="val_synthetic_fixture",
    )


def _build(bakeoff: dict[str, Any], probe: Any, sweep: Any) -> dict[str, Any]:
    return build_eval_summary_oos_block(
        bakeoff=bakeoff,
        probe_info=probe,
        threshold_sweep=sweep,
        operating_threshold=-2.0,
        operating_quantile=0.95,
    )


def test_valid_inputs_emit_schema_valid_block(bakeoff: dict[str, Any]) -> None:
    block = _build(bakeoff, GOOD_PROBE, GOOD_SWEEP)
    schema = json.loads(
        (ROOT / "contracts/schemas/eval_summary.schema.json").read_text(encoding="utf-8")
    )
    Draft202012Validator({"$defs": schema["$defs"], **schema["$defs"]["OosBlock"]}).validate(block)
    assert block["probe"] == GOOD_PROBE
    assert block["threshold_sweep"] == GOOD_SWEEP


def _probe_with(**changes: Any) -> dict[str, Any]:
    probe = copy.deepcopy(GOOD_PROBE)
    for key, val in changes.items():
        if val is ...:
            probe.pop(key)
        else:
            probe[key] = val
    return probe


@pytest.mark.parametrize(
    "probe",
    [
        None,
        [],
        _probe_with(n=...),
        _probe_with(split=...),
        _probe_with(sources=...),
        _probe_with(n=-1),
        _probe_with(n=True),
        _probe_with(n=1.5),
        _probe_with(split={"probe_calib": 1}),
        _probe_with(split={"probe_calib": 1, "probe_eval": 1, "test": 1}),
        _probe_with(split={"probe_calib": -1, "probe_eval": 1}),
        _probe_with(sources=[]),
        _probe_with(sources="synthetic_fixture"),
        _probe_with(sources=[1]),
        _probe_with(subtypes=[None]),
        _probe_with(synthetic="yes"),
        _probe_with(raw_text="leak"),
    ],
)
def test_bad_probe_info_rejected(bakeoff: dict[str, Any], probe: Any) -> None:
    with pytest.raises(ValueError, match="probe_info"):
        _build(bakeoff, probe, GOOD_SWEEP)


def _sweep_with(**changes: Any) -> list[dict[str, Any]]:
    pt = copy.deepcopy(GOOD_SWEEP[0])
    for key, val in changes.items():
        if val is ...:
            pt.pop(key)
        else:
            pt[key] = val
    return [pt]


@pytest.mark.parametrize(
    "sweep",
    [
        [],
        None,
        "sweep",
        {"quantile": 0.95},
        [None],
        _sweep_with(quantile=...),
        _sweep_with(threshold=...),
        _sweep_with(id_flag_rate=...),
        _sweep_with(oos_recall=...),
        _sweep_with(quantile=1.5),
        _sweep_with(id_flag_rate=-0.1),
        _sweep_with(oos_recall=float("nan")),
        _sweep_with(threshold=float("inf")),
        _sweep_with(threshold=True),
        _sweep_with(selected="true"),
        _sweep_with(extra_key=1),
    ],
)
def test_bad_threshold_sweep_rejected(bakeoff: dict[str, Any], sweep: Any) -> None:
    with pytest.raises(ValueError, match="threshold_sweep"):
        _build(bakeoff, GOOD_PROBE, sweep)
