"""Regression tests for strict OosBlock validation in report_eval_summary (PR #54 follow-up)."""

from __future__ import annotations

import copy
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.src.contracts_io import load_json  # noqa: E402
from ml.src.policy_core import build_queue_lookup  # noqa: E402
from ml.src.report_ablation import ReportValidationError  # noqa: E402
from ml.src.report_eval_summary import _validate_oos_block, build_eval_summary  # noqa: E402

SCHEMA_PATH = ROOT / "contracts/schemas/eval_summary.schema.json"


def _valid_oos_block() -> dict[str, Any]:
    return {
        "probe": {
            "n": 220,
            "split": {"probe_calib": 110, "probe_eval": 110},
            "sources": ["synthetic_authored_draft"],
            "subtypes": ["near_branch", "far_unrelated"],
            "synthetic": True,
        },
        "detector_bakeoff": [
            {
                "signal": sig,
                "auroc": 0.85,
                "fpr_at_95_tpr": 0.25,
                "tpr_at_1_fpr": 0.40,
                "recall_at_operating_threshold": 0.55,
                "id_flag_rate": 0.05,
                "orientation": "higher_is_oos",
            }
            for sig in ("energy", "max_logit", "msp", "entropy", "margin")
        ],
        "threshold_sweep": [
            {
                "quantile": 0.95,
                "threshold": -4.2,
                "id_flag_rate": 0.05,
                "oos_recall": 0.55,
                "selected": True,
            }
        ],
        "operating_threshold": -4.2,
        "operating_quantile": 0.95,
        "direction_note": "synthetic fixture",
    }


def test_oos_block_valid_fixture_passes() -> None:
    _validate_oos_block(_valid_oos_block(), SCHEMA_PATH)


@pytest.mark.parametrize("missing_key", ("probe", "detector_bakeoff", "threshold_sweep"))
def test_oos_block_rejects_missing_required_keys(missing_key: str) -> None:
    bad = _valid_oos_block()
    bad.pop(missing_key)
    with pytest.raises(ReportValidationError, match="OosBlock schema error"):
        _validate_oos_block(bad, SCHEMA_PATH)


def test_oos_block_rejects_missing_nested_and_extra_fields() -> None:
    no_split = _valid_oos_block()
    no_split["probe"].pop("split")
    with pytest.raises(ReportValidationError, match="OosBlock schema error"):
        _validate_oos_block(no_split, SCHEMA_PATH)

    extra_root = _valid_oos_block()
    extra_root["unexpected_field"] = 1
    with pytest.raises(ReportValidationError, match="OosBlock schema error"):
        _validate_oos_block(extra_root, SCHEMA_PATH)

    extra_probe = _valid_oos_block()
    extra_probe["probe"]["extra_probe_key"] = True
    with pytest.raises(ReportValidationError, match="OosBlock schema error"):
        _validate_oos_block(extra_probe, SCHEMA_PATH)

    extra_sweep = _valid_oos_block()
    extra_sweep["threshold_sweep"][0]["bogus"] = 0.1
    with pytest.raises(ReportValidationError, match="OosBlock schema error"):
        _validate_oos_block(extra_sweep, SCHEMA_PATH)


@pytest.mark.parametrize("bad_num", (float("nan"), float("inf"), float("-inf")))
def test_oos_block_rejects_non_finite_numbers(bad_num: float) -> None:
    bad = _valid_oos_block()
    bad["threshold_sweep"][0]["threshold"] = bad_num
    with pytest.raises(ReportValidationError, match="Non-finite"):
        _validate_oos_block(bad, SCHEMA_PATH)

    bad_det = _valid_oos_block()
    bad_det["detector_bakeoff"][0]["auroc"] = bad_num
    with pytest.raises(ReportValidationError, match="Non-finite"):
        _validate_oos_block(bad_det, SCHEMA_PATH)


@pytest.mark.parametrize(
    "bad_row",
    [
        {"quantile": 1.5, "threshold": -1.0, "id_flag_rate": 0.1, "oos_recall": 0.2},
        {"quantile": 0.95, "threshold": -1.0, "id_flag_rate": -0.01, "oos_recall": 0.2},
        {"quantile": 0.95, "threshold": -1.0, "id_flag_rate": 0.1, "oos_recall": 1.2},
        {"quantile": 0.95, "id_flag_rate": 0.1, "oos_recall": 0.2},
    ],
)
def test_oos_block_rejects_invalid_threshold_sweep_rows(bad_row: dict[str, Any]) -> None:
    bad = copy.deepcopy(_valid_oos_block())
    bad["threshold_sweep"] = [bad_row]
    with pytest.raises(ReportValidationError, match="OosBlock schema error"):
        _validate_oos_block(bad, SCHEMA_PATH)


def test_build_eval_summary_rejects_invalid_provenance_and_bad_oos() -> None:
    lm = load_json(ROOT / "contracts/label_map.json")
    qm = load_json(ROOT / "contracts/queue_map.json")
    ql = build_queue_lookup(dict(lm["id2label"]), qm)
    pol = load_json(ROOT / "contracts/routing_policy.json")
    z = np.zeros((4, 77), dtype=np.float64)
    z[np.arange(4), np.arange(4)] = 5.0
    common = {
        "logits_baseline": z,
        "logits_tuned": z,
        "labels": np.arange(4, dtype=np.int64),
        "ids": [f"synth:{i}" for i in range(4)],
        "id2label": dict(lm["id2label"]),
        "queue_lookup": ql,
        "policy_baseline": pol,
        "policy_tuned": pol,
        "policy_report_block": {"baseline": {}, "tuned": {}},
        "slices": [],
        "pre_registered_targets": [{"metric": "x", "target": "y", "passed": False}],
        "split_roles": {"test": "sealed"},
        "split_meta": {"name": "val", "role": "synth", "source": "synth"},
        "generated_at": "2026-12-26T00:00:00Z",
        "git_sha": "0" * 40,
        "config_sha256": "a" * 64,
        "seed": 42,
        "test_eval_count": 0,
        "schema_path": SCHEMA_PATH,
        "n_resamples": 10,
    }
    with pytest.raises(ReportValidationError, match="Invalid provenance"):
        build_eval_summary(**common, oos_block=_valid_oos_block(), provenance="fabricated")
    bad_oos = _valid_oos_block()
    bad_oos["probe"]["sources"] = []
    with pytest.raises(ReportValidationError, match="OosBlock schema error"):
        build_eval_summary(**common, oos_block=bad_oos, provenance="illustrative")
