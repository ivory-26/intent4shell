"""Synthetic regression tests for hardened OOS signal bake-off invariants (Phase 5A.3)."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
from jsonschema import Draft202012Validator

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.src.contracts_io import sha256_json  # noqa: E402
from ml.src.oos_bakeoff import (  # noqa: E402
    build_eval_summary_oos_block,
    compute_oos_signal_scores,
    evaluate_detector,
    run_authorized_probe_eval_bakeoff,
    run_oos_bakeoff,
)


def _dummy_thresholds() -> dict[str, float]:
    return {
        "energy_raw_t1": -2.0,
        "neg_max_logit": -2.0,
        "neg_msp": -0.5,
        "entropy_norm": 0.5,
        "neg_margin": -0.2,
    }


def test_perfect_reversed_identical_and_tied_scores() -> None:
    id_s = np.array([0.0, 0.1, 0.2, 0.3], dtype=np.float64)
    oos_s = np.array([1.0, 1.1, 1.2, 1.3], dtype=np.float64)
    perf = evaluate_detector(id_s, oos_s, operating_threshold=0.5)
    assert perf["auroc"] == pytest.approx(1.0)
    assert perf["fpr_at_95_tpr_oos_positive"] == pytest.approx(0.0)
    assert perf["tpr_at_1_fpr_oos_positive"] == pytest.approx(1.0)
    assert perf["id_flag_rate"] == pytest.approx(0.0)
    assert perf["oos_recall_at_threshold"] == pytest.approx(1.0)

    rev = evaluate_detector(oos_s, id_s, operating_threshold=0.5)
    assert rev["auroc"] == pytest.approx(0.0)
    assert rev["fpr_at_95_tpr_oos_positive"] == pytest.approx(1.0)
    assert rev["id_flag_rate"] == pytest.approx(1.0)
    assert rev["oos_recall_at_threshold"] == pytest.approx(0.0)

    same = evaluate_detector(np.full(5, 0.5), np.full(5, 0.5), operating_threshold=0.5)
    assert same["auroc"] == pytest.approx(0.5)
    # Strict '>' leaves exact threshold ties unflagged.
    assert same["id_flag_rate"] == pytest.approx(0.0)
    assert same["oos_recall_at_threshold"] == pytest.approx(0.0)


def test_extreme_logits_numerical_stability_and_determinism() -> None:
    z = np.array([[1e6, -1e6, -1e6], [-1e6, -1e6, -1e6], [0.0, 0.0, 0.0]], dtype=np.float64)
    s1 = compute_oos_signal_scores(z, temperature=0.4)
    s2 = compute_oos_signal_scores(z, temperature=0.4)
    for k in s1:
        assert np.all(np.isfinite(s1[k]))
        np.testing.assert_array_equal(s1[k], s2[k])
    # Energy uses raw T=1 regardless of probability temperature.
    s_t2 = compute_oos_signal_scores(z, temperature=2.0)
    np.testing.assert_array_equal(s1["energy_raw_t1"], s_t2["energy_raw_t1"])


def test_empty_groups_return_none_never_zero_substitution() -> None:
    empty_id = evaluate_detector(np.array([]), np.array([1.0, 2.0]), operating_threshold=0.5)
    assert empty_id["auroc"] is None
    assert empty_id["id_flag_rate"] is None
    assert empty_id["oos_recall_at_threshold"] == pytest.approx(1.0)

    empty_oos = evaluate_detector(np.array([0.0, 0.2]), np.array([]), operating_threshold=0.5)
    assert empty_oos["auroc"] is None
    assert empty_oos["oos_recall_at_threshold"] is None
    assert empty_oos["id_flag_rate"] == pytest.approx(0.0)


def test_id_class_order_split_and_malformed_guards() -> None:
    z_id = np.array([[5.0, 0.0, 0.0], [4.0, 0.5, 0.0]], dtype=np.float64)
    z_oos = np.array([[0.1, 0.1, 0.1], [0.2, 0.1, 0.0]], dtype=np.float64)
    thrs = _dummy_thresholds()

    # Premature probe_eval blocked by default.
    with pytest.raises(PermissionError, match="probe_eval"):
        run_oos_bakeoff(
            id_logits=z_id,
            oos_logits=z_oos,
            operating_thresholds=thrs,
            evaluation_split_name="probe_eval",
        )

    # Bad split rejected.
    with pytest.raises(ValueError, match="evaluation_split_name"):
        run_oos_bakeoff(
            id_logits=z_id,
            oos_logits=z_oos,
            operating_thresholds=thrs,
            evaluation_split_name="test",
        )

    # Class count mismatch rejected.
    with pytest.raises(ValueError, match="Class dimension mismatch"):
        run_oos_bakeoff(
            id_logits=z_id,
            oos_logits=z_oos[:, :2],
            operating_thresholds=thrs,
            evaluation_split_name="val_synthetic_fixture",
        )

    # Expected num classes enforced.
    with pytest.raises(ValueError, match="Expected 77 classes"):
        run_oos_bakeoff(
            id_logits=z_id,
            oos_logits=z_oos,
            operating_thresholds=thrs,
            evaluation_split_name="val_synthetic_fixture",
            expected_num_classes=77,
        )

    # Class label order mismatch rejected.
    with pytest.raises(ValueError, match="label order mismatch"):
        run_oos_bakeoff(
            id_logits=z_id,
            oos_logits=z_oos,
            operating_thresholds=thrs,
            evaluation_split_name="val_synthetic_fixture",
            id_label_order=["a", "b", "c"],
            oos_label_order=["a", "c", "b"],
        )

    # Duplicate and overlapping IDs rejected.
    with pytest.raises(ValueError, match="Duplicate ID"):
        run_oos_bakeoff(
            id_logits=z_id,
            oos_logits=z_oos,
            operating_thresholds=thrs,
            evaluation_split_name="val_synthetic_fixture",
            id_row_ids=["i1", "i1"],
            oos_row_ids=["o1", "o2"],
        )
    with pytest.raises(ValueError, match="overlap"):
        run_oos_bakeoff(
            id_logits=z_id,
            oos_logits=z_oos,
            operating_thresholds=thrs,
            evaluation_split_name="val_synthetic_fixture",
            id_row_ids=["i1", "shared"],
            oos_row_ids=["shared", "o2"],
        )
    with pytest.raises(ValueError, match="length"):
        run_oos_bakeoff(
            id_logits=z_id,
            oos_logits=z_oos,
            operating_thresholds=thrs,
            evaluation_split_name="val_synthetic_fixture",
            id_row_ids=["i1"],
            oos_row_ids=["o1", "o2"],
        )

    # Malformed logits & bool/non-finite thresholds rejected.
    with pytest.raises(ValueError, match="Non-finite"):
        compute_oos_signal_scores(np.array([[math.nan, 0.0]]))
    bad_thrs = dict(thrs, energy_raw_t1=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="bool"):
        run_oos_bakeoff(
            id_logits=z_id,
            oos_logits=z_oos,
            operating_thresholds=bad_thrs,
            evaluation_split_name="val_synthetic_fixture",
        )


def test_schema_valid_oos_block_adapter_and_quantile_guard() -> None:
    rng = np.random.default_rng(7)
    z_id = rng.normal(0.0, 1.0, size=(30, 5))
    z_id[:, 0] += 5.0
    z_oos = rng.normal(0.0, 0.3, size=(20, 5))
    bakeoff = run_oos_bakeoff(
        id_logits=z_id,
        oos_logits=z_oos,
        operating_thresholds=_dummy_thresholds(),
        temperature=0.5,
        evaluation_split_name="val_synthetic_fixture",
        id_row_ids=[f"id_{i}" for i in range(30)],
        oos_row_ids=[f"oos_{i}" for i in range(20)],
    )
    assert bakeoff["mahalanobis_run"] is False
    block = build_eval_summary_oos_block(
        bakeoff=bakeoff,
        probe_info={
            "n": 50,
            "split": {"probe_calib": 25, "probe_eval": 25},
            "sources": ["synthetic_fixture"],
            "synthetic": True,
        },
        threshold_sweep=[
            {
                "quantile": 0.95,
                "threshold": -2.0,
                "id_flag_rate": bakeoff["detectors"]["energy_raw_t1"]["id_flag_rate"],
                "oos_recall": bakeoff["detectors"]["energy_raw_t1"]["oos_recall_at_threshold"],
                "selected": True,
            }
        ],
        operating_threshold=-2.0,
        operating_quantile=0.95,
    )
    schema = json.loads(
        (ROOT / "contracts/schemas/eval_summary.schema.json").read_text(encoding="utf-8")
    )
    sub_schema = {"$defs": schema["$defs"], **schema["$defs"]["OosBlock"]}
    Draft202012Validator(sub_schema).validate(block)

    with pytest.raises(ValueError, match="operating_quantile"):
        build_eval_summary_oos_block(
            bakeoff=bakeoff,
            probe_info={
                "n": 50,
                "split": {"probe_calib": 25, "probe_eval": 25},
                "sources": ["synthetic_fixture"],
                "synthetic": True,
            },
            threshold_sweep=[],
            operating_threshold=-2.0,
            operating_quantile=1.0,
        )


def test_authorized_probe_eval_gate_blocks_bypass_and_validates_bindings() -> None:
    rng = np.random.default_rng(13)
    z_id = rng.normal(0.0, 1.0, size=(6, 77))
    z_id[:, 0] += 4.0
    z_oos = rng.normal(0.0, 0.4, size=(4, 77))
    id_ids = [f"banking77:train:{i:05d}" for i in range(6)]
    oos_ids = [f"oos:probe_eval:{i:03d}" for i in range(4)]
    labels77 = [f"intent_{i:02d}" for i in range(77)]
    freeze = "a" * 64
    split_sha = "b" * 64
    probe_sha = "c" * 64
    pol_sha = "d" * 64
    auth = {
        "status": "authorized",
        "purpose": "post_freeze_oos_probe_eval",
        "release_captain": "test-captain",
        "freeze_sha256": freeze,
        "split_manifest_sha256": split_sha,
        "oos_probe_csv_sha256": probe_sha,
        "policy_sha256": pol_sha,
    }
    kwargs = {
        "id_logits": z_id,
        "oos_logits": z_oos,
        "id_row_ids": id_ids,
        "oos_row_ids": oos_ids,
        "expected_id_ids_sha256": sha256_json(id_ids),
        "expected_oos_ids_sha256": sha256_json(oos_ids),
        "id_label_order": labels77,
        "oos_label_order": labels77,
        "expected_label_order": labels77,
        "operating_thresholds": _dummy_thresholds(),
        "threshold_fit_split": "train_fit",
        "temperature": 0.4,
        "authorization": auth,
        "expected_freeze_sha256": freeze,
        "expected_split_manifest_sha256": split_sha,
        "expected_oos_probe_csv_sha256": probe_sha,
        "expected_policy_sha256": pol_sha,
    }

    # Bare boolean allow_heldout_eval=True is no longer sufficient on run_oos_bakeoff.
    with pytest.raises(PermissionError, match="run_authorized_probe_eval_bakeoff"):
        run_oos_bakeoff(
            id_logits=z_id,
            oos_logits=z_oos,
            operating_thresholds=_dummy_thresholds(),
            evaluation_split_name="probe_eval",
            allow_heldout_eval=True,
        )

    # Positive synthetic control passes with full authorization and hash bindings.
    res = run_authorized_probe_eval_bakeoff(**kwargs)
    assert res["split"] == "probe_eval"
    assert res["threshold_fit_split"] == "train_fit"
    assert res["energy_temperature"] == 1.0
    assert res["mahalanobis_run"] is False

    # Negative controls: missing auth, mismatched freeze, probe_eval threshold fit, wrong ID hash, wrong label order.
    with pytest.raises(PermissionError, match="missing"):
        run_authorized_probe_eval_bakeoff(**{**kwargs, "authorization": None})
    with pytest.raises(PermissionError, match="freeze_sha256 mismatch"):
        run_authorized_probe_eval_bakeoff(
            **{**kwargs, "authorization": {**auth, "freeze_sha256": "1" * 64}}
        )
    with pytest.raises(ValueError, match="threshold_fit_split"):
        run_authorized_probe_eval_bakeoff(**{**kwargs, "threshold_fit_split": "probe_eval"})
    for bad_fit_split in ("val", "test", "probe_calib", "event_day_input", "unknown", ""):
        with pytest.raises(ValueError, match="threshold_fit_split"):
            run_authorized_probe_eval_bakeoff(**{**kwargs, "threshold_fit_split": bad_fit_split})
    with pytest.raises(ValueError, match="oos_row_ids canonical SHA-256"):
        run_authorized_probe_eval_bakeoff(**{**kwargs, "expected_oos_ids_sha256": "2" * 64})
    with pytest.raises(ValueError, match="canonical expected_label_order"):
        bad_labels = list(labels77)
        bad_labels[0], bad_labels[1] = bad_labels[1], bad_labels[0]
        run_authorized_probe_eval_bakeoff(
            **{**kwargs, "id_label_order": bad_labels, "oos_label_order": bad_labels}
        )
