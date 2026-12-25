"""Red-to-green regression tests reproducing independent review findings on Issue #5."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest
from jsonschema import Draft202012Validator

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.src.contracts_io import load_json  # noqa: E402
from ml.src.error_analysis import build_error_taxonomy  # noqa: E402
from ml.src.oos_bakeoff import (  # noqa: E402
    build_eval_summary_oos_block,
    evaluate_detector,
    run_oos_bakeoff,
)


def _label_index() -> tuple[dict[str, str], dict[str, int], dict]:
    lm = load_json(ROOT / "contracts/label_map.json")
    qm = load_json(ROOT / "contracts/queue_map.json")
    return dict(lm["id2label"]), {v: int(k) for k, v in lm["id2label"].items()}, qm


def test_cross_queue_conflict_uses_top1_vs_top2_not_truth() -> None:
    """Reproduces A1 (same pred queue, wrong truth) and A2 (diff pred queues, correct truth)."""
    id2label, l2i, qm = _label_index()
    z = np.full((2, 77), -10.0, dtype=np.float64)
    # A1: truth=age_limit, top1=activate_my_card, top2=card_about_to_expire (SAME pred queue!)
    z[0, l2i["activate_my_card"]] = 5.0
    z[0, l2i["card_about_to_expire"]] = 4.95
    # A2: truth=card_about_to_expire, top1=activate_my_card, top2=age_limit (DIFF pred queues!)
    z[1, l2i["activate_my_card"]] = 5.0
    z[1, l2i["age_limit"]] = 4.95

    y = np.array([l2i["age_limit"], l2i["card_about_to_expire"]], dtype=np.int64)
    ids = ["banking77:train:00001", "banking77:train:00002"]
    actions = np.array([0, 2], dtype=np.int8)
    texts = {ids[0]: "normal banking question one", ids[1]: "normal banking question two"}

    doc = build_error_taxonomy(
        raw_logits=z,
        labels=y,
        ids=ids,
        outer_actions=actions,
        temperature=1.0,
        energy_threshold=100.0,
        conflict_margin_cap=0.10,
        id2label=id2label,
        queue_map=qm,
        schema_path=ROOT / "contracts/schemas/error_taxonomy.schema.json",
        git_sha="0" * 40,
        config_sha256="a" * 64,
        policy_sha256="b" * 64,
        texts_by_id=texts,
        provenance="illustrative",
    )
    by_id = {r["sample_id"]: r for r in doc["records"]}
    # A1: top1 & top2 share queue -> cross_queue_conflict MUST be False despite wrong queue!
    assert by_id[ids[0]]["cross_queue_conflict"] is False
    # A2: top1 & top2 cross queues within margin 0.10 -> cross_queue_conflict MUST be True!
    assert by_id[ids[1]]["cross_queue_conflict"] is True

    # Non-default cap: margin ~ 0.0125 -> cap 0.01 must give False!
    doc_tight = build_error_taxonomy(
        raw_logits=z,
        labels=y,
        ids=ids,
        outer_actions=actions,
        temperature=1.0,
        energy_threshold=100.0,
        conflict_margin_cap=0.01,
        id2label=id2label,
        queue_map=qm,
        schema_path=ROOT / "contracts/schemas/error_taxonomy.schema.json",
        git_sha="0" * 40,
        config_sha256="a" * 64,
        policy_sha256="b" * 64,
        texts_by_id=texts,
        provenance="illustrative",
    )
    by_id_tight = {r["sample_id"]: r for r in doc_tight["records"]}
    assert by_id_tight[ids[1]]["cross_queue_conflict"] is False


def test_word_count_alone_never_classifies_truncation() -> None:
    """A 45-word text without verified untruncated token overflow MUST NOT be long_truncated_input."""
    id2label, _l2i, qm = _label_index()
    z = np.full((1, 77), -2.0, dtype=np.float64)
    z[0, 1] = 3.0
    ids = ["banking77:train:00001"]
    texts = {ids[0]: " ".join(["word"] * 45)}
    doc = build_error_taxonomy(
        raw_logits=z,
        labels=np.array([0], dtype=np.int64),
        ids=ids,
        outer_actions=np.array([0], dtype=np.int8),
        temperature=1.0,
        energy_threshold=100.0,
        id2label=id2label,
        queue_map=qm,
        schema_path=ROOT / "contracts/schemas/error_taxonomy.schema.json",
        git_sha="0" * 40,
        config_sha256="a" * 64,
        policy_sha256="b" * 64,
        texts_by_id=texts,
        provenance="illustrative",
    )
    assert doc["records"][0]["failure_family"] != "long_truncated_input"

    # With explicit proven truncation (> max_length=128), MUST classify long_truncated_input!
    doc_tr = build_error_taxonomy(
        raw_logits=z,
        labels=np.array([0], dtype=np.int64),
        ids=ids,
        outer_actions=np.array([0], dtype=np.int8),
        temperature=1.0,
        energy_threshold=100.0,
        id2label=id2label,
        queue_map=qm,
        schema_path=ROOT / "contracts/schemas/error_taxonomy.schema.json",
        git_sha="0" * 40,
        config_sha256="a" * 64,
        policy_sha256="b" * 64,
        texts_by_id=texts,
        token_counts_by_id={ids[0]: 140},
        max_token_length=128,
        provenance="illustrative",
    )
    assert doc_tr["records"][0]["failure_family"] == "long_truncated_input"


def test_measured_taxonomy_requires_text_hashes_and_rejects_toy_ids() -> None:
    id2label, _l2i, qm = _label_index()
    z = np.full((2, 77), -2.0, dtype=np.float64)
    z[:, 1] = 3.0
    with pytest.raises(ValueError, match="9,003 rows"):
        build_error_taxonomy(
            raw_logits=z,
            labels=np.array([0, 0], dtype=np.int64),
            ids=["toy_1", "toy_2"],
            outer_actions=np.array([0, 0], dtype=np.int8),
            temperature=1.0,
            energy_threshold=100.0,
            id2label=id2label,
            queue_map=qm,
            schema_path=ROOT / "contracts/schemas/error_taxonomy.schema.json",
            git_sha="0" * 40,
            config_sha256="a" * 64,
            policy_sha256="b" * 64,
            provenance="measured",
        )


def test_oos_bakeoff_rejects_nonfinite_threshold_and_bad_splits() -> None:
    with pytest.raises(ValueError, match="finite"):
        evaluate_detector(
            np.array([-2.0, -1.0]), np.array([1.0, 2.0]), operating_threshold=math.nan
        )
    with pytest.raises(ValueError, match="finite"):
        evaluate_detector(
            np.array([-2.0, -1.0]), np.array([1.0, 2.0]), operating_threshold=math.inf
        )
    z = np.array([[5.0, 0.0], [4.0, 0.1]])
    thrs = {
        k: 0.0 for k in ("energy_raw_t1", "neg_max_logit", "neg_msp", "entropy_norm", "neg_margin")
    }
    for bad_split in ("", "Probe_Eval", "unknown_split", "probe_eval "):
        with pytest.raises((ValueError, PermissionError)):
            run_oos_bakeoff(
                id_logits=z,
                oos_logits=z,
                operating_thresholds=thrs,
                evaluation_split_name=bad_split,
            )


def test_oos_block_adapter_validates_against_eval_summary_schema() -> None:
    z_id = np.array([[5.0, -1.0, -1.0], [4.0, -0.5, -1.0], [3.5, 0.0, -1.0]])
    z_oos = np.array([[0.1, 0.0, -0.1], [0.0, 0.0, 0.0], [-0.1, 0.1, 0.0]])
    thrs = {
        k: 0.0 for k in ("energy_raw_t1", "neg_max_logit", "neg_msp", "entropy_norm", "neg_margin")
    }
    bakeoff = run_oos_bakeoff(
        id_logits=z_id,
        oos_logits=z_oos,
        operating_thresholds=thrs,
        evaluation_split_name="probe_calib",
    )
    block = build_eval_summary_oos_block(
        bakeoff=bakeoff,
        probe_info={
            "n": 6,
            "split": {"probe_calib": 3, "probe_eval": 3},
            "sources": ["synthetic_illustrative_fixture"],
            "synthetic": True,
        },
        threshold_sweep=[
            {"quantile": 0.90, "threshold": -2.0, "id_flag_rate": 0.10, "oos_recall": 0.90},
            {
                "quantile": 0.95,
                "threshold": -1.0,
                "id_flag_rate": 0.05,
                "oos_recall": 0.80,
                "selected": True,
            },
        ],
        operating_threshold=-1.0,
        operating_quantile=0.95,
    )
    schema = load_json(ROOT / "contracts/schemas/eval_summary.schema.json")
    sub_schema = {
        "$schema": schema.get("$schema", "https://json-schema.org/draft/2020-12/schema"),
        "$defs": schema["$defs"],
        **schema["$defs"]["OosBlock"],
    }
    errors = list(Draft202012Validator(sub_schema).iter_errors(block))
    assert not errors, f"OosBlock schema errors: {errors}"
