"""Unit and integrity tests for Issue #5 (error_analysis, oos_bakeoff, stress CSV, probe provenance)."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.src.contracts_io import load_json, sha256_file  # noqa: E402
from ml.src.error_analysis import build_error_taxonomy  # noqa: E402
from ml.src.oos_bakeoff import (  # noqa: E402
    compute_oos_signal_scores,
    evaluate_detector,
    run_oos_bakeoff,
)
from ml.src.oos_probe import load_oos_probe, split_oos_probe  # noqa: E402


def test_oos_bakeoff_perfect_reversed_tied_empty_and_guard() -> None:
    # Perfect separation
    perf = evaluate_detector(
        np.array([-5.0, -4.0, -3.0]), np.array([1.0, 2.0, 3.0]), operating_threshold=-1.0
    )
    assert perf["auroc"] == pytest.approx(1.0)
    assert perf["fpr_at_95_tpr_oos_positive"] == pytest.approx(0.0)
    assert perf["fpr_at_95_tpr_id_positive"] == pytest.approx(0.0)
    assert perf["tpr_at_1_fpr_oos_positive"] == pytest.approx(1.0)
    assert perf["id_flag_rate"] == 0.0
    assert perf["oos_recall_at_threshold"] == 1.0

    # Reversed separation
    rev = evaluate_detector(
        np.array([1.0, 2.0, 3.0]), np.array([-5.0, -4.0, -3.0]), operating_threshold=0.0
    )
    assert rev["auroc"] == pytest.approx(0.0)

    # All-tied scores -> AUROC 0.5, strict > flags zero
    tied = evaluate_detector(np.zeros(5), np.zeros(5), operating_threshold=0.0)
    assert tied["auroc"] == pytest.approx(0.5)
    assert tied["id_flag_rate"] == 0.0 and tied["oos_recall_at_threshold"] == 0.0

    # Empty denominator -> None (never NaN)
    empty = evaluate_detector(np.array([]), np.array([1.0]), operating_threshold=0.0)
    assert empty["auroc"] is None and empty["id_flag_rate"] is None

    # Signal scoring + held-out probe_eval guard
    z_id = np.array([[5.0, 0.0, 0.0], [4.0, 0.1, 0.0]])
    z_oos = np.array([[0.1, 0.0, 0.0], [0.0, 0.0, 0.0]])
    sigs = compute_oos_signal_scores(z_id, temperature=1.0)
    assert set(sigs.keys()) == {
        "energy_raw_t1",
        "neg_max_logit",
        "neg_msp",
        "entropy_norm",
        "neg_margin",
    }
    thrs = {k: 0.0 for k in sigs}
    with pytest.raises(PermissionError, match="probe_eval"):
        run_oos_bakeoff(
            id_logits=z_id,
            oos_logits=z_oos,
            operating_thresholds=thrs,
            evaluation_split_name="probe_eval",
        )
    ok = run_oos_bakeoff(
        id_logits=z_id,
        oos_logits=z_oos,
        operating_thresholds=thrs,
        evaluation_split_name="probe_calib",
    )
    assert ok["mahalanobis_run"] is False and ok["energy_temperature"] == 1.0


def test_error_taxonomy_schema_precedence_and_no_raw_text() -> None:
    lm = load_json(ROOT / "contracts/label_map.json")
    qm = load_json(ROOT / "contracts/queue_map.json")
    id2label = dict(lm["id2label"])
    # Create 6 diverse OOF errors covering short, long, typo, polarity, cross-queue, other.
    n = 12
    z = np.full((n, 77), -2.0, dtype=np.float64)
    y = np.array([0, 51, 41, 21, 51, 14, 0, 1, 2, 3, 4, 5], dtype=np.int64)
    pred = np.array([1, 52, 11, 49, 52, 23, 0, 1, 2, 3, 4, 5], dtype=np.int64)
    for i in range(n):
        z[i, pred[i]] = 3.0
    ids = [f"banking77:train:{i:05d}" for i in range(n)]
    actions = np.array([0, 0, 1, 2, 0, 0, 0, 0, 0, 0, 0, 0], dtype=np.int8)
    texts = {
        ids[0]: "help now",  # short
        ids[1]: " ".join(["word"] * 45),  # long
        ids[2]: "lost crd pls help urgently at the station today",  # slang/typo
        ids[3]: "my pin is blocked after too many wrong attempts",  # polarity
        ids[4]: "someone used my card without permission yesterday",  # polarity/other
        ids[5]: "card reader failed on terminal this morning",  # polarity
    }
    doc = build_error_taxonomy(
        raw_logits=z,
        labels=y,
        ids=ids,
        outer_actions=actions,
        temperature=1.0,
        energy_threshold=-2.0,
        id2label=id2label,
        queue_map=qm,
        schema_path=ROOT / "contracts/schemas/error_taxonomy.schema.json",
        git_sha="0" * 40,
        config_sha256="a" * 64,
        policy_sha256="b" * 64,
        texts_by_id=texts,
        token_counts_by_id={ids[1]: 140},
        max_token_length=128,
        provenance="illustrative",
    )
    assert doc["contract_version"] == "1.1.0"
    assert len(doc["records"]) == 6
    assert all(r["text_preview"] is None for r in doc["records"])
    assert "short_underspecified_input" in doc["family_counts"]
    assert "long_truncated_input" in doc["family_counts"]
    assert "informal_language_typo_failure" in doc["family_counts"]


def test_messages_stress_csv_and_frozen_oos_probe_provenance() -> None:
    valid_labels = set(load_json(ROOT / "contracts/label_map.json")["id2label"].values())
    stress_path = ROOT / "ml/probes/messages_stress.csv"
    with stress_path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 300
    assert len({r["id"] for r in rows}) == 300
    assert len({" ".join(r["text"].lower().split()) for r in rows}) == 300
    forbidden_namespaces = ("banking77:train:", "banking77:test:")
    for r in rows:
        assert not r["id"].startswith(forbidden_namespaces), f"Stress ID collides: {r['id']}"
        assert r["source"] in {"synthetic_draft_base", "synthetic_draft_variant"}
        if r["label"] != "":
            assert r["label"] in valid_labels

    # Verify frozen Issue #3 oos_probe.csv via load_oos_probe, hash, namespaces & 110/110 split (NO text printed, NO scoring!)
    probe_path = ROOT / "ml/probes/oos_probe.csv"
    assert (
        sha256_file(probe_path)
        == "24405fccd01b6b977f658c56d6d7576f2f156076689240d01d003753867ea7b1"
    )
    p_rows = load_oos_probe(probe_path)
    assert len(p_rows) == 220
    for r in p_rows:
        assert not r["id"].startswith(forbidden_namespaces), f"Probe ID collides: {r['id']}"
    calib, eval_part, meta = split_oos_probe(p_rows)
    assert len(calib) == 110 and len(eval_part) == 110
    assert (
        meta["calib_ids_sha256"]
        == "4885ea02ea629622903e76cb2158b76c692e2dee6e7dc21a59d8dc7a2b8900e6"
    )
    assert (
        meta["eval_ids_sha256"]
        == "444a33584f5db6870c2cf41c450509b0084c5c2f888baf9ea4fe4ad2cb4d9c32"
    )
    assert not ({r["id"] for r in calib} & {r["id"] for r in eval_part})
