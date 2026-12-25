"""Unit and adversarial tests for ml/src/nl_dw_audit.py (Issue #4)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.src.contracts_io import load_json, sha256_bytes  # noqa: E402
from ml.src.nl_dw_audit import (  # noqa: E402
    NLDWAuditError,
    apply_sample_downweights,
    build_noisy_train_audit_report,
    generate_offline_review_html,
    rank_oof_loss_candidates,
    validate_human_answers,
)


def _maps() -> tuple[dict[str, str], dict[str, str], dict[str, str]]:
    lm = load_json(ROOT / "contracts/label_map.json")
    qm = load_json(ROOT / "contracts/queue_map.json")
    return (
        dict(lm["id2label"]),
        dict(qm["intent_to_queue"]),
        {q["id"]: q["risk_tier"] for q in qm["queues"]},
    )


def test_rank_oof_loss_constant_class_and_ceil_91() -> None:
    id2label, itq, q2t = _maps()
    n = 9003
    z = np.zeros((n, 77), dtype=np.float64)
    y = np.arange(n, dtype=np.int64) % 77
    folds = np.arange(n, dtype=np.int64) % 5
    ids = [f"banking77:train:{i:05d}" for i in range(n)]
    # Make one outlier in class 0
    z[0, 1] = 10.0
    res = rank_oof_loss_candidates(
        z,
        y,
        ids,
        folds,
        id2label=id2label,
        intent_to_queue=itq,
        queue_to_tier=q2t,
        top_fraction=0.01,
    )
    assert res["n_selected"] == 91
    assert res["candidates"][0]["sample_id"] == "banking77:train:00000"
    assert res["candidates"][0]["class_z_score"] > 0.0
    # Constant classes (all rows identical loss) have z == 0
    assert res["candidates"][1]["class_z_score"] == 0.0


def test_html_escape_offline_and_answer_validation(tmp_path: Path) -> None:
    id2label, itq, q2t = _maps()
    z = np.array([[0.0, 3.0] + [0.0] * 75, [3.0, 0.0] + [0.0] * 75], dtype=np.float64)
    y = np.array([0, 1], dtype=np.int64)
    ids = ["banking77:train:00001", "banking77:train:00002"]
    folds = np.array([0, 1], dtype=np.int64)
    ranked = rank_oof_loss_candidates(
        z,
        y,
        ids,
        folds,
        id2label=id2label,
        intent_to_queue=itq,
        queue_to_tier=q2t,
        top_fraction=0.03,
    )
    # 1 candidate selected (ceil(0.03*2)=1)
    cands = ranked["candidates"]
    texts = {
        ids[0]: "<script>alert('xss')</script> card lost",
        ids[1]: "normal msg",
    }
    html_path = generate_offline_review_html(
        cands, texts, out_path=tmp_path / "review.html", input_digest="a" * 64
    )
    raw_html = html_path.read_text(encoding="utf-8")
    assert "<script>alert" not in raw_html
    assert "&lt;script&gt;alert" in raw_html
    assert "http://" not in raw_html and "https://" not in raw_html
    assert "<details>" in raw_html

    sid = cands[0]["sample_id"]
    good_ans = {
        "input_digest": "a" * 64,
        "reviewer": "Sahil",
        "date": "2026-12-25",
        "answers": [
            {
                "sample_id": sid,
                "text_sha256": sha256_bytes(texts[sid].encode("utf-8")),
                "decision": "KEEP_HARD",
                "note": "Hard ambiguous phrasing; label is plausible.",
            }
        ],
    }
    validated = validate_human_answers(good_ans, cands, texts, expected_input_digest="a" * 64)
    assert len(validated) == 1

    # Reject wrong digest, blank note, bad decision, duplicate, wrong hash, missing.
    for mut in (
        {**good_ans, "input_digest": "b" * 64},
        {**good_ans, "reviewer": ""},
        {**good_ans, "answers": []},
        {**good_ans, "answers": [{**good_ans["answers"][0], "decision": "AUTO"}]},
        {**good_ans, "answers": [{**good_ans["answers"][0], "note": "  "}]},
        {**good_ans, "answers": [{**good_ans["answers"][0], "text_sha256": "0" * 64}]},
        {**good_ans, "answers": [good_ans["answers"][0], good_ans["answers"][0]]},
    ):
        with pytest.raises(NLDWAuditError):
            validate_human_answers(mut, cands, texts, expected_input_digest="a" * 64)

    # Schema-valid report for audited_no_downweighting.
    cand_with_sha = [{**cands[0], "text_sha256": validated[0]["text_sha256"]}]
    rep = build_noisy_train_audit_report(
        git_sha="0" * 40,
        config_sha256="c" * 64,
        inspected_top_fraction=0.01,
        candidates=cand_with_sha,
        validated_answers=validated,
        schema_path=ROOT / "contracts/schemas/noisy_train_audit.schema.json",
        status="audited_no_downweighting",
        notes="Human audit found zero convincing mislabels.",
    )
    assert rep["status"] == "audited_no_downweighting"
    assert rep["summary"] == {"n_inspected": 1, "n_suspected": 0, "n_downweighted": 0}
    assert rep["downweight_factor_range"] is None

    # downweighted status with zero suspects rejected.
    with pytest.raises(NLDWAuditError, match="at least one"):
        build_noisy_train_audit_report(
            git_sha="0" * 40,
            config_sha256="c" * 64,
            inspected_top_fraction=0.01,
            candidates=cand_with_sha,
            validated_answers=validated,
            schema_path=ROOT / "contracts/schemas/noisy_train_audit.schema.json",
            status="downweighted",
        )


def test_apply_sample_downweights_exact_and_fit_guard() -> None:
    losses = np.array([2.0, 3.0, 4.0], dtype=np.float64)
    ids = ["a", "b", "c"]
    np.testing.assert_allclose(apply_sample_downweights(losses, ids, {}), losses)
    weighted = apply_sample_downweights(losses, ids, {"b": 0.4}, fit_ids={"a", "b", "c"})
    np.testing.assert_allclose(weighted, np.array([2.0, 1.2, 4.0]))

    with pytest.raises(NLDWAuditError, match="outside fold FIT"):
        apply_sample_downweights(losses, ids, {"z": 0.4}, fit_ids={"a", "b", "c"})
    with pytest.raises(NLDWAuditError, match="Invalid downweight"):
        apply_sample_downweights(losses, ids, {"b": 0.0}, fit_ids={"a", "b", "c"})
