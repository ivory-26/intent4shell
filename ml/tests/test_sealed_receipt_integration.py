"""End-to-end synthetic integration test: sealed_test_guard receipt -> report_eval_summary."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
ML_SRC = ROOT / "ml" / "src"
if str(ML_SRC) not in sys.path:
    sys.path.insert(0, str(ML_SRC))

import eval_bootstrap as eb_mod  # noqa: E402
import report_eval_summary as res_mod  # noqa: E402
import sealed_test_guard as stg_mod  # noqa: E402
from contracts_io import load_json  # noqa: E402
from policy_core import build_queue_lookup  # noqa: E402


class _FakeSharedBackend:
    def __init__(self) -> None:
        self.events: list[str] = []
        self.reserved: set[str] = set()

    def reserve_once(self, freeze_sha256: str, metadata: Any) -> None:
        if freeze_sha256 in self.reserved:
            raise stg_mod.SealedTestGuardError("already reserved")
        self.reserved.add(freeze_sha256)
        self.events.append("reserve_once")

    def mark_completed(self, freeze_sha256: str, receipt: Any) -> None:
        self.events.append("mark_completed")

    def mark_failed(self, freeze_sha256: str, error_type: str) -> None:
        self.events.append(f"mark_failed:{error_type}")


def _make_synth_inputs() -> dict[str, Any]:
    lm = load_json(ROOT / "contracts/label_map.json")
    qm = load_json(ROOT / "contracts/queue_map.json")
    id2label = dict(lm["id2label"])
    qlookup = build_queue_lookup(id2label, qm)
    pol_b = load_json(ROOT / "contracts/routing_policy.json")
    pol_b["provenance"] = "measured"
    pol_b["model_version"] = "baseline-synth"
    pol_b["calibration"]["temperature"] = 1.0
    pol_b["oos_guardrail"]["energy_threshold"] = -2.0
    pol_t = load_json(ROOT / "contracts/routing_policy.json")
    pol_t["provenance"] = "measured"
    pol_t["model_version"] = "tuned-synth"
    pol_t["calibration"]["temperature"] = 1.0
    pol_t["oos_guardrail"]["energy_threshold"] = -2.0

    rng = np.random.default_rng(123)
    n = 10
    ids = [f"synth-test:{i}" for i in range(n)]
    y = np.arange(n, dtype=np.int64) % 77
    zb = rng.normal(size=(n, 77)).astype(np.float64)
    zt = zb.copy()
    zt[np.arange(n), y] += 1.2

    freeze_sha = "f" * 64
    split_sha = "1" * 64
    model_digests = {"baseline": "a" * 64, "tuned": "b" * 64}
    policy_digests = {"baseline": "c" * 64, "tuned": "d" * 64}
    auth = {
        "status": "authorized",
        "purpose": "single_post_freeze_test_pass",
        "release_captain": "captain-synth",
        "freeze_sha256": freeze_sha,
        "split_manifest_sha256": split_sha,
        "models": ["baseline", "tuned"],
        "shared_authority_confirmed": True,
        "model_digests": model_digests,
        "policy_digests": policy_digests,
    }
    raw_results = {
        "split": "test",
        "split_manifest_sha256": split_sha,
        "freeze_sha256": freeze_sha,
        "models": {"baseline": {}, "tuned": {}},
        "model_digests": model_digests,
        "policy_digests": policy_digests,
        "ids": ids,
        "labels": y.tolist(),
        "logits_baseline": zb.tolist(),
        "logits_tuned": zt.tolist(),
    }
    return {
        "id2label": id2label,
        "qlookup": qlookup,
        "pol_b": pol_b,
        "pol_t": pol_t,
        "ids": ids,
        "y": y,
        "zb": zb,
        "zt": zt,
        "freeze_sha": freeze_sha,
        "split_sha": split_sha,
        "model_digests": model_digests,
        "policy_digests": policy_digests,
        "auth": auth,
        "raw_results": raw_results,
    }


def _build_report_from_saved(
    saved: Any,
    *,
    receipt: Any,
    results_path: Path,
    fx: dict[str, Any],
) -> dict[str, Any]:
    pblk = {
        k: {
            "policy_version": f"{k}-synth",
            "thresholds": fx["pol_t"]["tier_thresholds"],
            "energy_threshold": -2.0,
            "energy_threshold_quantile": 0.95,
            "cross_queue": {
                "enabled": True,
                "max_margin": 0.1,
                "escalate_if_either_queue_high_risk": True,
            },
            "nested_cv_stability": {
                "n_folds": 5,
                "seed": 42,
                "threshold_intervals": [
                    {"tier": "HIGH", "field": "auto_min_p1", "ci_low": 0.4, "ci_high": 0.4}
                ],
            },
            "bayes_diagnostic": {"agreement_rate": 1.0, "n_compared": 10, "note": "synthetic"},
        }
        for k in ("baseline", "tuned")
    }
    oos_b = {
        "probe": {
            "n": 0,
            "split": {"probe_calib": 0, "probe_eval": 0},
            "sources": ["synth"],
            "synthetic": True,
        },
        "detector_bakeoff": [
            {
                "signal": "energy",
                "auroc": 0.5,
                "fpr_at_95_tpr": 0.5,
                "tpr_at_1_fpr": 0.0,
                "recall_at_operating_threshold": 0.0,
                "id_flag_rate": 0.05,
            }
        ],
        "threshold_sweep": [
            {
                "quantile": 0.95,
                "threshold": -2.0,
                "id_flag_rate": 0.05,
                "oos_recall": 0.0,
                "selected": True,
            }
        ],
    }
    roles = {
        r: {"role": r, "allowed_uses": [], "forbidden_uses": []}
        for r in ("val", "train_fit", "test")
    }
    return res_mod.build_eval_summary(
        logits_baseline=np.asarray(saved["logits_baseline"], dtype=np.float64),
        logits_tuned=np.asarray(saved["logits_tuned"], dtype=np.float64),
        labels=np.asarray(saved["labels"], dtype=np.int64),
        ids=saved["ids"],
        id2label=fx["id2label"],
        queue_lookup=fx["qlookup"],
        policy_baseline=fx["pol_b"],
        policy_tuned=fx["pol_t"],
        policy_report_block=pblk,
        oos_block=oos_b,
        slices=[
            {
                "name": "all",
                "n": 10,
                "accuracy_top1": 1.0,
                "macro_f1": 1.0,
                "notes": "synth",
                "synthetic": True,
            }
        ],
        pre_registered_targets=[
            {"target": "t", "criterion": "c", "status": "pending", "value": None, "evidence": "s"}
        ],
        split_roles=roles,
        split_meta={"name": "test"},
        generated_at="2026-12-25T00:00:00Z",
        git_sha="0" * 40,
        config_sha256="e" * 64,
        seed=42,
        provenance="measured",
        test_eval_count=1,
        schema_path=ROOT / "contracts/schemas/eval_summary.schema.json",
        n_resamples=10,
        missed_oos_auto_route_counts={"baseline": 0, "tuned": 0},
        sealed_eval_receipt=receipt,
        expected_freeze_sha256=fx["freeze_sha"],
        expected_split_manifest_sha256=fx["split_sha"],
        expected_model_digests=fx["model_digests"],
        expected_policy_digests=fx["policy_digests"],
        saved_results_path=results_path,
    )


def test_guard_receipt_flows_unmodified_into_eval_summary_and_regenerates(tmp_path: Path) -> None:
    fx = _make_synth_inputs()
    backend = _FakeSharedBackend()
    state_p = tmp_path / "state.json"
    res_p = tmp_path / "results.json"
    reads = {"n": 0}

    def _reader() -> dict[str, Any]:
        reads["n"] += 1
        return json.loads(json.dumps(fx["raw_results"]))

    out = stg_mod.execute_single_sealed_test_pass(
        state_path=state_p,
        results_path=res_p,
        authorization=fx["auth"],
        expected_freeze_sha256=fx["freeze_sha"],
        reader_fn=_reader,
        reservation_backend=backend,
    )
    assert reads["n"] == 1
    assert backend.events == ["reserve_once", "mark_completed"]

    receipt = out["receipt"]
    # Unmodified guard receipt MUST carry real array digests computed from persisted arrays!
    assert receipt["labels_sha256"] == eb_mod.compute_canonical_array_sha256(fx["y"])
    assert receipt["logits_baseline_sha256"] == eb_mod.compute_canonical_array_sha256(fx["zb"])
    assert receipt["logits_tuned_sha256"] == eb_mod.compute_canonical_array_sha256(fx["zt"])

    # Feed UNMODIFIED guard receipt + reopened results directly into build_eval_summary!
    doc1 = _build_report_from_saved(out["results"], receipt=receipt, results_path=res_p, fx=fx)
    assert doc1["provenance"] == "measured"
    assert doc1["test_eval_count"] == 1

    # Regenerate from saved results with ZERO additional reader calls!
    doc2 = stg_mod.regenerate_from_saved_results(
        state_path=state_p,
        saved_results_path=res_p,
        expected_freeze_sha256=fx["freeze_sha"],
        build_report_fn=lambda saved: _build_report_from_saved(
            saved,
            receipt=json.loads(state_p.read_text(encoding="utf-8")),
            results_path=res_p,
            fx=fx,
        ),
    )
    assert reads["n"] == 1
    assert doc2["headline"] == doc1["headline"]

    # Mutate receipt hash -> regeneration rejected!
    bad_state = tmp_path / "bad_state.json"
    bad_rec = {**receipt, "labels_sha256": "0" * 64}
    bad_state.write_text(json.dumps(bad_rec), encoding="utf-8")
    with pytest.raises(stg_mod.SealedTestGuardError):
        stg_mod.regenerate_from_saved_results(
            state_path=bad_state,
            saved_results_path=res_p,
            expected_freeze_sha256=fx["freeze_sha"],
            build_report_fn=lambda s: {},
        )

    # Mutate saved bytes -> regeneration rejected!
    res_p.write_text(res_p.read_text(encoding="utf-8") + " ", encoding="utf-8")
    with pytest.raises(stg_mod.SealedTestGuardError, match="SHA-256 mismatch"):
        stg_mod.regenerate_from_saved_results(
            state_path=state_p,
            saved_results_path=res_p,
            expected_freeze_sha256=fx["freeze_sha"],
            build_report_fn=lambda s: {},
        )


def test_guard_rejects_malformed_arrays_and_spoofed_hashes_before_complete(tmp_path: Path) -> None:
    fx = _make_synth_inputs()

    # Spoofed caller-supplied labels_sha256 disagrees with actual array -> rejected + locked!
    bad_spoof = json.loads(json.dumps(fx["raw_results"]))
    bad_spoof["labels_sha256"] = "0" * 64
    backend1 = _FakeSharedBackend()
    state1 = tmp_path / "s1.json"
    with pytest.raises(stg_mod.SealedTestGuardError):
        stg_mod.execute_single_sealed_test_pass(
            state_path=state1,
            results_path=tmp_path / "r1.json",
            authorization=fx["auth"],
            expected_freeze_sha256=fx["freeze_sha"],
            reader_fn=lambda: bad_spoof,
            reservation_backend=backend1,
        )
    assert json.loads(state1.read_text(encoding="utf-8"))["status"] == "failed_uncertain_partial"
    assert not (tmp_path / "r1.json").exists()

    # Malformed non-finite logit -> rejected + locked!
    bad_nan = json.loads(json.dumps(fx["raw_results"]))
    bad_nan["logits_tuned"][0][0] = float("nan")
    backend2 = _FakeSharedBackend()
    state2 = tmp_path / "s2.json"
    with pytest.raises(stg_mod.SealedTestGuardError):
        stg_mod.execute_single_sealed_test_pass(
            state_path=state2,
            results_path=tmp_path / "r2.json",
            authorization=fx["auth"],
            expected_freeze_sha256=fx["freeze_sha"],
            reader_fn=lambda: bad_nan,
            reservation_backend=backend2,
        )
    assert json.loads(state2.read_text(encoding="utf-8"))["status"] == "failed_uncertain_partial"
