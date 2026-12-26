"""Regression tests for Issue #6 FP32 candidate CLI, array-bound receipts, and pre-read guards."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
ML_SRC = ROOT / "ml" / "src"
if str(ML_SRC) not in sys.path:
    sys.path.insert(0, str(ML_SRC))

import candidate_verify as cv_mod  # noqa: E402
import eval_bootstrap as eb_mod  # noqa: E402
import export_cli as cli_mod  # noqa: E402
import report_eval_summary as res_mod  # noqa: E402
import sealed_test_guard as stg_mod  # noqa: E402
from contracts_io import load_json, sha256_file, sha256_json  # noqa: E402
from policy_core import build_queue_lookup  # noqa: E402


def _make_receipt_fixture(tmp_path: Path) -> dict[str, Any]:
    lm = load_json(ROOT / "contracts/label_map.json")
    qm = load_json(ROOT / "contracts/queue_map.json")
    id2label = dict(lm["id2label"])
    qlookup = build_queue_lookup(id2label, qm)
    pol_b = load_json(ROOT / "contracts/routing_policy.json")
    pol_b["provenance"] = "measured"
    pol_b["model_version"] = "baseline-test"
    pol_b["calibration"]["temperature"] = 1.0
    pol_b["oos_guardrail"]["energy_threshold"] = -2.0
    pol_t = load_json(ROOT / "contracts/routing_policy.json")
    pol_t["provenance"] = "measured"
    pol_t["model_version"] = "tuned-test"
    pol_t["calibration"]["temperature"] = 1.0
    pol_t["oos_guardrail"]["energy_threshold"] = -2.0

    rng = np.random.default_rng(7)
    n = 12
    ids = [f"test:{i}" for i in range(n)]
    y = np.arange(n, dtype=np.int64) % 77
    zb = rng.normal(size=(n, 77)).astype(np.float64)
    zt = zb.copy()
    zt[np.arange(n), y] += 1.5

    freeze_sha = "f" * 64
    split_sha = "1" * 64
    model_digests = {"baseline": "a" * 64, "tuned": "b" * 64}
    policy_digests = {"baseline": "c" * 64, "tuned": "d" * 64}
    ids_sha = sha256_json(ids)
    labels_sha = eb_mod.compute_canonical_array_sha256(y)
    lb_sha = eb_mod.compute_canonical_array_sha256(zb)
    lt_sha = eb_mod.compute_canonical_array_sha256(zt)

    saved_path = tmp_path / "sealed_results.json"
    saved_doc = {
        "split": "test",
        "freeze_sha256": freeze_sha,
        "split_manifest_sha256": split_sha,
        "paired_ids_sha256": ids_sha,
        "model_digests": model_digests,
        "policy_digests": policy_digests,
        "labels_sha256": labels_sha,
        "logits_baseline_sha256": lb_sha,
        "logits_tuned_sha256": lt_sha,
        "models": {"baseline": {}, "tuned": {}},
    }
    saved_path.write_text(json.dumps(saved_doc, indent=2) + "\n", encoding="utf-8")
    res_sha = sha256_file(saved_path)

    receipt = {
        "status": "completed",
        "test_eval_count": 1,
        "split": "test",
        "freeze_sha256": freeze_sha,
        "split_manifest_sha256": split_sha,
        "results_sha256": res_sha,
        "paired_ids_sha256": ids_sha,
        "model_digests": model_digests,
        "policy_digests": policy_digests,
        "labels_sha256": labels_sha,
        "logits_baseline_sha256": lb_sha,
        "logits_tuned_sha256": lt_sha,
    }
    return {
        "ids": ids,
        "y": y,
        "zb": zb,
        "zt": zt,
        "id2label": id2label,
        "qlookup": qlookup,
        "pol_b": pol_b,
        "pol_t": pol_t,
        "freeze_sha": freeze_sha,
        "split_sha": split_sha,
        "model_digests": model_digests,
        "policy_digests": policy_digests,
        "saved_path": saved_path,
        "receipt": receipt,
    }


def _call_build_measured(fx: dict[str, Any], **overrides: Any) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "logits_baseline": fx["zb"],
        "logits_tuned": fx["zt"],
        "labels": fx["y"],
        "ids": fx["ids"],
        "id2label": fx["id2label"],
        "queue_lookup": fx["qlookup"],
        "policy_baseline": fx["pol_b"],
        "policy_tuned": fx["pol_t"],
        "policy_report_block": {"baseline": {}, "tuned": {}},
        "oos_block": {
            "probe": {
                "n": 220,
                "split": {"probe_calib": 110, "probe_eval": 110},
                "sources": ["synthetic_authored_draft"],
                "synthetic": True,
            },
            "detector_bakeoff": [
                {
                    "signal": "energy",
                    "auroc": 0.5,
                    "fpr_at_95_tpr": 0.5,
                    "tpr_at_1_fpr": 0.05,
                    "recall_at_operating_threshold": 0.5,
                    "id_flag_rate": 0.05,
                }
            ],
            "threshold_sweep": [
                {"quantile": 0.95, "threshold": -2.0, "id_flag_rate": 0.05, "oos_recall": 0.5}
            ],
        },
        "slices": [],
        "pre_registered_targets": [{"id": "t1", "status": "not_evaluated"}],
        "split_roles": {"test": "single_final_eval"},
        "split_meta": {"name": "test", "split_manifest_sha256": fx["split_sha"]},
        "generated_at": "2026-12-25T00:00:00Z",
        "git_sha": "0" * 40,
        "config_sha256": "e" * 64,
        "seed": 42,
        "provenance": "measured",
        "test_eval_count": 1,
        "schema_path": ROOT / "contracts/schemas/eval_summary.schema.json",
        "n_resamples": 10,
        "missed_oos_auto_route_counts": {"baseline": 0, "tuned": 0},
        "sealed_eval_receipt": fx["receipt"],
        "expected_freeze_sha256": fx["freeze_sha"],
        "expected_split_manifest_sha256": fx["split_sha"],
        "expected_model_digests": fx["model_digests"],
        "expected_policy_digests": fx["policy_digests"],
        "saved_results_path": fx["saved_path"],
    }
    kwargs.update(overrides)
    return res_mod.build_eval_summary(**kwargs)


def test_measured_receipt_rejects_modified_arrays_and_missing_anchors(tmp_path: Path) -> None:
    fx = _make_receipt_fixture(tmp_path)

    # Single-field mutations must ALL fail even when IDs are unchanged!
    y_mut = fx["y"].copy()
    y_mut[0] = (y_mut[0] + 1) % 77
    with pytest.raises(res_mod.ReportValidationError, match="labels_sha256"):
        _call_build_measured(fx, labels=y_mut)

    zb_mut = fx["zb"].copy()
    zb_mut[0, 0] += 1e-6
    with pytest.raises(res_mod.ReportValidationError, match="logits_baseline_sha256"):
        _call_build_measured(fx, logits_baseline=zb_mut)

    zt_mut = fx["zt"].copy()
    zt_mut[0, 0] -= 1e-6
    with pytest.raises(res_mod.ReportValidationError, match="logits_tuned_sha256"):
        _call_build_measured(fx, logits_tuned=zt_mut)

    # Missing independent expected anchors must fail closed.
    for anchor_key in (
        "expected_freeze_sha256",
        "expected_split_manifest_sha256",
        "expected_model_digests",
        "expected_policy_digests",
    ):
        with pytest.raises(res_mod.ReportValidationError):
            _call_build_measured(fx, **{anchor_key: None})

    # Tampering raw saved results bytes breaks raw-byte SHA binding.
    fx["saved_path"].write_text(
        fx["saved_path"].read_text(encoding="utf-8") + " ", encoding="utf-8"
    )
    with pytest.raises(res_mod.ReportValidationError, match="raw-byte SHA-256"):
        _call_build_measured(fx)


def test_sealed_guard_preexisting_results_and_alias_trigger_zero_reads(tmp_path: Path) -> None:
    events: list[str] = []

    class _SpyBackend:
        def reserve_once(self, freeze_sha256: str, metadata: Any) -> None:
            events.append("reserve_once")

        def mark_completed(self, freeze_sha256: str, receipt: Any) -> None:
            events.append("mark_completed")

        def mark_failed(self, freeze_sha256: str, error_type: str) -> None:
            events.append("mark_failed")

    def _spy_reader() -> dict[str, Any]:
        events.append("reader")
        return {}

    auth = {
        "status": "authorized",
        "purpose": "single_post_freeze_test_pass",
        "release_captain": "captain-synth",
        "freeze_sha256": "f" * 64,
        "split_manifest_sha256": "1" * 64,
        "models": ["baseline", "tuned"],
        "shared_authority_confirmed": True,
        "model_digests": {"baseline": "a" * 64, "tuned": "b" * 64},
        "policy_digests": {"baseline": "c" * 64, "tuned": "d" * 64},
    }

    # Pre-existing results file -> ZERO reserve_once, ZERO reader calls!
    pre_res = tmp_path / "results.json"
    pre_res.write_text("{}\n", encoding="utf-8")
    with pytest.raises(stg_mod.SealedTestGuardError, match="pre-existing results_path"):
        stg_mod.execute_single_sealed_test_pass(
            state_path=tmp_path / "state.json",
            results_path=pre_res,
            authorization=auth,
            expected_freeze_sha256="f" * 64,
            reader_fn=_spy_reader,
            reservation_backend=_SpyBackend(),
        )
    assert events == []

    # Aliased state_path == results_path -> ZERO reserve_once, ZERO reader calls!
    same = tmp_path / "same.json"
    with pytest.raises(stg_mod.SealedTestGuardError, match="alias"):
        stg_mod.execute_single_sealed_test_pass(
            state_path=same,
            results_path=same,
            authorization=auth,
            expected_freeze_sha256="f" * 64,
            reader_fn=_spy_reader,
            reservation_backend=_SpyBackend(),
        )
    assert events == []

    # Output parent is a file, not a directory -> ZERO reserve_once, ZERO reader calls!
    blocker = tmp_path / "not_a_dir"
    blocker.write_text("x", encoding="utf-8")
    with pytest.raises(stg_mod.SealedTestGuardError, match="not a directory"):
        stg_mod.execute_single_sealed_test_pass(
            state_path=tmp_path / "state2.json",
            results_path=blocker / "results.json",
            authorization=auth,
            expected_freeze_sha256="f" * 64,
            reader_fn=_spy_reader,
            reservation_backend=_SpyBackend(),
        )
    assert events == []


def test_verify_candidate_cli_rejects_conflicting_flags_and_missing_args(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rc = cli_mod.main(
        [
            "--verify-candidate",
            "--out-dir",
            str(tmp_path / "out"),
            "--model-freeze-confirmed",
        ]
    )
    assert rc == 2
    err = json.loads(capsys.readouterr().err)
    assert err["reason"] == "conflicting_flags_for_verify_candidate"
    assert err["activation"] is False

    rc2 = cli_mod.main(
        [
            "--verify-candidate",
            "--out-dir",
            str(tmp_path / "out2"),
            "--val-replay-bundle",
            str(tmp_path / "val.json"),
        ]
    )
    assert rc2 == 2
    assert "conflicting_flags_for_verify_candidate" in capsys.readouterr().err

    # Arbitrary export callback is NOT accepted by verify_fp32_candidate.
    with pytest.raises(TypeError):
        cv_mod.verify_fp32_candidate(export_fn=lambda a, b: {})  # type: ignore[call-arg]

    # Production mode remains fail-closed even with freeze flag passed.
    rc3 = cli_mod.main(["--production", "--model-freeze-confirmed"])
    assert rc3 == 2


def test_verify_candidate_cli_rejects_wrong_sha_and_swapped_role(tmp_path: Path) -> None:
    lm = load_json(ROOT / "contracts/label_map.json")
    splits = load_json(ROOT / "contracts/splits.json")
    ckpt = tmp_path / "fake.pt"
    ckpt.write_bytes(b"not-a-real-checkpoint")
    tok_dir = tmp_path / "tok"
    tok_dir.mkdir()
    tok_hashes = {}
    for fname in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        p = tok_dir / fname
        p.write_text("{}", encoding="utf-8")
        tok_hashes[fname] = sha256_file(p)
    real_sha = sha256_file(ckpt)
    desc = {
        "model_name": "baseline",
        "fold": 0,
        "run_key": "r0_f0",
        "base_model": "distilbert/distilbert-base-uncased",
        "base_model_revision": "12040accade4e8a0f71eabdb258fecc2e7e948be",
        "checkpoint_path": str(ckpt),
        "checkpoint_sha256": "0" * 64,  # wrong SHA
        "tokenizer_dir": str(tok_dir),
        "tokenizer_files_sha256": tok_hashes,
        "id2label": dict(lm["id2label"]),
    }
    approval = {
        "status": "approved",
        "approved_by": "synth",
        "model_name": "tuned",  # swapped role
        "model_version": "tuned-test",
        "training_rung": 3,
        "fold": 1,
        "run_key": "r3_f1",
        "selection": "fixed_final",
        "configured_epochs": 3,
        "epochs_completed": 3,
        "best_epoch": 3,
        "checkpoint_sha256": real_sha,
        "config_sha256": "e" * 64,
        "split_manifest_sha256": splits["split_manifest_sha256"],
        "label_map_sha256": sha256_file(ROOT / "contracts/label_map.json"),
        "base_model": "distilbert/distilbert-base-uncased",
        "base_model_revision": "12040accade4e8a0f71eabdb258fecc2e7e948be",
        "tokenizer_files_sha256": tok_hashes,
    }
    desc_p = tmp_path / "desc.json"
    app_p = tmp_path / "app.json"
    desc_p.write_text(json.dumps(desc), encoding="utf-8")
    app_p.write_text(json.dumps(approval), encoding="utf-8")

    # Wrong SHA rejected via real subprocess CLI BEFORE any torch deserialization!
    proc = subprocess.run(
        [
            sys.executable,
            str(ML_SRC / "export_cli.py"),
            "--verify-candidate",
            "--descriptor",
            str(desc_p),
            "--approval-record",
            str(app_p),
            "--out-dir",
            str(tmp_path / "out_bad_sha"),
            "--contracts",
            str(ROOT / "contracts"),
            "--model-version",
            "tuned-test",
            "--training-rung",
            "3",
            "--config-sha256",
            "e" * 64,
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 2
    assert "SHA-256 mismatch" in proc.stderr

    # Correct SHA with swapped role rejected too!
    desc["checkpoint_sha256"] = real_sha
    desc_p.write_text(json.dumps(desc), encoding="utf-8")
    proc2 = subprocess.run(
        [
            sys.executable,
            str(ML_SRC / "export_cli.py"),
            "--verify-candidate",
            "--descriptor",
            str(desc_p),
            "--approval-record",
            str(app_p),
            "--out-dir",
            str(tmp_path / "out_swap"),
            "--contracts",
            str(ROOT / "contracts"),
            "--model-version",
            "tuned-test",
            "--training-rung",
            "3",
            "--config-sha256",
            "e" * 64,
        ],
        capture_output=True,
        text=True,
    )
    assert proc2.returncode == 2
    assert "model_name mismatch" in proc2.stderr
