"""Targeted regression tests for Issue #6 statistical, AURC, receipt, and guard fixes."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.src import report_ablation as ra  # noqa: E402
from ml.src import report_eval_summary as res_mod  # noqa: E402
from ml.src import sealed_test_guard as stg  # noqa: E402
from ml.src.contracts_io import load_json, sha256_file, sha256_json  # noqa: E402
from ml.src.policy_core import build_queue_lookup  # noqa: E402


def _eval_fixtures() -> dict:
    lm = load_json(ROOT / "contracts/label_map.json")
    qm = load_json(ROOT / "contracts/queue_map.json")
    id2label = dict(lm["id2label"])
    ql = build_queue_lookup(id2label, qm)
    pol_b = load_json(ROOT / "contracts/routing_policy.json")
    pol_b.update({"model_version": "baseline-synth"})
    pol_b["calibration"]["temperature"] = 1.0
    pol_b["oos_guardrail"]["energy_threshold"] = -2.0
    pol_t = load_json(ROOT / "contracts/routing_policy.json")
    pol_t.update({"model_version": "tuned-synth"})
    pol_t["calibration"]["temperature"] = 0.8
    pol_t["oos_guardrail"]["energy_threshold"] = -2.5
    pblk = {
        k: {
            "policy_version": f"{k}-synth",
            "thresholds": pol_t["tier_thresholds"],
            "energy_threshold": -2.5,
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
            "bayes_diagnostic": {"agreement_rate": 1.0, "n_compared": 20, "note": "synth"},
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
                "threshold": -2.5,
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
    return {
        "id2label": id2label,
        "queue_lookup": ql,
        "policy_baseline": pol_b,
        "policy_tuned": pol_t,
        "policy_report_block": pblk,
        "oos_block": oos_b,
        "split_roles": roles,
        "schema_path": ROOT / "contracts/schemas/eval_summary.schema.json",
    }


def test_paired_bootstrap_nonlinear_cis_vary_and_degenerate_stays_zero() -> None:
    fx = _eval_fixtures()
    rng = np.random.default_rng(7)
    n = 30
    ids = [f"synth:{i:03d}" for i in range(n)]
    y = np.arange(n, dtype=np.int64) % 10
    zb = rng.normal(0.0, 0.5, size=(n, 77))
    zt = rng.normal(0.0, 0.5, size=(n, 77))
    for i in range(n):
        if i % 3 != 0:
            zb[i, y[i]] += 2.2
        if i % 5 != 0:
            zt[i, y[i]] += 3.0
    kw = dict(
        logits_baseline=zb,
        logits_tuned=zt,
        labels=y,
        ids=ids,
        id2label=fx["id2label"],
        queue_lookup=fx["queue_lookup"],
        policy_baseline=fx["policy_baseline"],
        policy_tuned=fx["policy_tuned"],
        policy_report_block=fx["policy_report_block"],
        oos_block=fx["oos_block"],
        slices=[],
        pre_registered_targets=[
            {"target": "t", "criterion": "c", "status": "pending", "value": None, "evidence": "s"}
        ],
        split_roles=fx["split_roles"],
        split_meta={"name": "val"},
        generated_at="2026-12-25T00:00:00Z",
        git_sha="0" * 40,
        config_sha256="d" * 64,
        seed=42,
        provenance="illustrative",
        test_eval_count=0,
        schema_path=fx["schema_path"],
        n_resamples=300,
    )
    doc = res_mod.build_eval_summary(**kw)
    for mkey in (
        "accuracy_top1",
        "macro_f1",
        "ece15_calibrated",
        "expected_cost",
        "auto_route_precision_70",
        "auto_route_precision_80",
        "auto_route_precision_90",
    ):
        d = doc["deltas"]["metrics"][mkey]
        assert d["ci_low"] <= d["value"] <= d["ci_high"]
    # Macro-F1 and ECE intervals must genuinely vary (not constant_delta shortcut!).
    assert (
        doc["deltas"]["metrics"]["macro_f1"]["ci_high"]
        > doc["deltas"]["metrics"]["macro_f1"]["ci_low"]
    )
    assert (
        doc["deltas"]["metrics"]["ece15_calibrated"]["ci_high"]
        > doc["deltas"]["metrics"]["ece15_calibrated"]["ci_low"]
    )
    # Identical model pair must stay genuinely degenerate (0, 0, 0) without artificial widening.
    doc_same = res_mod.build_eval_summary(
        **{
            **kw,
            "logits_tuned": zb.copy(),
            "policy_tuned": {**fx["policy_baseline"], "model_version": "tuned-synth"},
        }
    )
    for mkey in ("accuracy_top1", "macro_f1", "ece15_calibrated", "expected_cost"):
        d = doc_same["deltas"]["metrics"][mkey]
        assert (d["value"], d["ci_low"], d["ci_high"]) == (0.0, 0.0, 0.0)


def test_discrete_prefix_aurc_exact_values() -> None:
    # 1 correct (high conf) + 1 wrong (low conf) -> risks [0.0, 0.5], AURC=oracle=0.25, excess=0.0
    p_good = np.array([[0.9, 0.1], [0.6, 0.4]])
    rc_good = res_mod._risk_coverage_curve(p_good, np.array([1.0, 0.0]), np.array([1.0, 0.0]))
    assert rc_good["aurc"] == pytest.approx(0.25)
    assert rc_good["oracle_aurc"] == pytest.approx(0.25)
    assert rc_good["e_aurc"] == pytest.approx(0.0)

    # Reversed: 1 wrong (high conf) + 1 correct (low conf) -> risks [1.0, 0.5], AURC=0.75, oracle=0.25, excess=0.5
    p_rev = np.array([[0.9, 0.1], [0.6, 0.4]])
    rc_rev = res_mod._risk_coverage_curve(p_rev, np.array([0.0, 1.0]), np.array([0.0, 1.0]))
    assert rc_rev["aurc"] == pytest.approx(0.75)
    assert rc_rev["oracle_aurc"] == pytest.approx(0.25)
    assert rc_rev["e_aurc"] == pytest.approx(0.5)

    # All correct -> 0; all wrong -> 1
    rc_all1 = res_mod._risk_coverage_curve(p_good, np.array([1.0, 1.0]), np.array([1.0, 1.0]))
    assert (rc_all1["aurc"], rc_all1["oracle_aurc"], rc_all1["e_aurc"]) == (0.0, 0.0, 0.0)
    rc_all0 = res_mod._risk_coverage_curve(p_good, np.array([0.0, 0.0]), np.array([0.0, 0.0]))
    assert (rc_all0["aurc"], rc_all0["oracle_aurc"], rc_all0["e_aurc"]) == (1.0, 1.0, 0.0)


def test_measured_eval_summary_rejects_boolean_count_val_split_and_missing_receipt() -> None:
    fx = _eval_fixtures()
    ids = [f"t:{i}" for i in range(4)]
    y = np.array([0, 1, 2, 3], dtype=np.int64)
    z = np.zeros((4, 77), dtype=np.float64)
    kw = dict(
        logits_baseline=z,
        logits_tuned=z,
        labels=y,
        ids=ids,
        id2label=fx["id2label"],
        queue_lookup=fx["queue_lookup"],
        policy_baseline=fx["policy_baseline"],
        policy_tuned=fx["policy_tuned"],
        policy_report_block=fx["policy_report_block"],
        oos_block=fx["oos_block"],
        slices=[],
        pre_registered_targets=[
            {"target": "t", "criterion": "c", "status": "pending", "value": None, "evidence": "s"}
        ],
        split_roles=fx["split_roles"],
        split_meta={"name": "test"},
        generated_at="2026-12-25T00:00:00Z",
        git_sha="0" * 40,
        config_sha256="d" * 64,
        seed=42,
        provenance="measured",
        schema_path=fx["schema_path"],
        n_resamples=50,
    )
    # Boolean True MUST be rejected even though True == 1 in Python!
    with pytest.raises(ra.ReportValidationError):
        res_mod.build_eval_summary(**kw, test_eval_count=True)  # type: ignore[arg-type]
    # Caller-supplied count=1 without a validated completed evaluation receipt MUST be rejected!
    with pytest.raises(ra.ReportValidationError, match="receipt"):
        res_mod.build_eval_summary(**kw, test_eval_count=1)
    # val split labelled as measured test MUST be rejected!
    with pytest.raises(ra.ReportValidationError):
        res_mod.build_eval_summary(**{**kw, "split_meta": {"name": "val"}}, test_eval_count=1)


def test_sealed_guard_requires_durable_result_persistence_and_blocks_local_real_use(
    tmp_path: Path,
) -> None:
    freeze = "f" * 64
    auth = {
        "status": "authorized",
        "purpose": "single_post_freeze_test_pass",
        "release_captain": "captain-synth",
        "freeze_sha256": freeze,
        "split_manifest_sha256": "1" * 64,
        "models": ["baseline", "tuned"],
        "model_digests": {"baseline": "a" * 64, "tuned": "b" * 64},
        "policy_digests": {"baseline": "c" * 64, "tuned": "d" * 64},
        "shared_authority_confirmed": True,
    }
    state_p = tmp_path / "state.json"
    res_p = tmp_path / "results.json"

    # Boolean shared_authority_confirmed=True alone MUST NOT allow real reader execution!
    with pytest.raises(stg.SealedTestGuardError, match="shared reservation"):
        stg.execute_single_sealed_test_pass(
            state_path=state_p,
            results_path=res_p,
            authorization=auth,
            expected_freeze_sha256=freeze,
            reader_fn=lambda: {"models": {"baseline": {}, "tuned": {}}},
        )

    # Disk failure during durable result write locks state at failed_uncertain_partial.
    calls = {"n": 0}

    def _ok_reader() -> dict:
        calls["n"] += 1
        return {
            "split": "test",
            "split_manifest_sha256": "1" * 64,
            "freeze_sha256": freeze,
            "models": {"baseline": "ok", "tuned": "ok"},
            "model_digests": auth["model_digests"],
            "policy_digests": auth["policy_digests"],
            "paired_ids_sha256": "e" * 64,
        }

    with (
        patch.object(stg, "atomic_write_json", side_effect=[OSError("disk full"), None]),
        pytest.raises(stg.SealedTestGuardError, match="failed_uncertain_partial"),
    ):
        stg.execute_single_sealed_test_pass(
            state_path=state_p,
            results_path=res_p,
            authorization=auth,
            expected_freeze_sha256=freeze,
            reader_fn=_ok_reader,
            allow_local_test_only=True,
        )
    assert calls["n"] == 1
    assert not res_p.exists()

    # Happy path persists results FIRST, records results_sha256 in receipt, verifies on regen.
    s2 = tmp_path / "state2.json"
    r2 = tmp_path / "results2.json"
    out = stg.execute_single_sealed_test_pass(
        state_path=s2,
        results_path=r2,
        authorization=auth,
        expected_freeze_sha256=freeze,
        reader_fn=_ok_reader,
        allow_local_test_only=True,
    )
    receipt = load_json(s2)
    assert receipt["status"] == "completed"
    assert receipt["results_sha256"] == sha256_file(r2)
    assert out["receipt"]["results_sha256"] == sha256_file(r2)

    # Tampering saved results breaks regeneration!
    r2.write_text(r2.read_text(encoding="utf-8") + " ", encoding="utf-8")
    with pytest.raises(stg.SealedTestGuardError, match="SHA-256"):
        stg.regenerate_from_saved_results(
            state_path=s2,
            saved_results_path=r2,
            expected_freeze_sha256=freeze,
            build_report_fn=lambda d: dict(d),
        )
    assert calls["n"] == 2  # Never re-read!


def test_export_cli_verify_candidate_and_dry_run_never_claim_ready_from_paths(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from ml.src import export_cli

    # Create dummy placeholder files — dry-run MUST STILL report ready_for_production_export=False!
    dummies = {}
    for name in ("plan.json", "desc.json", "app.json", "pol.json", "rt.json", "replay.json"):
        fp = tmp_path / name
        fp.write_text('{"status":"approved","approved_by":"synth"}', encoding="utf-8")
        dummies[name] = str(fp)
    assert (
        export_cli.main(
            [
                "--dry-run",
                "--plan",
                dummies["plan.json"],
                "--descriptor",
                dummies["desc.json"],
                "--approval-record",
                dummies["app.json"],
                "--policy-fp32",
                dummies["pol.json"],
                "--policy-fp32-runtime-record",
                dummies["rt.json"],
                "--val-replay-bundle",
                dummies["replay.json"],
            ]
        )
        == 0
    )
    dry = json.loads(capsys.readouterr().out)
    assert dry["ready_for_production_export"] is False

    # --verify-candidate rejects missing args cleanly with exit 2.
    assert export_cli.main(["--verify-candidate", "--out-dir", str(tmp_path / "cand")]) == 2
    err = json.loads(capsys.readouterr().err)
    assert err["status"] == "BLOCKED"

    # --production rejects missing --freeze-record even if booleans passed.
    assert (
        export_cli.main(
            [
                "--production",
                "--plan",
                dummies["plan.json"],
                "--descriptor",
                dummies["desc.json"],
                "--approval-record",
                dummies["app.json"],
                "--policy-fp32",
                dummies["pol.json"],
                "--policy-fp32-runtime-record",
                dummies["rt.json"],
                "--val-replay-bundle",
                dummies["replay.json"],
                "--out-dir",
                str(tmp_path / "prod"),
                "--checkpoint-identity-confirmed",
                "--model-freeze-confirmed",
            ]
        )
        == 2
    )
    prod_err = json.loads(capsys.readouterr().err)
    assert "--freeze-record" in prod_err["missing"]


def test_real_training_payload_roundtrip_and_candidate_verification_smoke(
    tmp_path: Path,
) -> None:
    import importlib.util

    if not all(
        importlib.util.find_spec(p) is not None
        for p in ("torch", "transformers", "onnx", "onnxruntime")
    ):
        pytest.skip("Optional torch/transformers/onnx/ort stack absent.")
    import torch
    from transformers import DistilBertConfig, DistilBertForSequenceClassification

    from ml.src.checkpointing import capture_rng_states, save_atomic_epoch_checkpoint
    from ml.src.export_adapters import (
        _create_mini_local_tokenizer,
        build_real_fp32_export_fn,
        load_approved_distilbert_cpu,
    )
    from ml.src.export_cli import run_candidate_verification_orchestration
    from ml.src.export_orchestrator import REQUIRED_TOKENIZER_FILES, ExportOrchestrationError

    lm = load_json(ROOT / "contracts/label_map.json")
    id2label = dict(lm["id2label"])
    tok_dir = tmp_path / "tok"
    _create_mini_local_tokenizer(tok_dir)
    tok_hashes = {f: sha256_file(tok_dir / f) for f in REQUIRED_TOKENIZER_FILES}

    torch.manual_seed(11)
    cfg = DistilBertConfig(
        vocab_size=64,
        max_position_embeddings=64,
        n_layers=1,
        n_heads=2,
        dim=16,
        hidden_dim=32,
        num_labels=77,
    )
    ref_model = DistilBertForSequenceClassification(cfg).eval()
    opt = torch.optim.AdamW(ref_model.parameters(), lr=1e-4)
    sch = torch.optim.lr_scheduler.LinearLR(opt)
    payload = {
        "epoch": 3,
        "global_step": 1,
        "skipped_amp_steps": 0,
        "best_val_loss": 1.0,
        "best_epoch": 3,
        "history": [],
        "aug_summaries": [],
        "wall_time_s": 1.0,
        "model_state_dict": ref_model.state_dict(),
        "optimizer_state_dict": opt.state_dict(),
        "scheduler_state_dict": sch.state_dict(),
        "scaler_state_dict": None,
        "rng_states": capture_rng_states(),
        "provenance_hashes": {"k": "v"},
    }
    saved = save_atomic_epoch_checkpoint(tmp_path / "ckpt_dir", payload=payload, is_best=True)
    ckpt_path = Path(saved["best_path"])
    ckpt_sha = saved["best_sha256"]

    splits = load_json(ROOT / "contracts/splits.json")
    desc = {
        "model_name": "tuned",
        "fold": 1,
        "run_key": "train_r3_tiny",
        "base_model": "distilbert/distilbert-base-uncased",
        "base_model_revision": "12040accade4e8a0f71eabdb258fecc2e7e948be",
        "checkpoint_path": str(ckpt_path),
        "checkpoint_sha256": ckpt_sha,
        "tokenizer_dir": str(tok_dir),
        "tokenizer_files_sha256": tok_hashes,
        "id2label": id2label,
    }
    approval = {
        "status": "approved",
        "approved_by": "synth",
        "model_name": "tuned",
        "model_version": "tuned-tiny",
        "training_rung": 3,
        "fold": 1,
        "run_key": "train_r3_tiny",
        "selection": "fixed_final",
        "configured_epochs": 3,
        "epochs_completed": 3,
        "best_epoch": 3,
        "checkpoint_sha256": ckpt_sha,
        "config_sha256": "e" * 64,
        "split_manifest_sha256": splits["split_manifest_sha256"],
        "label_map_sha256": sha256_file(ROOT / "contracts/label_map.json"),
        "base_model": "distilbert/distilbert-base-uncased",
        "base_model_revision": "12040accade4e8a0f71eabdb258fecc2e7e948be",
        "tokenizer_files_sha256": tok_hashes,
    }

    # Wrong digest MUST fail BEFORE deserialization!
    with pytest.raises(ExportOrchestrationError, match="SHA-256 mismatch"):
        load_approved_distilbert_cpu(
            descriptor={**desc, "checkpoint_sha256": "0" * 64},
            approval_record=approval,
            expected_id2label=id2label,
            expected_label_map_sha256=approval["label_map_sha256"],
            expected_split_manifest_sha256=approval["split_manifest_sha256"],
            expected_config_sha256=approval["config_sha256"],
            expected_model_version="tuned-tiny",
            expected_training_rung=3,
            config_override=cfg,
        )

    # Real training-shaped payload loads safely with weights_only=True + narrow safe_globals!
    loaded_model, _loaded_tok = load_approved_distilbert_cpu(
        descriptor=desc,
        approval_record=approval,
        expected_id2label=id2label,
        expected_label_map_sha256=approval["label_map_sha256"],
        expected_split_manifest_sha256=approval["split_manifest_sha256"],
        expected_config_sha256=approval["config_sha256"],
        expected_model_version="tuned-tiny",
        expected_training_rung=3,
        config_override=cfg,
    )
    sample_ids = torch.tensor([[2, 5, 6, 3]], dtype=torch.long)
    sample_mask = torch.ones_like(sample_ids)
    with torch.inference_mode():
        ref_out = ref_model(input_ids=sample_ids, attention_mask=sample_mask).logits
        got_out = loaded_model(input_ids=sample_ids, attention_mask=sample_mask).logits
    assert torch.equal(ref_out, got_out)

    # Non-activating pre-freeze candidate verification works without any freeze flag.
    val_ids = ["synth:val:0", "synth:val:1"]
    synth_c = tmp_path / "contracts"
    (synth_c / "schemas").mkdir(parents=True)
    for rel in (
        "label_map.json",
        "queue_map.json",
        "schemas/active_model.schema.json",
        "schemas/routing_policy.schema.json",
    ):
        (synth_c / rel).write_bytes((ROOT / "contracts" / rel).read_bytes())
    sp = load_json(ROOT / "contracts/splits.json")
    sp["roles"]["val"]["ids_sha256"] = sha256_json(val_ids)
    (synth_c / "splits.json").write_text(json.dumps(sp), encoding="utf-8")
    pol_p = tmp_path / "ill.json"
    pol = load_json(ROOT / "contracts/routing_policy.json")
    pol["provenance"] = "illustrative"
    pol["calibration"]["temperature"] = 1.0
    pol["oos_guardrail"]["energy_threshold"] = -2.0
    pol_p.write_text(json.dumps(pol), encoding="utf-8")
    zf = np.zeros((2, 77), dtype=np.float64)
    res_c = run_candidate_verification_orchestration(
        descriptor=desc,
        approval_record=approval,
        contract_root=synth_c,
        out_dir=tmp_path / "cand_out",
        policy_fp32_path=pol_p,
        val_eval_inputs={"val_ids_fp32": val_ids, "labels": np.array([0, 1]), "fp32_logits": zf},
        git_sha="0" * 40,
        config_sha256="e" * 64,
        model_version="tuned-tiny",
        training_rung=3,
        export_fn=build_real_fp32_export_fn(loaded_model, sample_seq_len=8),
    )
    assert res_c["activation"] is False and res_c["provenance"] == "illustrative"
