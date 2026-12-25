"""Phase 6L regression tests: bundle_manifest inventory/nesting, per-role cost sensitivity, INT8 gate manifest check."""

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

from ml.src import bundle_manifest as bm  # noqa: E402
from ml.src import export_cli  # noqa: E402
from ml.src import export_onnx as ex_onnx  # noqa: E402
from ml.src import illustrative_e2e as ie2e  # noqa: E402
from ml.src import report_eval_summary as res_mod  # noqa: E402
from ml.src.contracts_io import load_json  # noqa: E402
from ml.src.policy_core import build_queue_lookup  # noqa: E402


def _make_prefreeze_bundle(out: Path) -> None:
    """Create a realistic pre-freeze bundle with optional reports, config, and nested pytorch_ref."""
    ie2e.run_illustrative_e2e_bundle(out_dir=out, contract_root=ROOT / "contracts")
    # Remove post-freeze-only files to verify prefreeze mode never requires them.
    for rel in (
        "reports/eval_summary.json",
        "reports/validation_logits.json",
        "reports/validation_logits.json.gz",
    ):
        (out / rel).unlink()
    # Add approved optional CONTRACTS §6 reports + deployable config.
    (out / "reports/error_taxonomy.json").write_text("{}\n", encoding="utf-8")
    (out / "reports/training_log.json").write_text("{}\n", encoding="utf-8")
    (out / "reports/augmentation_report.json").write_text("{}\n", encoding="utf-8")
    (out / "reports/k6_summary.json").write_text("{}\n", encoding="utf-8")
    (out / "configs").mkdir(parents=True, exist_ok=True)
    (out / "configs/training_config.json").write_text("{}\n", encoding="utf-8")
    # Add nested local-only pytorch_ref/ and __pycache__/ dirs (must be excluded cleanly!).
    for role in ("baseline", "tuned"):
        pr = out / "models" / role / "pytorch_ref"
        pr.mkdir(parents=True, exist_ok=True)
        (pr / "checkpoint_best.pt").write_bytes(b"local-only")
    pc = out / "reports" / "__pycache__"
    pc.mkdir(parents=True, exist_ok=True)
    (pc / "tmp.pyc").write_bytes(b"pyc")


def test_bundle_manifest_prefreeze_reports_configs_nested_excludes_and_rogues(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "pf_bundle"
    _make_prefreeze_bundle(out)

    # CLI --prefreeze-stage --build-manifest succeeds on report/config-bearing bundle without freeze tag!
    rc = export_cli.main(["--prefreeze-stage", "--build-manifest", "--out-dir", str(out)])
    assert rc == 0
    assert "PREFREEZE_BUNDLE_VERIFIED" in capsys.readouterr().out
    mp = out / "MANIFEST.prefreeze.sha256"
    man_text = mp.read_text(encoding="utf-8")
    assert "reports/error_taxonomy.json" in man_text
    assert "reports/training_log.json" in man_text
    assert "configs/training_config.json" in man_text
    assert "pytorch_ref" not in man_text
    assert "__pycache__" not in man_text

    # Re-verify without --build-manifest also passes cleanly.
    rc2 = export_cli.main(["--prefreeze-stage", "--out-dir", str(out)])
    assert rc2 == 0

    # Postfreeze mode MUST still reject missing eval_summary / validation_logits.
    with pytest.raises(bm.RootManifestError, match="Missing required report file"):
        bm.verify_root_artifact_manifest(mp, out, mode="postfreeze")

    # Manifest entry referencing excluded nested pytorch_ref MUST be rejected.
    mp.write_text(
        man_text + f"{'0' * 64}  models/baseline/pytorch_ref/checkpoint_best.pt\n",
        encoding="utf-8",
    )
    with pytest.raises(bm.RootManifestError, match="Excluded local-only"):
        bm.verify_root_artifact_manifest(mp, out, mode="prefreeze")
    mp.write_text(man_text, encoding="utf-8")

    # Rogue file under configs/ or reports/ MUST be rejected.
    rogue_cfg = out / "configs/secret.env"
    rogue_cfg.write_text("SECRET=1\n", encoding="utf-8")
    with pytest.raises(bm.RootManifestError, match="Unexpected deployable"):
        bm.verify_root_artifact_manifest(mp, out, mode="prefreeze")
    rogue_cfg.unlink()


def test_eval_summary_scales_baseline_and_tuned_cost_matrices_independently() -> None:
    lm = load_json(ROOT / "contracts/label_map.json")
    qm = load_json(ROOT / "contracts/queue_map.json")
    ql = build_queue_lookup(dict(lm["id2label"]), qm)
    pol_b = load_json(ROOT / "contracts/routing_policy.json")
    pol_b["model_version"] = "baseline-synth"
    pol_b["calibration"]["temperature"] = 1.0
    pol_b["oos_guardrail"]["enabled"] = False
    pol_b["cross_queue_check"]["enabled"] = False
    pol_b["cost_matrix"]["unnecessary_agent_assist"] = 2.0
    pol_b["cost_matrix"]["unnecessary_human_escalate"] = 4.0
    for t in ("HIGH", "MEDIUM", "LOW"):
        pol_b["tier_thresholds"][t] = {
            "auto_min_p1": 0.99,
            "auto_min_margin": 0.99,
            "auto_max_entropy": 0.01,
            "assist_min_p1": 0.0,
        }
    pol_t = copy.deepcopy(pol_b)
    pol_t["model_version"] = "tuned-synth"
    pol_t["cost_matrix"]["unnecessary_agent_assist"] = 0.5
    pol_t["cost_matrix"]["unnecessary_human_escalate"] = 1.0

    pol_b_orig = copy.deepcopy(pol_b)
    pol_t_orig = copy.deepcopy(pol_t)

    z = np.zeros((4, 77), dtype=np.float64)
    y = np.array([0, 1, 2, 3], dtype=np.int64)
    p_rep: dict[str, Any] = {
        "policy_version": "1.1.0",
        "thresholds": pol_b["tier_thresholds"],
        "energy_threshold": 100.0,
        "energy_threshold_quantile": 0.95,
        "cross_queue": {
            "enabled": False,
            "max_margin": 0.1,
            "escalate_if_either_queue_high_risk": True,
        },
        "nested_cv_stability": {
            "n_folds": 5,
            "seed": 42,
            "threshold_intervals": [
                {"tier": "HIGH", "field": "auto_min_p1", "ci_low": 0.5, "ci_high": 0.9}
            ],
        },
        "bayes_diagnostic": {"agreement_rate": 1.0, "n_compared": 4, "note": "synth"},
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
            {"quantile": 0.95, "threshold": -2.5, "id_flag_rate": 0.05, "oos_recall": 0.0}
        ],
    }
    doc = res_mod.build_eval_summary(
        logits_baseline=z,
        logits_tuned=z,
        labels=y,
        ids=[f"s:{i}" for i in range(4)],
        id2label=dict(lm["id2label"]),
        queue_lookup=ql,
        policy_baseline=pol_b,
        policy_tuned=pol_t,
        policy_report_block={"baseline": p_rep, "tuned": p_rep},
        oos_block=oos_b,
        slices=[],
        pre_registered_targets=[
            {"target": "t", "criterion": "c", "status": "pending", "value": None, "evidence": "s"}
        ],
        split_roles={
            r: {"role": r, "allowed_uses": [], "forbidden_uses": []}
            for r in ("val", "train_fit", "test")
        },
        split_meta={"name": "val"},
        generated_at="2026-12-26T00:00:00Z",
        git_sha="0" * 40,
        config_sha256="a" * 64,
        seed=42,
        provenance="illustrative",
        test_eval_count=0,
        schema_path=ROOT / "contracts/schemas/eval_summary.schema.json",
        n_resamples=20,
    )
    # No mutation of input policies!
    assert pol_b == pol_b_orig
    assert pol_t == pol_t_orig
    # Baseline has 4x higher assist cost (2.0 vs 0.5) — every multiplier MUST preserve that exact 4x ratio!
    assert doc["cost"]["expected_cost_per_message"]["baseline"]["value"] == pytest.approx(2.0)
    assert doc["cost"]["expected_cost_per_message"]["tuned"]["value"] == pytest.approx(0.5)
    for row in doc["cost"]["sensitivity"]:
        m = row["multiplier"]
        assert row["expected_cost_per_message"]["baseline"]["value"] == pytest.approx(2.0 * m)
        assert row["expected_cost_per_message"]["tuned"]["value"] == pytest.approx(0.5 * m)


def test_build_active_model_manifest_rejects_int8_when_parity_failed() -> None:
    tok_shas = {
        "tokenizer.json": "a" * 64,
        "tokenizer_config.json": "b" * 64,
        "special_tokens_map.json": "c" * 64,
    }
    bad_gate = {
        "selected_runtime": "onnx_int8",
        "parity_gate": {
            "macro_f1_drop_max": 0.005,
            "ece_increase_max": 0.015,
            "passed": False,
            "macro_f1_drop": 0.02,
            "ece_increase": 0.0,
            "gate_split": "val",
        },
        "fp32_metrics": {"macro_f1": 0.8, "ece15": 0.05, "accuracy_top1": 0.8},
        "int8_metrics": {"macro_f1": 0.78, "ece15": 0.05, "accuracy_top1": 0.78},
    }
    with pytest.raises(ValueError, match=r"parity_gate\.passed"):
        ex_onnx.build_active_model_manifest(
            model_name="tuned",
            model_version="tuned-rung3",
            training_rung=3,
            gate_result=bad_gate,
            tokenizer_files_sha256=tok_shas,
            split_manifest_sha256="1" * 64,
            config_sha256="2" * 64,
            git_sha="0" * 40,
            calibration_source="routing_policy.tuned.json",
            schema_path=ROOT / "contracts/schemas/active_model.schema.json",
            provenance="illustrative",
            fp32_exists=True,
            int8_exists=True,
        )
    # Maintainer-approved FP32 exception WITH parity_gate.passed=True succeeds!
    ok_gate = {
        **bad_gate,
        "selected_runtime": "onnx_fp32",
        "parity_gate": {**bad_gate["parity_gate"], "passed": True, "macro_f1_drop": 0.003},
    }
    doc = ex_onnx.build_active_model_manifest(
        model_name="tuned",
        model_version="tuned-rung3",
        training_rung=3,
        gate_result=ok_gate,
        tokenizer_files_sha256=tok_shas,
        split_manifest_sha256="1" * 64,
        config_sha256="2" * 64,
        git_sha="0" * 40,
        calibration_source="routing_policy.tuned.json",
        schema_path=ROOT / "contracts/schemas/active_model.schema.json",
        provenance="illustrative",
        fp32_exists=True,
        int8_exists=True,
    )
    assert doc["selected_runtime"] == "onnx_fp32" and doc["parity_gate"]["passed"] is True
