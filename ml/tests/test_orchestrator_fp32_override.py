"""Regression test: maintainer runtime_override='onnx_fp32' flows through export orchestration."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.src import export_orchestrator as ex  # noqa: E402
from ml.src.contracts_io import load_json, sha256_file  # noqa: E402
from ml.tests.export_test_helpers import (  # noqa: E402
    make_approval,
    make_contracts,
    make_descriptor,
    make_five_fold_oof_bundle,
    make_graph_callback,
    make_policy,
    make_policy_runtime_rec,
    make_replay,
)


def test_run_production_export_honors_fp32_override_when_int8_passes(tmp_path: Path) -> None:
    """When INT8 passes parity and has verified OOF calibration, override still picks FP32."""
    id2label = dict(load_json(ROOT / "contracts/label_map.json")["id2label"])
    label_names = [id2label[str(i)] for i in range(77)]
    desc = make_descriptor(tmp_path, id2label, fold=1)
    val_ids = [f"banking77:val:{i:04d}" for i in range(4)]
    oof_ids = [f"banking77:train:{i:05d}" for i in range(ex.EXPECTED_OOF_ROWS)]
    folds = np.arange(ex.EXPECTED_OOF_ROWS, dtype=np.int64) % 5
    synth_c, sp = make_contracts(tmp_path, val_ids, oof_ids, folds)
    lm_sha = sha256_file(synth_c / "label_map.json")
    split_sha = sp["split_manifest_sha256"]
    cfg_sha, model_ver = "e" * 64, "tuned-rung3-synth"
    zf = np.zeros((4, 77), dtype=np.float64)
    zf[:, 0] = 5.0
    zi = zf.copy()
    zi[0, 1] = 0.4
    y = np.zeros(4, dtype=np.int64)
    fp32_blob, int8_blob = b"staged-fp32-graph", b"staged-int8-graph"
    fp32_sha = hashlib.sha256(fp32_blob).hexdigest()
    int8_sha = hashlib.sha256(int8_blob).hexdigest()
    approval = make_approval(
        desc,
        model_version=model_ver,
        training_rung=3,
        label_map_sha=lm_sha,
        split_sha=split_sha,
        config_sha=cfg_sha,
    )
    pol_fp32 = make_policy(
        tmp_path / "fp32_dir/routing_policy.tuned.json",
        model_version=model_ver,
        split_sha=split_sha,
    )
    pol_rt_fp32 = make_policy_runtime_rec(
        pol_fp32,
        runtime="onnx_fp32",
        model_name="tuned",
        model_version=model_ver,
        model_sha=desc["checkpoint_sha256"],
        graph_sha=fp32_sha,
        split_sha=split_sha,
        oof_sha="1" * 64,
    )
    pol_int8 = make_policy(
        tmp_path / "int8_dir/routing_policy.tuned.json",
        model_version=model_ver,
        split_sha=split_sha,
    )
    oof_prov, _fit_sha, _fold_hashes, labels_by_id, _pooled = make_five_fold_oof_bundle(
        tmp_path / "oof_bundle",
        label_names,
        serving_fold=1,
        serving_ckpt_sha=desc["checkpoint_sha256"],
        serving_graph_sha=int8_sha,
        n_rows=ex.EXPECTED_OOF_ROWS,
    )
    oof_prov["policy_sha256"] = sha256_file(pol_int8)
    oof_prov["split_manifest_sha256"] = split_sha
    pol_rt_int8 = make_policy_runtime_rec(
        pol_int8,
        runtime="onnx_int8",
        model_name="tuned",
        model_version=model_ver,
        model_sha=desc["checkpoint_sha256"],
        graph_sha=int8_sha,
        split_sha=split_sha,
        oof_sha=oof_prov["oof_artifact_sha256"],
    )

    reason = "maintainer_approved_fp32_for_high_risk_safety"
    res = ex.run_production_export(
        descriptor=desc,
        contract_root=synth_c,
        out_dir=tmp_path / "out_override",
        checkpoint_identity_confirmed=True,
        model_freeze_confirmed=True,
        policy_fp32_path=pol_fp32,
        policy_int8_path=pol_int8,
        val_eval_inputs={
            "val_ids_fp32": val_ids,
            "val_ids_int8": val_ids,
            "labels": y,
            "fp32_logits": zf,
            "int8_logits": zi,
        },
        runtime_oof_provenance=oof_prov,
        git_sha="0" * 40,
        config_sha256=cfg_sha,
        model_version=model_ver,
        training_rung=3,
        export_fn=make_graph_callback(fp32_blob),
        quantize_fn=make_graph_callback(int8_blob),
        val_replay_provenance=make_replay(
            fp32_bytes=fp32_blob,
            int8_bytes=int8_blob,
            val_ids=val_ids,
            labels=y,
            label_map_sha=lm_sha,
            tok_hashes=desc["tokenizer_files_sha256"],
            fp32_logits=zf,
            int8_logits=zi,
        ),
        approval_record=approval,
        policy_fp32_runtime_record=pol_rt_fp32,
        policy_int8_runtime_record=pol_rt_int8,
        supervised_labels_by_id=labels_by_id,
        runtime_override="onnx_fp32",
        runtime_override_reason=reason,
    )
    assert res["selected_runtime"] == "onnx_fp32"
    assert res["fallback_reason"] == reason
    assert res["calibration_source"] == "routing_policy.tuned.json"
    am = load_json(tmp_path / "out_override/active_model.json")
    assert am["selected_runtime"] == "onnx_fp32"
    assert am["parity_gate"]["passed"] is True
    assert am["candidates"]["int8"]["exists"] is True


def test_run_production_export_rejects_invalid_runtime_override(tmp_path: Path) -> None:
    """Unsupported runtime_override values fail closed."""
    id2label = dict(load_json(ROOT / "contracts/label_map.json")["id2label"])
    desc = make_descriptor(tmp_path, id2label, fold=1)
    val_ids = [f"banking77:val:{i:04d}" for i in range(4)]
    oof_ids = [f"banking77:train:{i:05d}" for i in range(ex.EXPECTED_OOF_ROWS)]
    folds = np.arange(ex.EXPECTED_OOF_ROWS, dtype=np.int64) % 5
    synth_c, sp = make_contracts(tmp_path, val_ids, oof_ids, folds)
    lm_sha = sha256_file(synth_c / "label_map.json")
    split_sha = sp["split_manifest_sha256"]
    cfg_sha, model_ver = "e" * 64, "tuned-rung3-synth"
    zf = np.zeros((4, 77), dtype=np.float64)
    zf[:, 0] = 5.0
    y = np.zeros(4, dtype=np.int64)
    fp32_blob = b"staged-fp32-graph"
    fp32_sha = hashlib.sha256(fp32_blob).hexdigest()
    pol_fp32 = make_policy(
        tmp_path / "fp32_dir/routing_policy.tuned.json",
        model_version=model_ver,
        split_sha=split_sha,
    )
    with pytest.raises((ValueError, ex.ExportOrchestrationError), match="runtime_override"):
        ex.run_production_export(
            descriptor=desc,
            contract_root=synth_c,
            out_dir=tmp_path / "out_bad_override",
            checkpoint_identity_confirmed=True,
            model_freeze_confirmed=True,
            policy_fp32_path=pol_fp32,
            val_eval_inputs={"val_ids_fp32": val_ids, "labels": y, "fp32_logits": zf},
            runtime_oof_provenance=None,
            git_sha="0" * 40,
            config_sha256=cfg_sha,
            model_version=model_ver,
            training_rung=3,
            export_fn=make_graph_callback(fp32_blob),
            val_replay_provenance=make_replay(
                fp32_bytes=fp32_blob,
                int8_bytes=None,
                val_ids=val_ids,
                labels=y,
                label_map_sha=lm_sha,
                tok_hashes=desc["tokenizer_files_sha256"],
                fp32_logits=zf,
                int8_logits=None,
            ),
            approval_record=make_approval(
                desc,
                model_version=model_ver,
                training_rung=3,
                label_map_sha=lm_sha,
                split_sha=split_sha,
                config_sha=cfg_sha,
            ),
            policy_fp32_runtime_record=make_policy_runtime_rec(
                pol_fp32,
                runtime="onnx_fp32",
                model_name="tuned",
                model_version=model_ver,
                model_sha=desc["checkpoint_sha256"],
                graph_sha=fp32_sha,
                split_sha=split_sha,
                oof_sha="1" * 64,
            ),
            runtime_override="tensorrt_fp16",
        )
