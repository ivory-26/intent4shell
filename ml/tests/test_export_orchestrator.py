"""Offline CPU regression tests for fail-closed export orchestration (Issue #6)."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.src import export_orchestrator as ex  # noqa: E402
from ml.src.contracts_io import load_json, sha256_file, sha256_json  # noqa: E402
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


def test_checkpoint_descriptor_sha_label_and_tokenizer_checks(tmp_path: Path) -> None:
    id2label = dict(load_json(ROOT / "contracts/label_map.json")["id2label"])
    desc = make_descriptor(tmp_path, id2label)
    assert (
        ex.validate_checkpoint_descriptor(desc, expected_id2label=id2label)["model_name"] == "tuned"
    )
    with pytest.raises(ex.ExportOrchestrationError, match="SHA-256 mismatch"):
        ex.validate_checkpoint_descriptor(
            {**desc, "checkpoint_sha256": "0" * 64}, expected_id2label=id2label
        )
    swapped = dict(id2label)
    swapped["0"], swapped["1"] = swapped["1"], swapped["0"]
    with pytest.raises(ex.ExportOrchestrationError, match="77-label"):
        ex.validate_checkpoint_descriptor({**desc, "id2label": swapped}, expected_id2label=id2label)
    (Path(desc["tokenizer_dir"]) / "tokenizer.json").write_text('{"x":1}', encoding="utf-8")
    with pytest.raises(ex.ExportOrchestrationError, match="Tokenizer hash"):
        ex.validate_checkpoint_descriptor(desc, expected_id2label=id2label)


def test_confirmations_and_fixture_gap_closed_before_reads(tmp_path: Path) -> None:
    for flag in (
        "checkpoint_identity_confirmed",
        "model_freeze_confirmed",
        "require_measured_policy",
    ):
        for bad_val in ("false", "0", 1, False, None):
            kwargs = {
                "checkpoint_identity_confirmed": True,
                "model_freeze_confirmed": True,
                "require_measured_policy": True,
            }
            kwargs[flag] = bad_val
            with (
                patch.object(ex, "load_json", side_effect=AssertionError("read too early")),
                pytest.raises(ex.ExportOrchestrationError, match="strictly boolean True"),
            ):
                ex.run_production_export(
                    **kwargs,
                    descriptor={},
                    contract_root=tmp_path,
                    out_dir=tmp_path / "out",
                    policy_fp32_path=tmp_path / "absent",
                    val_eval_inputs={},
                    runtime_oof_provenance=None,
                    git_sha="0" * 40,
                    config_sha256="e" * 64,
                    model_version="tuned-fixture",
                    training_rung=3,
                )
    with pytest.raises(TypeError):
        ex.run_production_export(allow_unverified_logits_fixture=True)  # type: ignore[call-arg]


def test_production_export_replay_bindings_and_fp32_only_vs_fixture(tmp_path: Path) -> None:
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
    val_fp32_only = {"val_ids_fp32": val_ids, "labels": y, "fp32_logits": zf}
    replay_fp32_only = make_replay(
        fp32_bytes=fp32_blob,
        int8_bytes=None,
        val_ids=val_ids,
        labels=y,
        label_map_sha=lm_sha,
        tok_hashes=desc["tokenizer_files_sha256"],
        fp32_logits=zf,
        int8_logits=None,
    )

    out_fp32 = tmp_path / "out_fp32_only"
    res = ex.run_production_export(
        descriptor=desc,
        contract_root=synth_c,
        out_dir=out_fp32,
        checkpoint_identity_confirmed=True,
        model_freeze_confirmed=True,
        policy_fp32_path=pol_fp32,
        val_eval_inputs=val_fp32_only,
        runtime_oof_provenance=None,
        git_sha="0" * 40,
        config_sha256=cfg_sha,
        model_version=model_ver,
        training_rung=3,
        export_fn=make_graph_callback(fp32_blob),
        quantize_fn=None,
        val_replay_provenance=replay_fp32_only,
        approval_record=approval,
        policy_fp32_runtime_record=pol_rt_fp32,
    )
    assert res["provenance"] == "measured" and res["selected_runtime"] == "onnx_fp32"
    assert res["calibration_source"] == "routing_policy.tuned.json"
    am = load_json(out_fp32 / "active_model.json")
    assert (
        am["candidates"]["int8"]["exists"] is False and am["candidates"]["int8"]["metrics"] is None
    )
    assert am["parity_gate"]["macro_f1_drop"] is None and am["parity_gate"]["passed"] is False

    for idx, kw in enumerate(({"bad_sha": True}, {"bad_sig": True})):
        with pytest.raises(ex.ExportOrchestrationError):
            ex.run_production_export(
                descriptor=desc,
                contract_root=synth_c,
                out_dir=tmp_path / f"out_g_{idx}",
                checkpoint_identity_confirmed=True,
                model_freeze_confirmed=True,
                policy_fp32_path=pol_fp32,
                val_eval_inputs=val_fp32_only,
                runtime_oof_provenance=None,
                git_sha="0" * 40,
                config_sha256=cfg_sha,
                model_version=model_ver,
                training_rung=3,
                export_fn=make_graph_callback(fp32_blob, **kw),
                val_replay_provenance=replay_fp32_only,
                approval_record=approval,
                policy_fp32_runtime_record=pol_rt_fp32,
            )

    bad_y = y.copy()
    bad_y[0] = 1
    bad_tok = {**desc["tokenizer_files_sha256"], "tokenizer.json": "0" * 64}
    for name, bad_replay in (
        ("wrong_labels", {**replay_fp32_only, "labels_sha256": sha256_json(bad_y.tolist())}),
        ("bad_tok", {**replay_fp32_only, "tokenizer_files_sha256": bad_tok}),
        ("bad_lm", {**replay_fp32_only, "label_map_sha256": "0" * 64}),
        ("bad_logits", {**replay_fp32_only, "fp32_logits_sha256": sha256_json(zi.tolist())}),
        ("mixed_int8", {**replay_fp32_only, "int8_graph_sha256": int8_sha}),
    ):
        with pytest.raises(ex.ExportOrchestrationError):
            ex.run_production_export(
                descriptor=desc,
                contract_root=synth_c,
                out_dir=tmp_path / f"out_{name}",
                checkpoint_identity_confirmed=True,
                model_freeze_confirmed=True,
                policy_fp32_path=pol_fp32,
                val_eval_inputs=val_fp32_only,
                runtime_oof_provenance=None,
                git_sha="0" * 40,
                config_sha256=cfg_sha,
                model_version=model_ver,
                training_rung=3,
                export_fn=make_graph_callback(fp32_blob),
                val_replay_provenance=bad_replay,
                approval_record=approval,
                policy_fp32_runtime_record=pol_rt_fp32,
            )

    wrong_name_pol = make_policy(
        tmp_path / "wrong_name.json", model_version=model_ver, split_sha=split_sha
    )
    with pytest.raises(ex.ExportOrchestrationError, match="backend load path"):
        ex.run_production_export(
            descriptor=desc,
            contract_root=synth_c,
            out_dir=tmp_path / "out_wn",
            checkpoint_identity_confirmed=True,
            model_freeze_confirmed=True,
            policy_fp32_path=wrong_name_pol,
            val_eval_inputs=val_fp32_only,
            runtime_oof_provenance=None,
            git_sha="0" * 40,
            config_sha256=cfg_sha,
            model_version=model_ver,
            training_rung=3,
            export_fn=make_graph_callback(fp32_blob),
            val_replay_provenance=replay_fp32_only,
            approval_record=approval,
            policy_fp32_runtime_record=make_policy_runtime_rec(
                wrong_name_pol,
                runtime="onnx_fp32",
                model_name="tuned",
                model_version=model_ver,
                model_sha=desc["checkpoint_sha256"],
                graph_sha=fp32_sha,
                split_sha=split_sha,
                oof_sha="1" * 64,
            ),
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
    res_i = ex.run_production_export(
        descriptor=desc,
        contract_root=synth_c,
        out_dir=tmp_path / "out_int8",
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
    )
    assert res_i["selected_runtime"] == "onnx_int8" and res_i["runtime_oof_verified"] is True

    ill_pol = make_policy(
        tmp_path / "ill.json",
        provenance="illustrative",
        split_sha=None,
        model_version="template-v1.0.0",
    )
    res_fix = ex.run_fixture_export_for_tests(
        descriptor=desc,
        contract_root=synth_c,
        out_dir=tmp_path / "out_fix",
        policy_fp32_path=ill_pol,
        val_eval_inputs=val_fp32_only,
        git_sha="0" * 40,
        config_sha256=cfg_sha,
        model_version="tuned-fixture",
        training_rung=3,
        export_fn=make_graph_callback(fp32_blob),
    )
    assert res_fix["provenance"] == "illustrative" and res_fix["selected_runtime"] == "onnx_fp32"


def test_manifest_rejects_traversal_absolute_duplicate_tamper_and_symlink(tmp_path: Path) -> None:
    art = tmp_path / "art"
    art.mkdir()
    real = art / "a.txt"
    real.write_text("hello", encoding="utf-8")
    mp = ex.build_artifact_manifest(art, ["a.txt"])
    assert ex.verify_artifact_manifest(mp, art)["verified_entries"] == 1
    for bad_entry in ("../outside", "/abs/path", "a\\b", "sub/../a.txt"):
        with pytest.raises(ex.ExportOrchestrationError):
            ex.build_artifact_manifest(art, [bad_entry])
    with pytest.raises(ex.ExportOrchestrationError, match="Duplicate"):
        ex.build_artifact_manifest(art, ["a.txt", "a.txt"])
    real.write_text("tampered", encoding="utf-8")
    with pytest.raises(ex.ExportOrchestrationError, match="SHA mismatch"):
        ex.verify_artifact_manifest(mp, art)
    alias = art / "alias.txt"
    try:
        alias.symlink_to(real)
    except (OSError, NotImplementedError):
        pytest.skip("OS requires symlink permission. Run this case on Linux CI.")
    with pytest.raises(ex.ExportOrchestrationError, match="symlink"):
        ex.build_artifact_manifest(art, ["alias.txt"])
    s_man = art / "MANIFEST_SYM.sha256"
    s_man.write_text(f"{sha256_file(real)}  alias.txt\n", encoding="utf-8")
    with pytest.raises(ex.ExportOrchestrationError, match="symlink"):
        ex.verify_artifact_manifest(s_man, art)
