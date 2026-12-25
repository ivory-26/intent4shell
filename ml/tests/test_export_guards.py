"""Offline CPU regression tests for export_guards approval, policy, runtime, and 5-fold linkage."""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.src import export_guards as eg  # noqa: E402
from ml.src import export_orchestrator as ex  # noqa: E402
from ml.src.contracts_io import load_json, sha256_file  # noqa: E402
from ml.tests.export_test_helpers import (  # noqa: E402
    make_approval,
    make_descriptor,
    make_five_fold_oof_bundle,
    make_policy,
    make_policy_runtime_rec,
)


def test_approval_record_positive_and_negative_matrix(tmp_path: Path) -> None:
    id2label = dict(load_json(ROOT / "contracts/label_map.json")["id2label"])
    desc = make_descriptor(tmp_path, id2label)
    lm_sha = sha256_file(ROOT / "contracts/label_map.json")
    app = make_approval(
        desc,
        model_version="tuned-r3",
        training_rung=3,
        label_map_sha=lm_sha,
        split_sha="d" * 64,
        config_sha="e" * 64,
    )
    res = eg.validate_approved_run_record(
        app,
        descriptor=desc,
        expected_model_version="tuned-r3",
        expected_training_rung=3,
        expected_label_map_sha256=lm_sha,
        expected_split_manifest_sha256="d" * 64,
        expected_config_sha256="e" * 64,
    )
    assert res["fold"] == 1
    for key, bad_val in (
        ("status", "pending"),
        ("approved_by", ""),
        ("model_name", "baseline"),
        ("model_version", "tuned-wrong"),
        ("training_rung", True),
        ("fold", 4),
        ("run_key", "other"),
        ("selection", "validation_nll"),
        ("epochs_completed", 2),
        ("checkpoint_sha256", "0" * 64),
        ("config_sha256", "0" * 64),
        ("split_manifest_sha256", "0" * 64),
        ("label_map_sha256", "0" * 64),
        ("base_model_revision", "bad"),
    ):
        with pytest.raises(eg.ExportGuardError):
            eg.validate_approved_run_record(
                {**app, key: bad_val},
                descriptor=desc,
                expected_model_version="tuned-r3",
                expected_training_rung=3,
                expected_label_map_sha256=lm_sha,
                expected_split_manifest_sha256="d" * 64,
                expected_config_sha256="e" * 64,
            )


def test_policy_schema_and_runtime_record_negative_matrix(tmp_path: Path) -> None:
    schema_p = ROOT / "contracts/schemas/routing_policy.schema.json"
    bad_rt_pol = load_json(make_policy(tmp_path / "rt.json", runtime="onnx_int8"))
    with pytest.raises(eg.ExportGuardError, match="schema error"):
        eg.validate_policy_document_strict(bad_rt_pol, schema_path=schema_p, field="p")

    for kw in (
        {"model_version": "baseline-r0"},
        {"split_sha": "0" * 64},
        {"fit_source": "val"},
        {"energy_temp": 2.0},
        {"energy_q": 0.90},
        {"bad_tier_order": True},
        {"provenance": "illustrative"},
    ):
        pol = load_json(make_policy(tmp_path / "bad_p.json", **kw))
        with pytest.raises(eg.ExportGuardError):
            eg.validate_policy_document_strict(
                pol,
                schema_path=schema_p,
                field="p",
                expected_model_name="tuned",
                expected_model_version="tuned-rung3-synth",
                expected_split_manifest_sha256="d" * 64,
            )

    pol_path = make_policy(tmp_path / "routing_policy.tuned.json")
    rec = make_policy_runtime_rec(
        pol_path,
        runtime="onnx_fp32",
        model_name="tuned",
        model_version="tuned-rung3-synth",
        model_sha="a" * 64,
        graph_sha="b" * 64,
        split_sha="d" * 64,
        oof_sha="1" * 64,
    )
    assert (
        eg.validate_policy_runtime_record(
            rec,
            policy_path=pol_path,
            expected_runtime="onnx_fp32",
            expected_model_name="tuned",
            expected_model_version="tuned-rung3-synth",
            expected_model_sha256="a" * 64,
            expected_graph_sha256="b" * 64,
            expected_split_manifest_sha256="d" * 64,
            expected_oof_sha256="1" * 64,
        )["runtime"]
        == "onnx_fp32"
    )
    for key, bad_val in (
        ("policy_sha256", "0" * 64),
        ("runtime", "onnx_int8"),
        ("model_name", "baseline"),
        ("model_version", "tuned-other"),
        ("model_sha256", "0" * 64),
        ("graph_sha256", "0" * 64),
        ("split_manifest_sha256", "0" * 64),
        ("provenance", "illustrative"),
    ):
        with pytest.raises(eg.ExportGuardError):
            eg.validate_policy_runtime_record(
                {**rec, key: bad_val},
                policy_path=pol_path,
                expected_runtime="onnx_fp32",
                expected_model_name="tuned",
                expected_model_version="tuned-rung3-synth",
                expected_model_sha256="a" * 64,
                expected_graph_sha256="b" * 64,
                expected_split_manifest_sha256="d" * 64,
                expected_oof_sha256="1" * 64,
            )


def test_five_fold_oof_linkage_negative_mutations(tmp_path: Path) -> None:
    id2label = dict(load_json(ROOT / "contracts/label_map.json")["id2label"])
    label_names = [id2label[str(i)] for i in range(77)]
    srv_ckpt, srv_graph = "a" * 64, "b" * 64
    prov, fit_sha, fold_hashes, labels_by_id, _ = make_five_fold_oof_bundle(
        tmp_path / "oof",
        label_names,
        serving_fold=1,
        serving_ckpt_sha=srv_ckpt,
        serving_graph_sha=srv_graph,
    )
    prov["policy_sha256"] = "c" * 64
    prov["split_manifest_sha256"] = "d" * 64
    kw = dict(
        expected_model_sha256=srv_ckpt,
        expected_graph_sha256=srv_graph,
        expected_policy_sha256="c" * 64,
        expected_split_manifest_sha256="d" * 64,
        expected_train_fit_ids_sha256=fit_sha,
        expected_fold_ids_sha256=fold_hashes,
        expected_label_names=label_names,
        expected_n_rows=20,
        expected_serving_fold=1,
        expected_supervised_labels_by_id=labels_by_id,
    )
    assert ex.validate_runtime_oof_provenance(prov, **kw) is True
    for mut in ("drop_fr", "dup_ckpt", "dup_graph", "dup_run_key", "bad_label"):
        p_mut = copy.deepcopy(prov)
        kw_mut = dict(kw)
        if mut == "drop_fr":
            p_mut.pop("fold_records")
        elif mut == "dup_ckpt":
            p_mut["fold_checkpoint_sha256s"]["0"] = srv_ckpt
            p_mut["fold_records"]["0"]["checkpoint_sha256"] = srv_ckpt
        elif mut == "dup_graph":
            p_mut["fold_graph_sha256s"]["2"] = srv_graph
            p_mut["fold_records"]["2"]["graph_sha256"] = srv_graph
        elif mut == "dup_run_key":
            p_mut["fold_records"]["0"]["run_key"] = p_mut["fold_records"]["1"]["run_key"]
        elif mut == "bad_label":
            bad_lbl = dict(labels_by_id)
            k0 = next(iter(bad_lbl))
            bad_lbl[k0] = (bad_lbl[k0] + 1) % 77
            kw_mut["expected_supervised_labels_by_id"] = bad_lbl
        assert ex.validate_runtime_oof_provenance(p_mut, **kw_mut) is False

    bad_npz = tmp_path / "bad.npz"
    for blob in (b"synthetic-oof-bytes", b""):
        bad_npz.write_bytes(blob)
        assert (
            ex.validate_runtime_oof_provenance(
                {
                    **prov,
                    "oof_artifact_path": str(bad_npz),
                    "oof_artifact_sha256": sha256_file(bad_npz),
                },
                **kw,
            )
            is False
        )
