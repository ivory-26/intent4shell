"""Offline CPU regression tests for fail-closed export orchestration (Issue #6)."""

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

from ml.src import export_orchestrator as ex  # noqa: E402
from ml.src.contracts_io import load_json, sha256_file, sha256_json  # noqa: E402


def _make_descriptor(tmp_path: Path, id2label: dict[str, str]) -> dict:
    ckpt = tmp_path / "model.bin"
    ckpt.write_bytes(b"synthetic-checkpoint-bytes")
    tok_dir = tmp_path / "tokenizer"
    tok_dir.mkdir(exist_ok=True)
    tok_hashes = {}
    for fname in ex.REQUIRED_TOKENIZER_FILES:
        fp = tok_dir / fname
        fp.write_text("{}", encoding="utf-8")
        tok_hashes[fname] = sha256_file(fp)
    return {
        "model_name": "tuned",
        "base_model": ex.PINNED_BASE_MODEL,
        "base_model_revision": ex.PINNED_BASE_REVISION,
        "checkpoint_path": str(ckpt),
        "checkpoint_sha256": sha256_file(ckpt),
        "tokenizer_dir": str(tok_dir),
        "tokenizer_files_sha256": tok_hashes,
        "id2label": id2label,
    }


def _make_valid_oof_npz(
    path: Path,
    label_names: list[str],
    *,
    n_rows: int = 20,
    nan_logits: bool = False,
    dup_id: bool = False,
    swap_fold: bool = False,
    bad_class_order: bool = False,
) -> tuple[str, dict[str, str], list[str]]:
    ids = [f"banking77:train:{i:05d}" for i in range(n_rows)]
    if dup_id:
        ids[1] = ids[0]
    folds = np.arange(n_rows, dtype=np.int64) % 5
    fold_hashes = {
        str(k): sha256_json([ids[i] for i in range(n_rows) if int(folds[i]) == k]) for k in range(5)
    }
    if swap_fold:
        folds[0], folds[1] = folds[1], folds[0]
    z = np.zeros((n_rows, 77), dtype=np.float32)
    z[:, 0] = 3.0
    if nan_logits:
        z[0, 0] = np.nan
    y = np.arange(n_rows, dtype=np.int64) % 77
    names = list(label_names)
    if bad_class_order:
        names[0], names[1] = names[1], names[0]
    np.savez(path, logits=z, labels=y, ids=np.array(ids), folds=folds, label_names=np.array(names))
    return sha256_json(ids), fold_hashes, ids


def _make_policy(
    path: Path, *, provenance: str = "measured", temp: float = 0.5, runtime: str | None = None
) -> Path:
    doc = load_json(ROOT / "contracts/routing_policy.json")
    doc["provenance"] = provenance
    doc["calibration"]["temperature"] = temp
    doc["calibration"]["fit_split"] = "train_fit"
    doc["oos_guardrail"]["energy_threshold"] = -4.0
    if runtime is not None:
        doc["runtime"] = runtime
    path.write_text(json.dumps(doc), encoding="utf-8")
    return path


def test_checkpoint_descriptor_sha_label_and_tokenizer_checks(tmp_path: Path) -> None:
    id2label = dict(load_json(ROOT / "contracts/label_map.json")["id2label"])
    desc = _make_descriptor(tmp_path, id2label)
    ok = ex.validate_checkpoint_descriptor(desc, expected_id2label=id2label)
    assert ok["model_name"] == "tuned"

    with pytest.raises(ex.ExportOrchestrationError, match="SHA-256 mismatch"):
        ex.validate_checkpoint_descriptor(
            {**desc, "checkpoint_sha256": "0" * 64}, expected_id2label=id2label
        )
    swapped = dict(id2label)
    swapped["0"], swapped["1"] = swapped["1"], swapped["0"]
    with pytest.raises(ex.ExportOrchestrationError, match="77-label"):
        ex.validate_checkpoint_descriptor({**desc, "id2label": swapped}, expected_id2label=id2label)
    with pytest.raises(ex.ExportOrchestrationError, match="revision"):
        ex.validate_checkpoint_descriptor(
            {**desc, "base_model_revision": "bad"}, expected_id2label=id2label
        )
    (Path(desc["tokenizer_dir"]) / "tokenizer.json").write_text('{"x":1}', encoding="utf-8")
    with pytest.raises(ex.ExportOrchestrationError, match="Tokenizer hash"):
        ex.validate_checkpoint_descriptor(desc, expected_id2label=id2label)


def test_confirmations_reject_non_booleans_before_any_reads(tmp_path: Path) -> None:
    for flag in ("checkpoint_identity_confirmed", "model_freeze_confirmed"):
        for bad_val in ("false", "0", 1, None):
            kwargs = {"checkpoint_identity_confirmed": True, "model_freeze_confirmed": True}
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
                    model_version="fixture",
                    training_rung=3,
                )
            assert not (tmp_path / "out").exists()


def test_runtime_oof_rejects_garbage_and_bad_archives_and_accepts_valid_npz(tmp_path: Path) -> None:
    lm = load_json(ROOT / "contracts/label_map.json")["id2label"]
    label_names = [lm[str(i)] for i in range(77)]
    anchors = {
        "model_sha256": "a" * 64,
        "graph_sha256": "b" * 64,
        "policy_sha256": "c" * 64,
        "split_manifest_sha256": "d" * 64,
    }
    expected = {f"expected_{k}": v for k, v in anchors.items()}
    fold_ckpts = {str(k): f"{k + 1}" * 64 for k in range(5)}
    fold_graphs = {str(k): f"{k + 2}" * 64 for k in range(5)}

    # Garbage & empty bytes MUST fail even with matching SHA-256!
    bad = tmp_path / "bad.npz"
    for blob in (b"synthetic-oof-bytes", b""):
        bad.write_bytes(blob)
        ev = {
            **anchors,
            "runtime": "onnx_int8",
            "split": "train_fit",
            "n_rows": 20,
            "n_folds": 5,
            "fold_checkpoint_sha256s": fold_ckpts,
            "fold_graph_sha256s": fold_graphs,
            "oof_artifact_path": str(bad),
            "oof_artifact_sha256": sha256_file(bad),
        }
        assert ex.validate_runtime_oof_provenance(ev, expected_n_rows=20, **expected) is False

    # Valid synthetic 5-fold NPZ passes positive control!
    good_npz = tmp_path / "good.npz"
    fit_sha, fold_hashes, _ids = _make_valid_oof_npz(good_npz, label_names, n_rows=20)
    good_ev = {
        **anchors,
        "runtime": "onnx_int8",
        "split": "train_fit",
        "n_rows": 20,
        "n_folds": 5,
        "fold_checkpoint_sha256s": fold_ckpts,
        "fold_graph_sha256s": fold_graphs,
        "oof_artifact_path": str(good_npz),
        "oof_artifact_sha256": sha256_file(good_npz),
    }
    assert ex.validate_runtime_oof_provenance(
        good_ev,
        expected_n_rows=20,
        expected_train_fit_ids_sha256=fit_sha,
        expected_fold_ids_sha256=fold_hashes,
        expected_label_names=label_names,
        **expected,
    )

    # Missing fold digest map fails.
    assert not ex.validate_runtime_oof_provenance(
        {**good_ev, "fold_graph_sha256s": {"0": "2" * 64}},
        expected_n_rows=20,
        **expected,
    )

    # Corrupt NPZ variants: NaN logits, duplicate ID, swapped fold, bad class order!
    for idx, kw in enumerate(
        (
            {"nan_logits": True},
            {"dup_id": True},
            {"swap_fold": True},
            {"bad_class_order": True},
        )
    ):
        vp = tmp_path / f"v_{idx}.npz"
        _make_valid_oof_npz(vp, label_names, n_rows=20, **kw)
        ev = {**good_ev, "oof_artifact_path": str(vp), "oof_artifact_sha256": sha256_file(vp)}
        assert not ex.validate_runtime_oof_provenance(
            ev,
            expected_n_rows=20,
            expected_train_fit_ids_sha256=fit_sha,
            expected_fold_ids_sha256=fold_hashes,
            expected_label_names=label_names,
            **expected,
        )


def test_manifest_rejects_traversal_absolute_duplicate_and_tamper(tmp_path: Path) -> None:
    art = tmp_path / "art"
    art.mkdir()
    (art / "a.txt").write_text("hello", encoding="utf-8")
    mp = ex.build_artifact_manifest(art, ["a.txt"])
    assert ex.verify_artifact_manifest(mp, art)["verified_entries"] == 1
    for bad_entry in ("../outside", "/abs/path", "a\\b", "sub/../a.txt"):
        with pytest.raises(ex.ExportOrchestrationError):
            ex.build_artifact_manifest(art, [bad_entry])
    with pytest.raises(ex.ExportOrchestrationError, match="Duplicate"):
        ex.build_artifact_manifest(art, ["a.txt", "a.txt"])
    (art / "a.txt").write_text("tampered", encoding="utf-8")
    with pytest.raises(ex.ExportOrchestrationError, match="SHA mismatch"):
        ex.verify_artifact_manifest(mp, art)


def test_orchestrator_replay_binding_policy_provenance_and_fp32_only(tmp_path: Path) -> None:
    id2label = dict(load_json(ROOT / "contracts/label_map.json")["id2label"])
    desc = _make_descriptor(tmp_path, id2label)
    ids = [f"banking77:val:{i:04d}" for i in range(4)]
    zf = np.zeros((4, 77), dtype=np.float64)
    zf[:, 0] = 5.0
    zi = zf.copy()
    zi[0, 1] = 0.5
    y = np.zeros(4, dtype=np.int64)
    val_payload = {
        "val_ids_fp32": ids,
        "val_ids_int8": ids,
        "labels": y,
        "fp32_logits": zf,
        "int8_logits": zi,
    }
    synth_c = tmp_path / "contracts"
    (synth_c / "schemas").mkdir(parents=True)
    for fn in ("label_map.json", "queue_map.json"):
        (synth_c / fn).write_text(
            (ROOT / "contracts" / fn).read_text(encoding="utf-8"), encoding="utf-8"
        )
    (synth_c / "schemas/active_model.schema.json").write_text(
        (ROOT / "contracts/schemas/active_model.schema.json").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    sp = load_json(ROOT / "contracts/splits.json")
    sp["roles"]["val"]["ids_sha256"] = sha256_json(ids)
    (synth_c / "splits.json").write_text(json.dumps(sp), encoding="utf-8")

    # Illustrative policy rejected when require_measured_policy=True!
    ill_pol = _make_policy(tmp_path / "ill.json", provenance="illustrative")
    out_ill = tmp_path / "out_ill"
    with pytest.raises(ex.ExportOrchestrationError, match="illustrative template rejected"):
        ex.run_production_export(
            descriptor=desc,
            contract_root=synth_c,
            out_dir=out_ill,
            checkpoint_identity_confirmed=True,
            model_freeze_confirmed=True,
            policy_fp32_path=ill_pol,
            val_eval_inputs=val_payload,
            runtime_oof_provenance=None,
            git_sha="0" * 40,
            config_sha256="e" * 64,
            model_version="tuned-fixture",
            training_rung=3,
        )
    assert not out_ill.exists()

    # Measured policy + missing INT8 file falls back cleanly to FP32 listing ONLY existing files!
    meas_pol = _make_policy(tmp_path / "fp32_pol.json", provenance="measured", temp=0.5)
    out_dir = tmp_path / "out_fp32_only"

    def _fake_export(_ckpt: Path, dst: Path) -> dict:
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(b"fp32-bytes")
        return {"head_check": {"passed": True}}

    def _fake_quant_missing(_src: Path, _dst: Path) -> dict:
        return {"head_check": {"passed": False}}

    # Swapped logits binding rejected and stage dir cleaned up!
    with pytest.raises(ex.ExportOrchestrationError, match="not bound"):
        ex.run_production_export(
            descriptor=desc,
            contract_root=synth_c,
            out_dir=out_dir,
            checkpoint_identity_confirmed=True,
            model_freeze_confirmed=True,
            policy_fp32_path=meas_pol,
            val_eval_inputs=val_payload,
            runtime_oof_provenance=None,
            git_sha="0" * 40,
            config_sha256="e" * 64,
            model_version="tuned-fixture",
            training_rung=3,
            export_fn=_fake_export,
            quantize_fn=_fake_quant_missing,
            val_replay_provenance={
                "fp32_graph_sha256": "0" * 64,
                "int8_graph_sha256": "",
                "val_ids_sha256": sha256_json(ids),
                "fp32_logits_sha256": sha256_json(zi.tolist()),  # swapped!
                "int8_logits_sha256": sha256_json(zf.tolist()),
            },
        )
    assert not out_dir.exists()

    # Valid fixture fallback (FP32 only, no placeholder INT8 file in MANIFEST.sha256).
    res = ex.run_production_export(
        descriptor=desc,
        contract_root=synth_c,
        out_dir=out_dir,
        checkpoint_identity_confirmed=True,
        model_freeze_confirmed=True,
        policy_fp32_path=meas_pol,
        val_eval_inputs=val_payload,
        runtime_oof_provenance=None,
        git_sha="0" * 40,
        config_sha256="e" * 64,
        model_version="tuned-fixture",
        training_rung=3,
        export_fn=_fake_export,
        quantize_fn=_fake_quant_missing,
        allow_unverified_logits_fixture=True,
        require_measured_policy=True,
    )
    assert res["selected_runtime"] == "onnx_fp32"
    assert res["calibration_source"] == "fp32_pol.json"
    man_text = (out_dir / "MANIFEST.sha256").read_text(encoding="utf-8")
    assert "onnx/model_fp32.onnx" in man_text
    assert "onnx/model_int8.onnx" not in man_text
    assert (
        ex.verify_artifact_manifest(out_dir / "MANIFEST.sha256", out_dir)["verified_entries"] == 5
    )

    # Non-boolean head_check["passed"] = 1 MUST fail closed!
    out_nb = tmp_path / "out_nb"
    with pytest.raises(ex.ExportOrchestrationError, match="FP32 classifier head"):
        ex.run_production_export(
            descriptor=desc,
            contract_root=synth_c,
            out_dir=out_nb,
            checkpoint_identity_confirmed=True,
            model_freeze_confirmed=True,
            policy_fp32_path=meas_pol,
            val_eval_inputs=val_payload,
            runtime_oof_provenance=None,
            git_sha="0" * 40,
            config_sha256="e" * 64,
            model_version="tuned-fixture",
            training_rung=3,
            export_fn=lambda _c, d: (
                d.parent.mkdir(parents=True, exist_ok=True),
                d.write_bytes(b"x"),
                {"head_check": {"passed": 1}},
            )[2],
            quantize_fn=_fake_quant_missing,
            allow_unverified_logits_fixture=True,
        )
    assert not out_nb.exists()
