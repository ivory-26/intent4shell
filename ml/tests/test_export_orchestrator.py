"""Offline CPU unit tests for fail-closed export orchestration (Issue #6)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.src.contracts_io import load_json, sha256_file, sha256_json  # noqa: E402
from ml.src.export_orchestrator import (  # noqa: E402
    PINNED_BASE_MODEL,
    PINNED_BASE_REVISION,
    REQUIRED_TOKENIZER_FILES,
    ExportOrchestrationError,
    build_artifact_manifest,
    run_production_export,
    validate_checkpoint_descriptor,
    validate_runtime_oof_provenance,
    verify_artifact_manifest,
    verify_matched_validation_inputs,
)


def _make_descriptor(tmp_path: Path, id2label: dict[str, str]) -> dict:
    ckpt = tmp_path / "model.bin"
    ckpt.write_bytes(b"synthetic-checkpoint-bytes")
    tok_dir = tmp_path / "tokenizer"
    tok_dir.mkdir()
    tok_hashes = {}
    for fname in REQUIRED_TOKENIZER_FILES:
        fp = tok_dir / fname
        fp.write_text("{}", encoding="utf-8")
        tok_hashes[fname] = sha256_file(fp)
    return {
        "model_name": "tuned",
        "base_model": PINNED_BASE_MODEL,
        "base_model_revision": PINNED_BASE_REVISION,
        "checkpoint_path": str(ckpt),
        "checkpoint_sha256": sha256_file(ckpt),
        "tokenizer_dir": str(tok_dir),
        "tokenizer_files_sha256": tok_hashes,
        "id2label": id2label,
    }


def test_checkpoint_descriptor_sha_label_and_tokenizer_checks(tmp_path: Path) -> None:
    id2label = dict(load_json(ROOT / "contracts/label_map.json")["id2label"])
    desc = _make_descriptor(tmp_path, id2label)
    ok = validate_checkpoint_descriptor(desc, expected_id2label=id2label)
    assert ok["model_name"] == "tuned"

    # Bad checkpoint SHA rejected BEFORE deserialization.
    with pytest.raises(ExportOrchestrationError, match="SHA-256 mismatch"):
        validate_checkpoint_descriptor(
            {**desc, "checkpoint_sha256": "0" * 64}, expected_id2label=id2label
        )

    # Swapped 77-label order rejected.
    swapped = dict(id2label)
    swapped["0"], swapped["1"] = swapped["1"], swapped["0"]
    with pytest.raises(ExportOrchestrationError, match="77-label"):
        validate_checkpoint_descriptor({**desc, "id2label": swapped}, expected_id2label=id2label)

    # Wrong revision rejected.
    with pytest.raises(ExportOrchestrationError, match="revision"):
        validate_checkpoint_descriptor(
            {**desc, "base_model_revision": "bad"}, expected_id2label=id2label
        )

    # Tampered tokenizer file rejected.
    (Path(desc["tokenizer_dir"]) / "tokenizer.json").write_text(
        '{"tampered":true}', encoding="utf-8"
    )
    with pytest.raises(ExportOrchestrationError, match="Tokenizer hash"):
        validate_checkpoint_descriptor(desc, expected_id2label=id2label)


def test_runtime_oof_provenance_and_manifest_verification(tmp_path: Path) -> None:
    oof = tmp_path / "int8_oof.npz"
    oof.write_bytes(b"synthetic-oof-bytes")
    oof_sha = sha256_file(oof)
    prov = {
        "runtime": "onnx_int8",
        "split": "train_fit",
        "n_folds": 5,
        "n_rows": 9003,
        "model_sha256": "a" * 64,
        "graph_sha256": "b" * 64,
        "policy_sha256": "c" * 64,
        "split_manifest_sha256": "d" * 64,
        "oof_artifact_path": str(oof),
        "oof_artifact_sha256": oof_sha,
    }
    assert validate_runtime_oof_provenance(
        prov,
        expected_model_sha256="a" * 64,
        expected_graph_sha256="b" * 64,
        expected_policy_sha256="c" * 64,
        expected_split_manifest_sha256="d" * 64,
    )
    # Self-declared verified boolean without bound artifact MUST fail!
    assert not validate_runtime_oof_provenance(
        {"verified": True, "runtime": "onnx_int8", "split": "train_fit"},
        expected_model_sha256="a" * 64,
        expected_graph_sha256="b" * 64,
        expected_policy_sha256="c" * 64,
        expected_split_manifest_sha256="d" * 64,
    )

    # Manifest build + verify + tamper detection.
    art = tmp_path / "art"
    art.mkdir()
    (art / "a.txt").write_text("hello", encoding="utf-8")
    mp = build_artifact_manifest(art, ["a.txt"])
    assert verify_artifact_manifest(mp, art)["verified_entries"] == 1
    (art / "a.txt").write_text("tampered", encoding="utf-8")
    with pytest.raises(ExportOrchestrationError, match="SHA mismatch"):
        verify_artifact_manifest(mp, art)


def test_matched_val_inputs_and_orchestrator_fail_closed_fallback(tmp_path: Path) -> None:
    id2label = dict(load_json(ROOT / "contracts/label_map.json")["id2label"])
    desc = _make_descriptor(tmp_path, id2label)
    pol_path = ROOT / "contracts/routing_policy.json"

    ids = [f"banking77:val:{i:04d}" for i in range(4)]
    z = np.zeros((4, 77), dtype=np.float64)
    z[:, 0] = 5.0
    y = np.zeros(4, dtype=np.int64)
    with pytest.raises(ExportOrchestrationError, match="ID order"):
        verify_matched_validation_inputs(
            val_ids_fp32=ids,
            val_ids_int8=list(reversed(ids)),
            labels=y,
            fp32_logits=z,
            int8_logits=z,
            expected_val_ids_sha256=sha256_json(ids),
        )

    # Fail closed before any export when confirmations are False!
    out_dir = tmp_path / "export_out"
    val_payload = {
        "val_ids_fp32": ids,
        "val_ids_int8": ids,
        "labels": y,
        "fp32_logits": z,
        "int8_logits": z,
    }
    with pytest.raises(ExportOrchestrationError, match="checkpoint_identity_confirmed"):
        run_production_export(
            descriptor=desc,
            contract_root=ROOT / "contracts",
            out_dir=out_dir,
            checkpoint_identity_confirmed=False,
            model_freeze_confirmed=True,
            policy_fp32_path=pol_path,
            val_eval_inputs=val_payload,
            runtime_oof_provenance=None,
            git_sha="0" * 40,
            config_sha256="e" * 64,
            model_version="tuned-fixture",
            training_rung=3,
        )
    assert not out_dir.exists()

    # With synthetic contract matching `ids`, missing runtime OOF falls back safely to onnx_fp32!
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
    import json

    (synth_c / "splits.json").write_text(json.dumps(sp), encoding="utf-8")

    def _fake_export(_ckpt: Path, dst: Path) -> dict:
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(b"fp32-bytes")
        return {"head_check": {"passed": True}}

    def _fake_quant(_src: Path, dst: Path) -> dict:
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(b"int8-bytes")
        return {"head_check": {"passed": True}}

    res = run_production_export(
        descriptor=desc,
        contract_root=synth_c,
        out_dir=out_dir,
        checkpoint_identity_confirmed=True,
        model_freeze_confirmed=True,
        policy_fp32_path=pol_path,
        val_eval_inputs=val_payload,
        runtime_oof_provenance=None,
        git_sha="0" * 40,
        config_sha256="e" * 64,
        model_version="tuned-fixture",
        training_rung=3,
        export_fn=_fake_export,
        quantize_fn=_fake_quant,
    )
    assert res["selected_runtime"] == "onnx_fp32"
    assert res["runtime_oof_verified"] is False
    assert (out_dir / "MANIFEST.sha256").is_file()
    assert (out_dir / "active_model.json").is_file()
