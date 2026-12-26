"""Tests for lazy ONNX/ORT staged-graph verifier, INT8 label anchor, adapters, and CLI (Issue #6)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.src import export_cli  # noqa: E402
from ml.src import export_graph_check as egc  # noqa: E402
from ml.src import export_staging as est  # noqa: E402
from ml.src.contracts_io import load_json, sha256_file  # noqa: E402

HAS_ONNX_STACK = all(
    importlib.util.find_spec(p) is not None
    for p in ("torch", "transformers", "onnx", "onnxruntime")
)


def test_staged_onnx_verifier_rejects_missing_and_fake_bytes(tmp_path: Path) -> None:
    missing = tmp_path / "missing.onnx"
    with pytest.raises(egc.StagedGraphError, match="missing or symlink"):
        egc.verify_staged_onnx_file(missing)

    fake = tmp_path / "fake.onnx"
    fake.write_bytes(b"not-a-real-onnx-protobuf")
    fake_sha = sha256_file(fake)
    with pytest.raises(egc.StagedGraphError):
        egc.verify_staged_onnx_file(fake, expected_graph_sha256=fake_sha)

    with pytest.raises(egc.StagedGraphError, match="SHA-256 mismatch"):
        egc.verify_staged_onnx_file(fake, expected_graph_sha256="0" * 64)


def test_int8_runtime_requires_independent_label_anchor(tmp_path: Path) -> None:
    pol = tmp_path / "routing_policy.tuned.json"
    doc = load_json(ROOT / "contracts/routing_policy.json")
    doc["model_version"] = "tuned-r3-synth"
    doc["provenance"] = "measured"
    doc["splits"]["split_manifest_sha256"] = "d" * 64
    doc["oos_guardrail"]["energy_threshold"] = -4.0
    pol.write_text(json.dumps(doc), encoding="utf-8")

    called = {"oof": False}

    def _spy_oof(*_a, **_kw) -> bool:
        called["oof"] = True
        return True

    res_pol, res_t, rt_ok = est.validate_int8_policy_and_runtime(
        policy_int8_path=pol,
        policy_int8_runtime_record={},
        runtime_oof_provenance={},
        validate_oof_fn=_spy_oof,
        schema_path=ROOT / "contracts/schemas/routing_policy.schema.json",
        expected_pol_name="routing_policy.tuned.json",
        model_name="tuned",
        model_version="tuned-r3-synth",
        model_sha="a" * 64,
        int8_graph_sha="b" * 64,
        split_sha="d" * 64,
        train_fit_sha="e" * 64,
        fold_hashes={str(k): f"{k}" * 64 for k in range(5)},
        label_names=[f"l{i}" for i in range(77)],
        serving_fold=1,
        supervised_labels_by_id=None,
        require_full_evidence=True,
    )
    assert res_pol is None and res_t is None and rt_ok is False
    assert called["oof"] is False


def test_export_cli_dry_run_production_block_and_illustrative_e2e(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert export_cli.main(["--dry-run"]) == 0
    dry = json.loads(capsys.readouterr().out)
    assert dry["mode"] == "dry_run"
    assert dry["ready_for_production_export"] is False
    assert dry["missing_production_evidence"]

    # CLI booleans alone MUST NEVER authorize a production run!
    rc = export_cli.main(
        ["--production", "--checkpoint-identity-confirmed", "--model-freeze-confirmed"]
    )
    assert rc == 2
    err = json.loads(capsys.readouterr().err)
    assert err["status"] == "BLOCKED"

    # Illustrative mode refuses conflicting production flags.
    with pytest.raises(SystemExit):
        export_cli.main(
            [
                "--illustrative-e2e",
                "--out-dir",
                str(tmp_path / "ill_bad"),
                "--checkpoint-identity-confirmed",
            ]
        )

    # Illustrative mode runs cleanly in fresh temp dir with test_eval_count == 0.
    out_dir = tmp_path / "ill_ok"
    assert export_cli.main(["--illustrative-e2e", "--out-dir", str(out_dir)]) == 0
    ill = json.loads(capsys.readouterr().out)
    assert ill["provenance"] == "illustrative"
    assert ill["test_eval_count"] == 0
    assert ill["manifest_verified"] > 0

    # Refuses overwriting existing --out-dir.
    with pytest.raises(ValueError, match="Refusing to overwrite"):
        export_cli.main(["--illustrative-e2e", "--out-dir", str(out_dir)])


@pytest.mark.skipif(not HAS_ONNX_STACK, reason="Optional torch/transformers/onnx/ort stack absent.")
def test_real_tiny_cpu_onnx_adapter_and_graph_verifier_smoke(tmp_path: Path) -> None:
    from ml.src.export_adapters import run_tiny_adapter_parity_smoke

    res = run_tiny_adapter_parity_smoke(tmp_path / "tiny_adapter_smoke")
    assert res["mode"] == "real_tiny_cpu_adapter_smoke"
    assert res["tokenizer_parity"]["passed"] is True
    assert res["fp32_head_passed"] is True
    assert res["int8_head_passed"] is True
    assert len(res["fp32_graph_sha256"]) == 64
    assert len(res["int8_graph_sha256"]) == 64

    # Real ONNX wrong-width / wrong-external-data negative check on a valid graph!
    import onnx

    fp32_p = tmp_path / "tiny_adapter_smoke" / "tiny_fp32.onnx"
    # Mutate output width expectation to 76 -> MUST fail!
    with pytest.raises(egc.StagedGraphError, match="width"):
        egc.verify_staged_onnx_file(fp32_p, num_labels=76)
    # Attach external data reference -> MUST fail!
    model = onnx.load(str(fp32_p))
    model.graph.initializer[0].data_location = onnx.TensorProto.EXTERNAL
    ext_p = tmp_path / "ext_ref.onnx"
    onnx.save(model, str(ext_p))
    with pytest.raises(egc.StagedGraphError, match="external data"):
        egc.verify_staged_onnx_file(ext_p)
