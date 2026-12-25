"""Phase 6M regression tests: wired --production CLI and --prefreeze-stage sealed-state reporting."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.src import export_cli  # noqa: E402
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


def _write_json(path: Path, data: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return path


def _make_freeze_record(
    *,
    model_name: str,
    model_version: str,
    training_rung: int,
    checkpoint_sha256: str,
    config_sha256: str,
    split_manifest_sha256: str,
    label_map_sha256: str,
    git_sha: str,
    status: str = "frozen",
    release_captain: str = "release-captain-test",
    freeze_sha256: str | None = None,
) -> dict[str, Any]:
    return {
        "status": status,
        "release_captain": release_captain,
        "freeze_sha256": freeze_sha256 or ("f" * 64),
        "split_manifest_sha256": split_manifest_sha256,
        "label_map_sha256": label_map_sha256,
        "git_sha": git_sha,
        "models": {
            model_name: {
                "model_version": model_version,
                "training_rung": training_rung,
                "checkpoint_sha256": checkpoint_sha256,
                "config_sha256": config_sha256,
            }
        },
    }


def _make_production_fixture(
    tmp_path: Path,
    *,
    with_int8: bool = True,
    int8_drop: float = 0.0,
) -> dict[str, Any]:
    id2label = dict(load_json(ROOT / "contracts/label_map.json")["id2label"])
    label_names = [id2label[str(i)] for i in range(77)]
    desc = make_descriptor(tmp_path, id2label, fold=1)
    val_ids = [f"banking77:val:{i:04d}" for i in range(4)]
    oof_ids = [f"banking77:train:{i:05d}" for i in range(ex.EXPECTED_OOF_ROWS)]
    folds = np.arange(ex.EXPECTED_OOF_ROWS, dtype=np.int64) % 5
    synth_c, sp = make_contracts(tmp_path, val_ids, oof_ids, folds)
    lm_sha = sha256_file(synth_c / "label_map.json")
    split_sha = sp["split_manifest_sha256"]
    cfg_sha = "e" * 64
    git_sha = "a" * 40
    model_ver = "tuned-rung3-synth"

    zf = np.zeros((4, 77), dtype=np.float64)
    zf[:, 0] = 5.0
    zi = zf.copy()
    if with_int8 and int8_drop > 0:
        zi[:, 0] = 0.0
        zi[:, 1] = 5.0
    elif with_int8:
        zi[0, 1] = 0.4
    y = np.zeros(4, dtype=np.int64)

    fp32_blob = b"staged-fp32-graph"
    int8_blob = b"staged-int8-graph" if with_int8 else None
    fp32_sha = hashlib.sha256(fp32_blob).hexdigest()
    int8_sha = hashlib.sha256(int8_blob).hexdigest() if int8_blob is not None else None

    desc_path = _write_json(tmp_path / "inputs/descriptor.json", desc)
    approval = make_approval(
        desc,
        model_version=model_ver,
        training_rung=3,
        label_map_sha=lm_sha,
        split_sha=split_sha,
        config_sha=cfg_sha,
    )
    approval_path = _write_json(tmp_path / "inputs/approval.json", approval)
    freeze = _make_freeze_record(
        model_name="tuned",
        model_version=model_ver,
        training_rung=3,
        checkpoint_sha256=desc["checkpoint_sha256"],
        config_sha256=cfg_sha,
        split_manifest_sha256=split_sha,
        label_map_sha256=lm_sha,
        git_sha=git_sha,
    )
    freeze_path = _write_json(tmp_path / "inputs/freeze.json", freeze)

    pol_fp32 = make_policy(
        tmp_path / "fp32_dir/routing_policy.tuned.json",
        model_version=model_ver,
        split_sha=split_sha,
    )
    pol_rt_fp32 = _write_json(
        tmp_path / "inputs/pol_rt_fp32.json",
        make_policy_runtime_rec(
            pol_fp32,
            runtime="onnx_fp32",
            model_name="tuned",
            model_version=model_ver,
            model_sha=desc["checkpoint_sha256"],
            graph_sha=fp32_sha,
            split_sha=split_sha,
            oof_sha="1" * 64,
        ),
    )

    npz_path = tmp_path / "inputs/val_logits.npz"
    npz_kwargs: dict[str, Any] = {
        "val_ids_fp32": np.asarray(val_ids, dtype=str),
        "labels": y,
        "fp32_logits": zf,
    }
    if with_int8:
        npz_kwargs["val_ids_int8"] = np.asarray(val_ids, dtype=str)
        npz_kwargs["int8_logits"] = zi
    np.savez(npz_path, **npz_kwargs)

    replay_prov = make_replay(
        fp32_bytes=fp32_blob,
        int8_bytes=int8_blob,
        val_ids=val_ids,
        labels=y,
        label_map_sha=lm_sha,
        tok_hashes=desc["tokenizer_files_sha256"],
        fp32_logits=zf,
        int8_logits=zi if with_int8 else None,
    )
    bundle_path = _write_json(
        tmp_path / "inputs/val_replay_bundle.json",
        {"val_logits_npz": "val_logits.npz", "provenance": replay_prov},
    )

    out: dict[str, Any] = {
        "contracts": synth_c,
        "out_dir": tmp_path / "out_prod",
        "descriptor": desc_path,
        "approval": approval_path,
        "freeze": freeze_path,
        "policy_fp32": pol_fp32,
        "policy_fp32_rt": pol_rt_fp32,
        "bundle": bundle_path,
        "model_version": model_ver,
        "training_rung": 3,
        "config_sha256": cfg_sha,
        "git_sha": git_sha,
        "fp32_blob": fp32_blob,
        "int8_blob": int8_blob,
        "desc_obj": desc,
        "approval_obj": approval,
        "freeze_obj": freeze,
        "lm_sha": lm_sha,
        "split_sha": split_sha,
        "int8_sha": int8_sha,
    }

    if with_int8:
        assert int8_sha is not None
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
        pol_rt_int8 = _write_json(
            tmp_path / "inputs/pol_rt_int8.json",
            make_policy_runtime_rec(
                pol_int8,
                runtime="onnx_int8",
                model_name="tuned",
                model_version=model_ver,
                model_sha=desc["checkpoint_sha256"],
                graph_sha=int8_sha,
                split_sha=split_sha,
                oof_sha=oof_prov["oof_artifact_sha256"],
            ),
        )
        out["policy_int8"] = pol_int8
        out["policy_int8_rt"] = pol_rt_int8
        out["oof_prov"] = _write_json(tmp_path / "inputs/oof_prov.json", oof_prov)
        out["supervised_labels"] = _write_json(
            tmp_path / "inputs/supervised_labels.json", labels_by_id
        )
    return out


def _base_cli_args(fx: dict[str, Any], *, include_int8: bool = True) -> list[str]:
    argv = [
        "--production",
        "--contracts",
        str(fx["contracts"]),
        "--out-dir",
        str(fx["out_dir"]),
        "--descriptor",
        str(fx["descriptor"]),
        "--approval-record",
        str(fx["approval"]),
        "--freeze-record",
        str(fx["freeze"]),
        "--policy-fp32",
        str(fx["policy_fp32"]),
        "--policy-fp32-runtime-record",
        str(fx["policy_fp32_rt"]),
        "--val-replay-bundle",
        str(fx["bundle"]),
        "--model-version",
        fx["model_version"],
        "--training-rung",
        str(fx["training_rung"]),
        "--config-sha256",
        fx["config_sha256"],
        "--git-sha",
        fx["git_sha"],
    ]
    if include_int8 and "policy_int8" in fx:
        argv.extend(
            [
                "--policy-int8",
                str(fx["policy_int8"]),
                "--policy-int8-runtime-record",
                str(fx["policy_int8_rt"]),
                "--runtime-oof-provenance",
                str(fx["oof_prov"]),
                "--supervised-labels-json",
                str(fx["supervised_labels"]),
            ]
        )
    return argv


def test_production_cli_dispatches_to_run_production_export_spy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    fx = _make_production_fixture(tmp_path, with_int8=False)
    captured: dict[str, Any] = {}

    def _fake_build_adapters(**kwargs: Any) -> tuple[Any, Any]:
        captured["adapter_name"] = kwargs["adapter"]
        return make_graph_callback(fx["fp32_blob"]), None

    def _spy_run_prod(**kwargs: Any) -> dict[str, Any]:
        captured["kwargs"] = kwargs
        return {
            "out_dir": str(kwargs["out_dir"]),
            "provenance": "measured",
            "selected_runtime": "onnx_fp32",
            "fallback_reason": "int8_candidate_unavailable_or_unverified",
            "calibration_source": "routing_policy.tuned.json",
            "runtime_oof_verified": False,
        }

    monkeypatch.setattr(export_cli, "_build_production_adapters", _fake_build_adapters)
    monkeypatch.setattr(export_cli, "run_production_export", _spy_run_prod)

    rc = export_cli.main(_base_cli_args(fx, include_int8=False))
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["status"] == "PRODUCTION_EXPORT_COMPLETE"
    assert out["selected_runtime"] == "onnx_fp32"
    assert captured["adapter_name"] == "native"
    kw = captured["kwargs"]
    assert kw["checkpoint_identity_confirmed"] is True
    assert kw["model_freeze_confirmed"] is True
    assert kw["model_version"] == fx["model_version"]
    assert kw["training_rung"] == 3
    assert kw["config_sha256"] == fx["config_sha256"]
    assert kw["git_sha"] == fx["git_sha"]


def test_production_cli_real_orchestration_with_fp32_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    fx = _make_production_fixture(tmp_path, with_int8=True)
    monkeypatch.setattr(
        export_cli,
        "_build_production_adapters",
        lambda **_kw: (
            make_graph_callback(fx["fp32_blob"]),
            make_graph_callback(fx["int8_blob"]),
        ),
    )
    reason = "maintainer_approved_fp32_override"
    argv = [
        *_base_cli_args(fx),
        "--runtime-override",
        "onnx_fp32",
        "--runtime-override-reason",
        reason,
    ]
    rc = export_cli.main(argv)
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["status"] == "PRODUCTION_EXPORT_COMPLETE"
    assert out["selected_runtime"] == "onnx_fp32"
    assert out["fallback_reason"] == reason
    assert out["runtime_oof_verified"] is True
    am = load_json(fx["out_dir"] / "active_model.json")
    assert am["selected_runtime"] == "onnx_fp32"
    assert am["parity_gate"]["passed"] is True
    assert (fx["out_dir"] / "MANIFEST.sha256").is_file()


def test_production_cli_negative_guards_matrix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    fx = _make_production_fixture(tmp_path, with_int8=True)
    called_adapter = {"n": 0}

    def _adapter(**_kw: Any) -> tuple[Any, Any]:
        called_adapter["n"] += 1
        return make_graph_callback(fx["fp32_blob"]), make_graph_callback(fx["int8_blob"])

    monkeypatch.setattr(export_cli, "_build_production_adapters", _adapter)

    # 1. Missing approval record
    bad_args = [a for a in _base_cli_args(fx)]
    i = bad_args.index("--approval-record")
    del bad_args[i : i + 2]
    assert export_cli.main(bad_args) == 2
    assert called_adapter["n"] == 0

    # 2. Wrong role in freeze record
    bad_fr = _make_freeze_record(
        model_name="baseline",
        model_version=fx["model_version"],
        training_rung=3,
        checkpoint_sha256=fx["desc_obj"]["checkpoint_sha256"],
        config_sha256=fx["config_sha256"],
        split_manifest_sha256=fx["split_sha"],
        label_map_sha256=fx["lm_sha"],
        git_sha=fx["git_sha"],
    )
    bad_fr_p = _write_json(tmp_path / "bad_role_freeze.json", bad_fr)
    a = _base_cli_args(fx)
    a[a.index("--freeze-record") + 1] = str(bad_fr_p)
    assert export_cli.main(a) == 2
    assert called_adapter["n"] == 0

    # 3. Wrong checkpoint SHA in freeze record
    bad_fr2 = {
        **fx["freeze_obj"],
        "models": {"tuned": {**fx["freeze_obj"]["models"]["tuned"], "checkpoint_sha256": "0" * 64}},
    }
    bad_fr2_p = _write_json(tmp_path / "bad_ckpt_freeze.json", bad_fr2)
    a = _base_cli_args(fx)
    a[a.index("--freeze-record") + 1] = str(bad_fr2_p)
    assert export_cli.main(a) == 2
    assert called_adapter["n"] == 0

    # 4. Wrong split digest in freeze record
    bad_fr3 = {**fx["freeze_obj"], "split_manifest_sha256": "9" * 64}
    bad_fr3_p = _write_json(tmp_path / "bad_split_freeze.json", bad_fr3)
    a = _base_cli_args(fx)
    a[a.index("--freeze-record") + 1] = str(bad_fr3_p)
    assert export_cli.main(a) == 2
    assert called_adapter["n"] == 0

    # 5. Wrong freeze_sha256 format
    bad_fr4 = {**fx["freeze_obj"], "freeze_sha256": "not-hex"}
    bad_fr4_p = _write_json(tmp_path / "bad_fsha_freeze.json", bad_fr4)
    a = _base_cli_args(fx)
    a[a.index("--freeze-record") + 1] = str(bad_fr4_p)
    assert export_cli.main(a) == 2
    assert called_adapter["n"] == 0

    # 6. Invalid runtime override & missing reason
    assert export_cli.main([*_base_cli_args(fx), "--runtime-override", "tensorrt_fp16"]) == 2
    assert export_cli.main([*_base_cli_args(fx), "--runtime-override", "onnx_fp32"]) == 2
    assert called_adapter["n"] == 0

    # 7. Missing calibration (--policy-fp32)
    a = _base_cli_args(fx)
    i = a.index("--policy-fp32")
    del a[i : i + 2]
    assert export_cli.main(a) == 2
    assert called_adapter["n"] == 0

    # 8. Malformed replay bundle
    bad_b = _write_json(tmp_path / "bad_bundle.json", {"wrong": True})
    a = _base_cli_args(fx)
    a[a.index("--val-replay-bundle") + 1] = str(bad_b)
    assert export_cli.main(a) == 2
    assert called_adapter["n"] == 0

    # 9. Existing out_dir
    existing = tmp_path / "already_exists"
    existing.mkdir()
    a = _base_cli_args(fx)
    a[a.index("--out-dir") + 1] = str(existing)
    assert export_cli.main(a) == 2
    assert called_adapter["n"] == 0

    # 10. Unsupported adapter spec (no dynamic import!)
    assert export_cli.main([*_base_cli_args(fx), "--adapter", "evil.mod:load"]) == 2
    assert export_cli.main([*_base_cli_args(fx), "--adapter", "optimum"]) == 2
    assert called_adapter["n"] == 0

    # 11. Partial INT8 flags
    a = _base_cli_args(fx)
    i = a.index("--supervised-labels-json")
    del a[i : i + 2]
    assert export_cli.main(a) == 2
    assert called_adapter["n"] == 0

    # 12. Wrong policy_fp32_runtime_record (forged policy_sha256)
    bad_rt = {**load_json(fx["policy_fp32_rt"]), "policy_sha256": "0" * 64}
    bad_rt_p = _write_json(tmp_path / "bad_rt_fp32.json", bad_rt)
    a = _base_cli_args(fx)
    a[a.index("--policy-fp32-runtime-record") + 1] = str(bad_rt_p)
    assert export_cli.main(a) == 2
    assert not fx["out_dir"].exists()

    # 13. Staging partial failure leaves no out_dir
    def _boom(**_kw: Any) -> tuple[Any, Any]:
        def _exp(_ckpt: Path, dst: Path) -> dict[str, Any]:
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(b"partial")
            raise RuntimeError("disk full simulated")

        return _exp, None

    monkeypatch.setattr(export_cli, "_build_production_adapters", _boom)
    assert export_cli.main(_base_cli_args(fx)) == 2
    assert not fx["out_dir"].exists()
    capsys.readouterr()


def test_production_cli_failed_int8_parity_falls_back_to_fp32(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    fx = _make_production_fixture(tmp_path, with_int8=True, int8_drop=1.0)
    monkeypatch.setattr(
        export_cli,
        "_build_production_adapters",
        lambda **_kw: (
            make_graph_callback(fx["fp32_blob"]),
            make_graph_callback(fx["int8_blob"]),
        ),
    )
    rc = export_cli.main(_base_cli_args(fx))
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["selected_runtime"] == "onnx_fp32"
    am = load_json(fx["out_dir"] / "active_model.json")
    assert am["parity_gate"]["passed"] is False
