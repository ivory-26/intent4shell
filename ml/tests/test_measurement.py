"""Regression tests for training-time selection and report provenance."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from ml.src import measurement, train_fold
from ml.src.aggregate_runs import derive_effective_config
from ml.src.config import load_training_config
from ml.src.contracts_io import sha256_json

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


@pytest.mark.parametrize("config", ["rung2_rdrop", "rung3_classweight", "rung4_aug"])
def test_cli_ls_precedes_run_identity(tmp_path, monkeypatch, config):
    path = CONFIGS / f"{config}.yaml"
    base = load_training_config(path)
    args = ["--root", str(tmp_path), "--config", str(path), "--git-sha", "a" * 40]
    with pytest.raises(ValueError, match="selected-ls"):
        train_fold.main(args)
    monkeypatch.setattr(
        train_fold,
        "load_verified_contracts_and_loader",
        lambda **kw: ({}, {}, SimpleNamespace(split_manifest_sha256="b" * 64)),
    )
    monkeypatch.setattr(train_fold, "verify_label_order", lambda _: None)
    seen = []

    def capture(args, cfg, root, id2label, loader, out_dir, git_sha, run_key):
        seen.append((cfg.label_smoothing, cfg.config_hash, run_key))
        return 0

    monkeypatch.setattr(train_fold, "_execute", capture)
    for ls in [0.0, 0.05]:
        assert train_fold.main([*args, "--selected-ls", str(ls)]) == 0
        assert seen[-1][:2] == (ls, derive_effective_config(base, selected_ls=ls)[0].config_hash)
    assert seen[0][2] != seen[1][2]


def test_archive_rejects_reordered_or_incomplete_data():
    names = [f"label{i}" for i in range(77)]
    ids = [f"id{i}" for i in range(1000)]
    arc = dict(
        logits=np.zeros((1000, 77), dtype=np.float32),
        labels=np.zeros(1000, dtype=int),
        ids=np.array(ids),
        label_names=np.array(names),
    )
    meta = dict(
        epoch=1,
        config_hash="c" * 64,
        seed=42,
        fold=None,
        rung=0,
        provenance_hashes={"run_key": "train_test"},
    )
    summary = {**meta, "history": [dict(val_loss=np.log(77), val_acc=1.0)]}

    def verify(data):
        return measurement.check_validation_archive(
            data, meta, summary, 1, val_hash=sha256_json(ids), names=names
        )

    assert verify(arc) == sha256_json([0] * 1000)
    for change in (
        dict(ids=arc["ids"][::-1]),
        dict(ids=np.array(["dup"] * 1000)),
        dict(logits=np.zeros((4, 2))),
        dict(label_names=arc["label_names"][::-1]),
        dict(labels=np.full(1000, 77)),
        dict(labels=np.ones(1000, dtype=int)),
    ):
        with pytest.raises(ValueError):
            verify({**arc, **change})


def test_missing_epoch_and_untrusted_data_rejected():
    cfg = load_training_config(CONFIGS / "rung0_vanilla.yaml")
    prov = dict(
        split_manifest_sha256="s",
        train_parquet_sha256=measurement.PINNED_TRAIN_SHA,
        source_digest_sha256="d",
        config_hash=cfg.config_hash,
        run_key="train",
    )
    fields = dict(rung=0, config_hash=cfg.config_hash, seed=42, fold=None)
    summary = dict(
        **fields,
        n_fit=9003,
        n_eval=1000,
        name=cfg.name,
        provenance_hashes=prov,
        smoke=False,
        run_key="train",
        history=[dict(**fields, epoch=i, status="measured") for i in (1, 2, 3)],
    )
    opts = dict(split_sha="s", source_sha="d", selected_ls=None)
    measurement.check_measured_run(summary, cfg, **opts)
    summary["history"][-1]["epoch"] = 9
    with pytest.raises(ValueError, match="epoch sequence"):
        measurement.check_measured_run(summary, cfg, **opts)
    prov["split_manifest_sha256"] = "other"
    with pytest.raises(ValueError, match="tracked audit"):
        measurement.check_measured_run(summary, cfg, **opts)


def test_training_runtime_record_is_sanitized_and_bound_to_resume(tmp_path, monkeypatch):
    monkeypatch.setattr(
        measurement.subprocess,
        "run",
        lambda *a, **k: SimpleNamespace(
            stdout="torch==2.10.0+cu128\npackage @ file:///private/location\n"
        ),
    )
    env = dict(
        git_sha="a" * 40,
        source_digest_sha256="b" * 64,
        python_version="3.11",
        packages=[],
        device="cpu",
        cuda_build=None,
    )
    digest = measurement.save_training_environment(tmp_path, env, resume=False)
    data = measurement.load_training_environment(tmp_path, {**env, "environment_sha256": digest})
    assert data["pip_freeze"] == ["torch==2.10.0+cu128"]
    assert "private" not in str(data)
    assert measurement.save_training_environment(tmp_path, env, resume=True) == digest
    with pytest.raises(ValueError, match="environment changed"):
        measurement.save_training_environment(tmp_path, {**env, "device": "other"}, resume=True)
