"""Offline regressions for run isolation and data integrity."""

import json
import random
from pathlib import Path
from types import SimpleNamespace

import pytest

from ml.src import train_data, train_fold
from ml.src.augmentation import apply_dropped_punctuation
from ml.src.checkpointing import RunLock
from ml.src.config import load_training_config, validate_training_config
from ml.src.contracts_io import ContractValidationError
from ml.src.eval_metrics import select_label_smoothing_from_auroc

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


@pytest.mark.parametrize(("score", "want"), [(0.89, 0.05), (0.8899999, 0.0), (0.8900001, 0.05)])
def test_strict_drop_boundary(score, want):
    outcome = select_label_smoothing_from_auroc({0.0: 0.90, 0.05: score, 0.1: 0.9})
    assert outcome["selected_label_smoothing"] == want


@pytest.mark.parametrize("value", ["€12,50", "₹1,00,000.50", "1,2,3", "$49.50", "2026-12-01"])
def test_punctuation_keeps_numeric_tokens(value):
    assert apply_dropped_punctuation(f"Charged {value}!", random.Random(42)) == f"Charged {value}"


def test_exclusive_run_lock(tmp_path):
    a, b = RunLock(tmp_path, "x"), RunLock(tmp_path, "x")
    a.acquire(metadata={})
    with pytest.raises(RuntimeError):
        b.acquire(metadata={})
    with pytest.raises(RuntimeError):
        b.release()
    a.release()
    b.acquire(metadata={})
    b.release()


def test_training_file_digest_checked(tmp_path, monkeypatch):
    fake = tmp_path / "data.parquet"
    fake.write_bytes(b"changed")
    monkeypatch.setattr(train_data, "download_train_only_parquet", lambda *_: fake)
    with pytest.raises(ValueError, match="differs from the pinned audit"):
        train_data.load_train_index(cache_dir=tmp_path)


def test_smoke_fit_covers_labels_without_val_access():
    index = {}
    for i in range(400):
        sid = f"banking77:train:{i:05d}"
        index[sid] = train_data.TextExample(sid, "Need help?", i // 5 % 77)

    def get_rows(purpose, reader, *, fold):
        assert purpose == "model_training" and fold == 1
        return reader(tuple(index))

    fit, dev = train_data.load_fit_and_val_examples(
        SimpleNamespace(load_examples=get_rows), index, smoke=True, fold=1
    )
    assert (len(fit), len(dev)) == (256, 32)
    assert not {r.id for r in fit} & {r.id for r in dev}
    assert len(train_data.compute_inverse_sqrt_class_weights([r.label for r in fit])) == 77


def test_config_rejects_dropped_regularizer():
    cfg = load_training_config(CONFIGS / "rung4_aug.yaml").raw
    cfg["regularization"]["rdrop_alpha"] = 0
    with pytest.raises(ContractValidationError, match="R-Drop"):
        validate_training_config(cfg)


def test_cli_separates_smoke_full_and_folds(tmp_path, monkeypatch):
    monkeypatch.setattr(
        train_fold,
        "load_verified_contracts_and_loader",
        lambda **kw: ({}, {}, SimpleNamespace(split_manifest_sha256="a" * 64)),
    )
    monkeypatch.setattr(train_fold, "verify_label_order", lambda _: None)
    destinations = []

    def execute(args, cfg, root, id2label, loader, out_dir, git_sha, run_key):
        assert out_dir.name == run_key
        out_dir.mkdir(parents=True)
        (out_dir / "summary.json").write_text("{}")
        destinations.append(out_dir)
        return 0

    monkeypatch.setattr(train_fold, "_execute", execute)
    cli = [
        "--root",
        str(tmp_path),
        "--config",
        str(CONFIGS / "rung0_vanilla.yaml"),
        "--git-sha",
        "a" * 40,
    ]
    for mode in ([], ["--smoke"], ["--fold", "0"], ["--fold", "1"]):
        assert train_fold.main(cli + mode) == 0
    assert len(set(destinations)) == 4
    with pytest.raises(FileExistsError):
        train_fold.main(cli)
    with pytest.raises(FileNotFoundError):
        train_fold.main([*cli, "--resume"])
    with pytest.raises(ValueError, match="smoke"):
        train_fold.main([*cli, "--smoke", "--resume"])
    ledger = (tmp_path / "tmp/issue-3/runs.jsonl").read_text().splitlines()
    assert [json.loads(row)["status"] for row in ledger] == ["started", "finished"] * 4
