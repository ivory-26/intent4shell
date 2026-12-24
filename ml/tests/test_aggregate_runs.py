"""Offline tests for run aggregation, LS propagation, logits verification, and evidence hygiene."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from ml.src.aggregate_runs import (
    aggregate_ladder_runs,
    derive_effective_config,
)
from ml.src.augmentation import augment_fit_examples
from ml.src.checkpointing import save_validation_logits_archive
from ml.src.config import load_training_config
from ml.src.contracts_io import atomic_write_json, load_json, validate_label_map
from ml.src.train_data import TextExample

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIGS = REPO_ROOT / "ml" / "configs"
LABEL_MAP = REPO_ROOT / "contracts" / "label_map.json"


def _make_fake_run(
    base_dir: Path,
    *,
    run_key: str,
    rung: int,
    name: str,
    config_hash: str,
    split_sha: str = "1" * 64,
    train_sha: str = "2" * 64,
    git_sha: str = "a" * 40,
    seed: int = 42,
    fold: int | None = None,
    epochs: int = 3,
    smoke: bool = False,
) -> Path:
    run_dir = base_dir / run_key
    id2label = validate_label_map(load_json(LABEL_MAP))
    history: list[dict[str, Any]] = []
    for ep in range(1, epochs + 1):
        history.append(
            {
                "rung": rung,
                "fold": fold,
                "epoch": ep,
                "train_loss": round(2.0 / ep, 4),
                "val_loss": round(1.8 / ep, 4),
                "val_acc": round(0.4 + 0.1 * ep, 4),
                "lr": round(3e-5 / ep, 10),
                "epoch_time_s": 10.0,
                "gpu": "CPU",
                "seed": seed,
                "config_hash": config_hash,
                "wall_time_s": 10.0 * ep,
                "params": {"total": 1000, "trainable": 1000},
                "status": "smoke" if smoke else "measured",
            }
        )
        save_validation_logits_archive(
            run_dir / "val_logits" / f"epoch_{ep}_val_logits.npz",
            logits_fp32=np.zeros((4, 77), dtype=np.float32),
            labels=np.array([0, 1, 2, 3], dtype=np.int64),
            ids=[f"banking77:train:{i:05d}" for i in range(4)],
            id2label=id2label,
            meta={"epoch": ep, "rung": rung, "config_hash": config_hash},
        )
    summary = {
        "run_key": run_key,
        "rung": rung,
        "name": name,
        "fold": fold,
        "config_hash": config_hash,
        "seed": seed,
        "gpu": "CPU",
        "epochs_completed": epochs,
        "wall_time_s": 10.0 * epochs,
        "best_epoch": epochs,
        "best_val_loss": history[-1]["val_loss"],
        "smoke": smoke,
        "n_fit": 9003,
        "provenance_hashes": {
            "split_manifest_sha256": split_sha,
            "train_parquet_sha256": train_sha,
            "source_digest_sha256": "3" * 64,
            "git_sha": git_sha,
        },
        "history": history,
    }
    sp = run_dir / "summary.json"
    atomic_write_json(sp, summary)
    return sp


def test_derive_effective_config_propagates_ls_with_distinct_hash() -> None:
    r2 = load_training_config(CONFIGS / "rung2_rdrop.yaml")
    eff0, meta0 = derive_effective_config(r2, selected_ls=0.0)
    eff05, meta05 = derive_effective_config(r2, selected_ls=0.05)
    assert eff0.label_smoothing == 0.0
    assert eff0.config_hash != r2.config_hash
    assert meta0["changed"] is True and meta0["base_config_hash"] == r2.config_hash
    assert eff05.config_hash == r2.config_hash and meta05["changed"] is False
    with pytest.raises(ValueError, match="rungs 2-4"):
        derive_effective_config(
            load_training_config(CONFIGS / "rung0_vanilla.yaml"), selected_ls=0.0
        )


def test_aggregate_ladder_runs_end_to_end_and_rejects_bad_runs(tmp_path: Path) -> None:
    r0 = load_training_config(CONFIGS / "rung0_vanilla.yaml")
    r2 = load_training_config(CONFIGS / "rung2_rdrop.yaml")
    r2_eff0, _ = derive_effective_config(r2, selected_ls=0.0)
    id2label = validate_label_map(load_json(LABEL_MAP))

    s0 = _make_fake_run(
        tmp_path / "runs", run_key="train_r0", rung=0, name=r0.name, config_hash=r0.config_hash
    )
    s2_bad_ls = _make_fake_run(
        tmp_path / "runs", run_key="train_r2_ls05", rung=2, name=r2.name, config_hash=r2.config_hash
    )
    s2_ok = _make_fake_run(
        tmp_path / "runs",
        run_key="train_r2_ls0",
        rung=2,
        name=r2_eff0.name,
        config_hash=r2_eff0.config_hash,
    )

    templates = [
        f"Please explain why option number {i} disappeared from my profile menu!" for i in range(25)
    ]
    fit_rows = [
        TextExample(id=f"banking77:train:{i:05d}", text=templates[i % len(templates)], label=i % 77)
        for i in range(120)
    ]
    _aug, aug_summary = augment_fit_examples(
        fit_rows, id2label, rate=0.12, seed=42, fold=None, epoch=1
    )

    res = aggregate_ladder_runs(
        [s0, s2_ok],
        out_dir=tmp_path / "out",
        git_sha="a" * 40,
        configs_by_hash={r0.config_hash: r0, r2.config_hash: r2, r2_eff0.config_hash: r2_eff0},
        selected_ls=0.0,
        aug_report_source={"summary": aug_summary, "config_sha256": r2_eff0.config_hash},
        plot_curves=False,
        provenance="illustrative",
        generated_at="2026-12-24T00:00:00Z",
    )
    assert res["runs_count"] == 2 and res["entries_count"] == 6
    assert Path(res["training_log_path"]).is_file()
    assert res["augmentation_report_path"] and Path(res["augmentation_report_path"]).is_file()
    env = load_json(Path(res["environment_manifest_path"]))
    assert env["env_vars_included"] is False and len(env["packages"]) > 0

    # Reject wrong propagated LS (0.05 run when 0.0 was selected).
    with pytest.raises(ValueError, match=r"label_smoothing=0\.05"):
        aggregate_ladder_runs(
            [s0, s2_bad_ls],
            out_dir=tmp_path / "out_bad_ls",
            git_sha="a" * 40,
            configs_by_hash={r0.config_hash: r0, r2.config_hash: r2},
            selected_ls=0.0,
            plot_curves=False,
            provenance="illustrative",
        )

    # Reject smoke run.
    s_smoke = _make_fake_run(
        tmp_path / "runs",
        run_key="smoke_r0",
        rung=0,
        name=r0.name,
        config_hash=r0.config_hash,
        smoke=True,
    )
    with pytest.raises(ValueError, match="smoke"):
        aggregate_ladder_runs(
            [s_smoke], out_dir=tmp_path / "out_s", git_sha="a" * 40, plot_curves=False
        )

    # Reject incomplete run.
    s_inc = _make_fake_run(
        tmp_path / "runs",
        run_key="train_inc",
        rung=0,
        name=r0.name,
        config_hash=r0.config_hash,
        epochs=2,
    )
    with pytest.raises(ValueError, match="Incomplete"):
        aggregate_ladder_runs(
            [s_inc], out_dir=tmp_path / "out_i", git_sha="a" * 40, plot_curves=False
        )

    # Reject duplicate run_key.
    with pytest.raises(ValueError, match="duplicate run_key"):
        aggregate_ladder_runs(
            [s0, s0], out_dir=tmp_path / "out_d", git_sha="a" * 40, plot_curves=False
        )

    # Reject incompatible split hash.
    s_split = _make_fake_run(
        tmp_path / "runs",
        run_key="train_bad_split",
        rung=0,
        name=r0.name,
        config_hash=r0.config_hash,
        split_sha="9" * 64,
    )
    with pytest.raises(ValueError, match="split_manifest_sha256"):
        aggregate_ladder_runs(
            [s0, s_split], out_dir=tmp_path / "out_sp", git_sha="a" * 40, plot_curves=False
        )

    # Reject tampered logits archive checksum.
    tampered_npz = s0.parent / "val_logits" / "epoch_1_val_logits.npz"
    tampered_npz.write_bytes(tampered_npz.read_bytes() + b"x")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        aggregate_ladder_runs([s0], out_dir=tmp_path / "out_t", git_sha="a" * 40, plot_curves=False)


@pytest.mark.parametrize("mode", ["illustrative", "projected"])
def test_non_measured_provenance_harmonizes_epoch_status_without_mutating_inputs(
    tmp_path: Path, mode: str
) -> None:
    r0 = load_training_config(CONFIGS / "rung0_vanilla.yaml")
    sp = _make_fake_run(
        tmp_path / "runs",
        run_key=f"train_r0_{mode}",
        rung=0,
        name=r0.name,
        config_hash=r0.config_hash,
    )
    before_raw = sp.read_text(encoding="utf-8")
    res = aggregate_ladder_runs(
        [sp],
        out_dir=tmp_path / f"out_{mode}",
        git_sha="a" * 40,
        plot_curves=False,
        provenance=mode,
        generated_at="2026-12-24T00:00:00Z",
    )
    log = load_json(Path(res["training_log_path"]))
    assert log["provenance"] == mode
    assert all(r["status"] == "pending" for r in log["runs"])
    assert all(e["status"] == "pending" for e in log["entries"])
    # Input summary.json on disk stays completely untouched with original measured history.
    assert sp.read_text(encoding="utf-8") == before_raw
    assert all(e["status"] == "measured" for e in load_json(sp)["history"])
