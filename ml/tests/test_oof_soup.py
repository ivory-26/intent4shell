"""Unit and adversarial tests for ml/src/oof_soup.py (Issue #4)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.src.contracts_io import load_json, sha256_file, sha256_json  # noqa: E402
from ml.src.oof_soup import (  # noqa: E402
    OOFIntegrityError,
    assemble_canonical_oof,
    average_state_dicts_cpu,
    benchmark_and_select_soup,
    check_calibration_eligibility,
    verify_and_load_fold_archive,
)
from ml.src.split_guard import GuardedSplitLoader  # noqa: E402


def _make_fake_id2label(c: int = 77) -> dict[str, str]:
    lm = load_json(ROOT / "contracts/label_map.json")
    if c == 77:
        return dict(lm["id2label"])
    return {str(i): f"cls_{i}" for i in range(c)}


def _write_archive(
    tmp_path: Path,
    *,
    fold: int = 0,
    epoch: int = 3,
    ids: list[str],
    labels: list[int],
    logits: np.ndarray,
    id2label: dict[str, str],
    meta_overrides: dict[str, Any] | None = None,
    summary_overrides: dict[str, Any] | None = None,
) -> tuple[Path, Path]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    npz_path = tmp_path / f"fold{fold}_ep{epoch}.npz"
    np.savez_compressed(
        npz_path,
        logits=np.asarray(logits, dtype=np.float32),
        labels=np.asarray(labels, dtype=np.int64),
        ids=np.asarray(ids, dtype=str),
        label_names=np.asarray([id2label[str(i)] for i in range(logits.shape[1])], dtype=str),
    )
    digest = sha256_file(npz_path)
    hashes = {
        "config_hash": "a" * 64,
        "split_manifest_sha256": "b" * 64,
        "source_digest_sha256": "c" * 64,
        "train_parquet_sha256": "d" * 64,
        "environment_sha256": "e" * 64,
    }
    meta = {
        "file": npz_path.name,
        "sha256": digest,
        "n_rows": len(ids),
        "num_labels": int(logits.shape[1]),
        "fold": fold,
        "epoch": epoch,
        "smoke": False,
        "config_hash": hashes["config_hash"],
        "provenance_hashes": {**hashes, "run_key": f"train_r3_fold{fold}"},
    }
    if meta_overrides:
        meta.update(meta_overrides)
    npz_path.with_suffix(".meta.json").write_text(json.dumps(meta), encoding="utf-8")

    sum_path = tmp_path / f"fold{fold}_summary.json"
    summary = {
        "run_key": f"train_r3_fold{fold}",
        "smoke": False,
        "selection": "fixed_final",
        "best_epoch": epoch,
        "epochs_completed": epoch,
        "provenance_hashes": hashes,
    }
    if summary_overrides:
        summary.update(summary_overrides)
    sum_path.write_text(json.dumps(summary), encoding="utf-8")
    return npz_path, sum_path


def test_average_state_dicts_exact_and_rejects_mismatches() -> None:
    s0 = {
        "w": np.array([1.0, 2.0], dtype=np.float32),
        "b": np.array([0.0], dtype=np.float32),
        "step": np.array([7], dtype=np.int64),
    }
    s1 = {
        "w": np.array([3.0, 6.0], dtype=np.float32),
        "b": np.array([2.0], dtype=np.float32),
        "step": np.array([7], dtype=np.int64),
    }
    avg = average_state_dicts_cpu([s0, s1], member_names=["f0", "f1"])
    np.testing.assert_allclose(avg["w"], np.array([2.0, 4.0], dtype=np.float32))
    np.testing.assert_allclose(avg["b"], np.array([1.0], dtype=np.float32))
    np.testing.assert_array_equal(avg["step"], np.array([7], dtype=np.int64))

    # Incremental greedy formula matches direct mean.
    s2 = {
        "w": np.array([5.0, 4.0], dtype=np.float32),
        "b": np.array([4.0], dtype=np.float32),
        "step": np.array([7], dtype=np.int64),
    }
    avg3 = average_state_dicts_cpu([s0, s1, s2])
    np.testing.assert_allclose(avg3["w"], (2 * avg["w"] + s2["w"]) / 3.0)

    # Missing key
    with pytest.raises(OOFIntegrityError, match="key mismatch"):
        average_state_dicts_cpu([s0, {"w": s1["w"], "b": s1["b"]}])
    # Shape mismatch
    with pytest.raises(OOFIntegrityError, match="Shape mismatch"):
        average_state_dicts_cpu([s0, {**s1, "w": np.array([1.0], dtype=np.float32)}])
    # Dtype mismatch
    with pytest.raises(OOFIntegrityError, match="Dtype mismatch"):
        average_state_dicts_cpu([s0, {**s1, "w": s1["w"].astype(np.float64)}])
    # NaN
    with pytest.raises(OOFIntegrityError, match="Non-finite"):
        average_state_dicts_cpu([s0, {**s1, "w": np.array([np.nan, 1.0], dtype=np.float32)}])
    # Non-floating buffer mismatch
    with pytest.raises(OOFIntegrityError, match="Non-floating buffer mismatch"):
        average_state_dicts_cpu([s0, {**s1, "step": np.array([8], dtype=np.int64)}])


def test_verify_and_load_fold_archive_guards(tmp_path: Path) -> None:
    id2label = _make_fake_id2label(77)
    ids = ["banking77:train:00001", "banking77:train:00002"]
    labels = [51, 53]
    logits = np.zeros((2, 77), dtype=np.float32)
    npz_path, sum_path = _write_archive(
        tmp_path, fold=2, epoch=3, ids=ids, labels=labels, logits=logits, id2label=id2label
    )
    hashes = {
        "config_hash": "a" * 64,
        "split_manifest_sha256": "b" * 64,
        "source_digest_sha256": "c" * 64,
        "train_parquet_sha256": "d" * 64,
        "environment_sha256": "e" * 64,
    }
    rec = verify_and_load_fold_archive(
        npz_path,
        expected_fold=2,
        expected_ids=ids,
        expected_labels={"banking77:train:00001": 51, "banking77:train:00002": 53},
        id2label=id2label,
        expected_hashes=hashes,
        summary_path=sum_path,
    )
    assert rec["fold"] == 2 and rec["run_key"] == "train_r3_fold2"

    # Wrong fold
    with pytest.raises(OOFIntegrityError, match="fold mismatch"):
        verify_and_load_fold_archive(
            npz_path, expected_fold=1, expected_ids=ids, expected_labels=None, id2label=id2label
        )
    # Permuted IDs
    with pytest.raises(OOFIntegrityError, match="permuted"):
        verify_and_load_fold_archive(
            npz_path,
            expected_fold=2,
            expected_ids=list(reversed(ids)),
            expected_labels=None,
            id2label=id2label,
        )
    # Smoke flag rejected
    bad_npz, bad_sum = _write_archive(
        tmp_path / "smoke",
        ids=ids,
        labels=labels,
        logits=logits,
        id2label=id2label,
        meta_overrides={"smoke": True},
    )
    with pytest.raises(OOFIntegrityError, match="smoke"):
        verify_and_load_fold_archive(
            bad_npz,
            expected_fold=0,
            expected_ids=ids,
            expected_labels=None,
            id2label=id2label,
            summary_path=bad_sum,
        )
    # Non-fixed_final summary rejected
    nf_npz, nf_sum = _write_archive(
        tmp_path / "nf",
        ids=ids,
        labels=labels,
        logits=logits,
        id2label=id2label,
        summary_overrides={"selection": "validation_nll"},
    )
    with pytest.raises(OOFIntegrityError, match="fixed_final"):
        verify_and_load_fold_archive(
            nf_npz,
            expected_fold=0,
            expected_ids=ids,
            expected_labels=None,
            id2label=id2label,
            summary_path=nf_sum,
        )


def test_calibration_eligibility_blocks_lofo_and_selection_leakage() -> None:
    folds = {k: [f"id_{k}_{i}" for i in range(10)] for k in range(5)}
    # Ordinary 4-of-5 LOFO soup for fold 0: models 1..4 all trained on fold 0!
    lofo_members = [
        {"name": f"fold{m}", "train_fit_ids": [x for k, v in folds.items() if k != m for x in v]}
        for m in (1, 2, 3, 4)
    ]
    res_lofo = check_calibration_eligibility(folds[0], lofo_members)
    assert res_lofo["eligible"] is False
    assert res_lofo["n_train_overlap"] == 10
    assert res_lofo["contaminated_train_members"] == ["fold1", "fold2", "fold3", "fold4"]

    # Valid nested member disjoint from outer holdout in both train and selection IDs.
    nested_ok = [
        {
            "name": "nested_m1",
            "train_fit_ids": folds[1] + folds[2],
            "selection_ids": folds[3],
        }
    ]
    res_ok = check_calibration_eligibility(folds[0], nested_ok)
    assert res_ok["eligible"] is True

    # Selection leakage caught.
    nested_bad = [
        {
            "name": "nested_bad",
            "train_fit_ids": folds[1] + folds[2],
            "selection_ids": folds[0][:2],
        }
    ]
    res_bad = check_calibration_eligibility(folds[0], nested_bad)
    assert res_bad["eligible"] is False
    assert res_bad["n_selection_overlap"] == 2


def test_assemble_canonical_oof_real_splits(tmp_path: Path) -> None:
    splits_path = ROOT / "artifacts/splits.json"
    if not splits_path.is_file():
        pytest.skip("artifacts/splits.json not present")
    loader = GuardedSplitLoader(
        splits_path,
        schema_path=ROOT / "contracts/splits.schema.json",
        contract_path=ROOT / "contracts/splits.json",
    )
    id2label = _make_fake_id2label(77)
    fold_records: dict[int, dict[str, Any]] = {}
    for f in range(5):
        _fit, hold = loader.get_fold_ids(f)
        rng = np.random.default_rng(100 + f)
        z = rng.normal(size=(len(hold), 77)).astype(np.float32)
        y = np.arange(len(hold), dtype=np.int64) % 77
        fold_records[f] = {
            "fold": f,
            "epoch": 3,
            "run_key": f"train_r3_fold{f}",
            "archive_sha256": sha256_json([f]),
            "ids": list(hold),
            "labels": y,
            "logits": z,
        }
    out = assemble_canonical_oof(
        loader,
        fold_records,
        id2label=id2label,
        recipe_name="rung3_classweight",
        config_hash="f" * 64,
        out_dir=tmp_path / "oof",
    )
    assert out["logits"].shape == (9003, 77)
    assert len(set(out["ids"])) == 9003
    assert sorted(set(out["folds"].tolist())) == [0, 1, 2, 3, 4]
    assert (tmp_path / "oof" / "oof_provenance.json").is_file()


def test_soup_selection_tie_and_d4_d20_fallback() -> None:
    rng = np.random.default_rng(42)
    n, c = 200, 5
    y = rng.integers(0, c, size=n)

    def _make_logits(acc_mask: np.ndarray, scale: float = 4.0) -> np.ndarray:
        z = np.full((n, c), -1.0, dtype=np.float64)
        for i in range(n):
            tgt = y[i] if acc_mask[i] else (y[i] + 1) % c
            z[i, tgt] = scale
        return z

    base_ok = np.arange(n) < 140  # 70%
    better_ok = np.arange(n) < 170  # 85% (clearly significant)
    fold_logits = {f: _make_logits(base_ok, scale=3.0) for f in range(5)}
    uniform_z = _make_logits(better_ok, scale=3.0)

    # Statistically wins, but nested calibration unavailable -> D4/D20 fallback to single.
    res_fb = benchmark_and_select_soup(
        fold_logits,
        y,
        uniform_logits=uniform_z,
        soup_calibration_eligible={"uniform_soup": False},
        num_labels=c,
        n_resamples=500,
        seed=42,
    )
    assert res_fb["statistical_winner"] == "uniform_soup"
    assert res_fb["selected_candidate"] == "best_single"
    assert "fallback_to_single_d4_d20" in res_fb["selection_reason"]

    # Same winning soup WITH eligible calibration -> selected.
    res_win = benchmark_and_select_soup(
        fold_logits,
        y,
        uniform_logits=uniform_z,
        soup_calibration_eligible={"uniform_soup": True},
        soup_calibration_reasons={"uniform_soup": "nested_cross_fit_verified"},
        num_labels=c,
        n_resamples=500,
        seed=42,
    )
    assert res_win["selected_candidate"] == "uniform_soup"

    # Worse ECE blocks soup even when accuracy jumps (well-calibrated base vs overconfident soup).
    calibrated_base = {f: _make_logits(base_ok, scale=1.233) for f in range(5)}
    res_ece = benchmark_and_select_soup(
        calibrated_base,
        y,
        uniform_logits=_make_logits(better_ok, scale=20.0),
        soup_calibration_eligible={"uniform_soup": True},
        num_labels=c,
        n_resamples=500,
        seed=42,
    )
    assert res_ece["candidates"]["uniform_soup"]["statistically_qualifies"] is False
    assert res_ece["selected_candidate"] == "best_single"
