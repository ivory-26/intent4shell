"""Offline regression tests for validation diagnostics."""

from pathlib import Path

import numpy as np
import pytest

from ml.src.contracts_io import atomic_write_json
from ml.src.diagnose_ladder import bootstrap, paired, scores, verified_inputs
from ml.src.eval_metrics import compute_classification_metrics, softmax_fp64


def test_vectorized_scores_match_reference_with_missing_classes():
    rng = np.random.default_rng(42)
    z = rng.normal(size=(80, 77))
    y = rng.integers(0, 30, len(z))
    z[:5, 0] = 99.0
    y[:5] = 0
    p = z.argmax(axis=1)
    c = softmax_fp64(z).max(axis=1)
    out = scores(y[None], p[None], c[None])[0]
    ref = compute_classification_metrics(z, y)
    np.testing.assert_allclose(
        out, [ref["accuracy"], ref["macro_f1"], ref["ece_15_equal_width"]], atol=1e-6
    )


def test_shared_resamples_and_partial_final_batch():
    y = np.arange(100) % 77
    p = np.roll(y, 13)
    c = np.linspace(0.2, 1, len(y))
    result = bootstrap(y, [y, p, y], [c, c, c], samples=103)
    assert result.shape == (103, 3, 3)
    np.testing.assert_array_equal(result[:, 0], result[:, 2])
    np.testing.assert_array_equal(result[:, 1, 0], np.zeros(103))
    np.testing.assert_array_equal(result, bootstrap(y, [y, p, y], [c, c, c], samples=103))


def test_exact_p_value_preserves_small_nonzero_results():
    a = np.zeros(110, dtype=bool)
    a[:17] = True
    fixed, lost, p = paired(a, ~a)
    assert (fixed, lost) == (93, 17)
    assert 7.23e-14 < p < 7.24e-14
    assert paired(a, a) == (0, 0, 1.0)


def test_duplicate_summary_rejected_before_loading_arrays(tmp_path):
    from ml.src.diagnose_ladder import ROOT
    from ml.src.train_reports import build_training_log_report

    entries = []
    runs = []
    for i in range(7):
        shared = dict(
            rung=min(i, 4),
            fold=None,
            config_hash=f"{i:064x}",
            seed=42,
            gpu="cpu",
            status="measured",
            wall_time_s=3.0,
        )
        for epoch in (1, 2, 3):
            entries.append(
                dict(
                    **shared,
                    epoch=epoch,
                    train_loss=1.0,
                    val_loss=1.0,
                    val_acc=0.5,
                    lr=2e-5,
                    epoch_time_s=1.0,
                    params={"total": 1000, "trainable": 1000},
                )
            )
        runs.append(dict(**shared, epochs_completed=3, best_epoch=1, best_val_loss=1.0))
    log = build_training_log_report(
        entries=entries,
        runs=runs,
        git_sha="a" * 40,
        config_sha256="b" * 64,
        schema_path=ROOT / "contracts/schemas/training_log.schema.json",
    )
    path = Path(tmp_path) / "log.json"
    atomic_write_json(path, log)
    summary = Path(tmp_path) / "summary.json"
    atomic_write_json(summary, {"name": "rung0_vanilla"})
    with pytest.raises(ValueError, match="duplicate ladder run"):
        verified_inputs(path, [summary] * 7)
