"""Offline CPU tests for LLRD groups, LR schedules, metrics, OOS probe, reports, and dry-run CLI."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from ml.src.contracts_io import atomic_write_json
from ml.src.eval_metrics import (
    compute_classification_metrics,
    compute_ece_equal_width,
    compute_energy_scores,
    compute_oos_auroc,
    exact_mcnemar_test,
    paired_bootstrap_ci,
    select_label_smoothing_from_auroc,
)
from ml.src.oos_probe import check_probe_train_overlap, load_oos_probe, split_oos_probe
from ml.src.splits import (
    EXPECTED_TEST_COUNT,
    EXPECTED_TRAIN_COUNT,
    build_compact_splits_contract,
    build_splits_manifest,
)
from ml.src.train_optim import (
    build_llrd_param_group_specs,
    compute_lr_multiplier,
)
from ml.src.train_reports import build_training_log_report

REPO_ROOT = Path(__file__).resolve().parents[2]
PROBE_PATH = REPO_ROOT / "ml" / "probes" / "oos_probe.csv"
SPLITS_SCHEMA_PATH = REPO_ROOT / "contracts" / "splits.schema.json"
TRAINING_LOG_SCHEMA = REPO_ROOT / "contracts" / "schemas" / "training_log.schema.json"
TRAIN_FOLD_SCRIPT = REPO_ROOT / "ml" / "src" / "train_fold.py"


def _fake_distilbert_params() -> list[tuple[str, SimpleNamespace]]:
    params: list[tuple[str, SimpleNamespace]] = [
        ("distilbert.embeddings.word_embeddings.weight", SimpleNamespace(requires_grad=True)),
        ("distilbert.embeddings.LayerNorm.weight", SimpleNamespace(requires_grad=True)),
        ("distilbert.embeddings.LayerNorm.bias", SimpleNamespace(requires_grad=True)),
    ]
    for i in range(6):
        params.append(
            (
                f"distilbert.transformer.layer.{i}.attention.q_lin.weight",
                SimpleNamespace(requires_grad=True),
            )
        )
        params.append(
            (
                f"distilbert.transformer.layer.{i}.attention.q_lin.bias",
                SimpleNamespace(requires_grad=True),
            )
        )
        params.append(
            (
                f"distilbert.transformer.layer.{i}.sa_layer_norm.weight",
                SimpleNamespace(requires_grad=True),
            )
        )
    params.extend(
        [
            ("pre_classifier.weight", SimpleNamespace(requires_grad=True)),
            ("pre_classifier.bias", SimpleNamespace(requires_grad=True)),
            ("classifier.weight", SimpleNamespace(requires_grad=True)),
            ("classifier.bias", SimpleNamespace(requires_grad=True)),
            ("frozen.dummy", SimpleNamespace(requires_grad=False)),
        ]
    )
    return params


def test_llrd_group_order_unique_membership_and_no_decay() -> None:
    named = _fake_distilbert_params()
    trainable = sum(1 for _, p in named if p.requires_grad)
    specs = build_llrd_param_group_specs(
        named, head_lr=3e-5, weight_decay=0.01, llrd_decay=0.90, num_layers=6
    )
    grouped_names = [n for g in specs for n in g["param_names"]]
    assert len(grouped_names) == len(set(grouped_names)) == trainable

    lr_by_bucket = {g["bucket"]: g["lr"] for g in specs}
    assert lr_by_bucket["head"] == pytest.approx(3e-5)
    assert lr_by_bucket["layer_5"] < lr_by_bucket["head"]
    assert lr_by_bucket["layer_0"] < lr_by_bucket["layer_5"]
    assert lr_by_bucket["embeddings"] < lr_by_bucket["layer_0"]

    for g in specs:
        for pname in g["param_names"]:
            if "bias" in pname or "LayerNorm" in pname or "layer_norm" in pname:
                assert g["weight_decay"] == 0.0
            else:
                assert g["weight_decay"] == 0.01


def test_lr_schedules_linear_and_cosine() -> None:
    assert compute_lr_multiplier(0, total_steps=100, warmup_steps=0, schedule="linear") == 1.0
    assert compute_lr_multiplier(
        50, total_steps=100, warmup_steps=0, schedule="linear"
    ) == pytest.approx(0.5)
    assert compute_lr_multiplier(100, total_steps=100, warmup_steps=0, schedule="linear") == 0.0

    assert compute_lr_multiplier(0, total_steps=100, warmup_steps=10, schedule="cosine") == 0.0
    assert compute_lr_multiplier(
        10, total_steps=100, warmup_steps=10, schedule="cosine"
    ) == pytest.approx(1.0)
    assert compute_lr_multiplier(
        55, total_steps=100, warmup_steps=10, schedule="cosine"
    ) == pytest.approx(0.5)
    assert compute_lr_multiplier(100, total_steps=100, warmup_steps=10, schedule="cosine") == 0.0


def test_metrics_energy_auroc_ls_rule_bootstrap_and_mcnemar() -> None:
    # Sharp logits = lower energy (more ID-like); flat logits = higher energy (more OOS-like).
    id_logits = np.full((20, 77), -2.0)
    id_logits[:, 0] = 6.0
    oos_logits = np.zeros((20, 77))
    id_e = compute_energy_scores(id_logits)
    oos_e = compute_energy_scores(oos_logits)
    assert float(np.mean(oos_e)) > float(np.mean(id_e))
    res_oos = compute_oos_auroc(id_logits, oos_logits)
    assert res_oos["auroc"] == pytest.approx(1.0)

    assert (
        select_label_smoothing_from_auroc({0.0: 0.90, 0.05: 0.895, 0.10: 0.87})[
            "selected_label_smoothing"
        ]
        == 0.05
    )
    assert (
        select_label_smoothing_from_auroc({0.0: 0.90, 0.05: 0.885, 0.10: 0.85})[
            "selected_label_smoothing"
        ]
        == 0.0
    )

    # Classification metrics & ECE sanity.
    labels = np.zeros(20, dtype=np.int64)
    m = compute_classification_metrics(id_logits, labels, num_labels=77, rare_class_ids=[0])
    assert m["accuracy"] == 1.0
    assert m["rare_class_recall"]["recall"] == 1.0
    assert 0.0 <= compute_ece_equal_width(np.eye(77)[labels], labels) < 1e-12

    # Paired bootstrap & McNemar.
    worse = np.full((20, 77), -2.0)
    worse[:, 1] = 6.0
    worse[:10, 0] = 8.0
    ci = paired_bootstrap_ci(worse, id_logits, labels, metric="accuracy", n_resamples=500, seed=42)
    assert ci["delta_b_minus_a"] == pytest.approx(0.5)
    assert ci["ci_95_low"] > 0.0
    mc = exact_mcnemar_test(worse, id_logits, labels)
    assert mc["b_only_correct"] == 10 and mc["a_only_correct"] == 0
    assert mc["p_value_exact"] < 0.01


def test_oos_probe_valid_disjoint_split_and_overlap_guard() -> None:
    rows = load_oos_probe(PROBE_PATH)
    assert len(rows) >= 200
    assert sum(1 for r in rows if r["subtype"].startswith("far_")) >= 100
    assert sum(1 for r in rows if r["subtype"].startswith("near_")) >= 100
    assert all(r["source"] == "synthetic_authored_draft" for r in rows)

    c1, e1, meta1 = split_oos_probe(rows, seed=42)
    c2, e2, meta2 = split_oos_probe(rows, seed=42)
    assert meta1 == meta2
    assert [r["id"] for r in c1] == [r["id"] for r in c2]
    assert [r["id"] for r in e1] == [r["id"] for r in e2]
    assert not ({r["id"] for r in c1} & {r["id"] for r in e1})

    # Overlap check must catch exact/normalized matches.
    with pytest.raises(ValueError, match="overlaps training texts"):
        check_probe_train_overlap(rows, [rows[0]["text"].lower()])
    assert (
        check_probe_train_overlap(rows, ["completely unrelated sample sentence"])["overlap_count"]
        == 0
    )


def test_training_log_report_schema_and_duplicate_key_rejection() -> None:
    entry = {
        "rung": 0,
        "fold": None,
        "epoch": 1,
        "train_loss": 0.9,
        "val_loss": 0.7,
        "val_acc": 0.8,
        "lr": 2e-5,
        "epoch_time_s": 10.0,
        "gpu": "CPU",
        "seed": 42,
        "config_hash": "a" * 64,
        "wall_time_s": 12.0,
        "params": {"total": 100, "trainable": 100},
        "status": "measured",
    }
    report = build_training_log_report(
        entries=[entry],
        runs=[{"rung": 0, "fold": None, "config_hash": "a" * 64, "seed": 42, "status": "measured"}],
        git_sha="b" * 40,
        config_sha256="c" * 64,
        provenance="illustrative",
        generated_at="2026-12-24T00:00:00Z",
        schema_path=TRAINING_LOG_SCHEMA,
    )
    assert len(report["entries"]) == 1
    with pytest.raises(ValueError, match="Duplicate training_log entry"):
        build_training_log_report(
            entries=[entry, dict(entry)],
            runs=[],
            git_sha="b" * 40,
            config_sha256="c" * 64,
            provenance="illustrative",
            generated_at="2026-12-24T00:00:00Z",
            schema_path=TRAINING_LOG_SCHEMA,
        )


def test_train_fold_dry_run_cli_all_rungs(tmp_path: Path) -> None:
    base, remainder = divmod(EXPECTED_TRAIN_COUNT, 77)
    labels = [cls for cls in range(77) for _ in range(base + (1 if cls < remainder else 0))]
    full_manifest, _fit, _val = build_splits_manifest(
        labels,
        EXPECTED_TEST_COUNT,
        generated_at="2026-12-24T00:00:00Z",
        generated_by="test-fixture",
        schema_path=SPLITS_SCHEMA_PATH,
    )
    compact_contract = build_compact_splits_contract(
        full_manifest, generated_at=None, schema_path=SPLITS_SCHEMA_PATH
    )
    splits_path = tmp_path / "splits.json"
    contract_path = tmp_path / "contracts_splits.json"
    atomic_write_json(splits_path, full_manifest)
    atomic_write_json(contract_path, compact_contract)

    for cfg_name in (
        "rung0_vanilla.yaml",
        "rung1_llrd_ls.yaml",
        "rung2_rdrop.yaml",
        "rung3_classweight.yaml",
        "rung4_aug.yaml",
    ):
        proc = subprocess.run(
            [
                sys.executable,
                str(TRAIN_FOLD_SCRIPT),
                "--config",
                str(REPO_ROOT / "ml" / "configs" / cfg_name),
                "--splits-path",
                str(splits_path),
                "--contract-path",
                str(contract_path),
                "--dry-run",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        assert "DRY_RUN OK" in proc.stdout
