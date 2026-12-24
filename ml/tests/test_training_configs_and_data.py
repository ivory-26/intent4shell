"""Offline CPU tests for training configs, class weights, dynamic batching, and augmentation."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest

from ml.src.augmentation import (
    METHODS,
    apply_dropped_punctuation,
    apply_keyboard_typo,
    augment_fit_examples,
    build_augmentation_report,
)
from ml.src.config import (
    compute_config_hash,
    load_training_config,
    validate_training_config,
)
from ml.src.contracts_io import ContractValidationError, load_json, validate_label_map
from ml.src.train_data import (
    TextExample,
    collate_tokenized_batch,
    compute_inverse_sqrt_class_weights,
    deterministic_epoch_order,
    make_dynamic_batch_indices,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIGS_DIR = REPO_ROOT / "ml" / "configs"
LABEL_MAP_PATH = REPO_ROOT / "contracts" / "label_map.json"
AUG_SCHEMA_PATH = REPO_ROOT / "contracts" / "schemas" / "augmentation_report.schema.json"
ALL_RUNG_CONFIGS = [
    "rung0_vanilla.yaml",
    "rung1_llrd_ls.yaml",
    "rung1_ls0.yaml",
    "rung1_ls10.yaml",
    "rung2_rdrop.yaml",
    "rung3_classweight.yaml",
    "rung4_aug.yaml",
]


@pytest.mark.parametrize("filename", ALL_RUNG_CONFIGS)
def test_all_rung_configs_load_and_hash_uniquely(filename: str) -> None:
    cfg = load_training_config(CONFIGS_DIR / filename)
    assert len(cfg.config_hash) == 64
    assert cfg.config_hash == compute_config_hash(cfg.raw)
    assert cfg.epochs == 3
    assert cfg.seed == 42
    assert cfg.max_length == 128


def test_ls_variant_configs_have_distinct_hashes_and_match_otherwise() -> None:
    c0 = load_training_config(CONFIGS_DIR / "rung1_ls0.yaml")
    c05 = load_training_config(CONFIGS_DIR / "rung1_llrd_ls.yaml")
    c10 = load_training_config(CONFIGS_DIR / "rung1_ls10.yaml")
    assert len({c0.config_hash, c05.config_hash, c10.config_hash}) == 3
    assert (c0.label_smoothing, c05.label_smoothing, c10.label_smoothing) == (0.0, 0.05, 0.10)
    assert c0.raw["optimizer"] == c05.raw["optimizer"] == c10.raw["optimizer"]


@pytest.mark.parametrize(
    "mutator,match",
    [
        (lambda c: c.__setitem__("unknown_key", 1), "unknown keys"),
        (
            lambda c: c["dataset"].__setitem__("train_file", "data/test-00000.parquet"),
            "training file",
        ),
        (lambda c: c["dataset"].__setitem__("revision", "a" * 40), "dataset.revision"),
        (lambda c: c["model"].__setitem__("id", "bert-base-uncased"), "model.id"),
        (lambda c: c["model"].__setitem__("revision", "b" * 40), "model.revision"),
        (lambda c: c["tokenizer"].__setitem__("use_token_type_ids", True), "use_token_type_ids"),
        (lambda c: c["training"].__setitem__("early_stopping", True), "early_stopping"),
        (lambda c: c["training"].__setitem__("grad_accum_steps", 2), "effective_batch_size"),
        (lambda c: c["paths"].__setitem__("output_dir", "contracts/bad"), "contracts/"),
        (lambda c: c["paths"].__setitem__("output_dir", "artifacts/test_out.json"), "sealed-test"),
        (
            lambda c: c["paths"].__setitem__(
                "augmentation_report_out", c["paths"]["training_log_out"]
            ),
            "distinct files",
        ),
        (lambda c: c["regularization"].__setitem__("label_smoothing", 0.25), "label_smoothing"),
        (lambda c: c.__setitem__("rung", 5), "0..4"),
    ],
)
def test_invalid_training_configs_rejected(mutator: Any, match: str) -> None:
    base = load_training_config(CONFIGS_DIR / "rung0_vanilla.yaml").raw
    bad = copy.deepcopy(base)
    mutator(bad)
    with pytest.raises(ContractValidationError, match=match):
        validate_training_config(bad)


def test_inverse_sqrt_class_weights_normalized_mean_one() -> None:
    labels = [0] * 100 + [1] * 25 + [2] * 4
    weights = compute_inverse_sqrt_class_weights(labels, num_labels=3)
    assert len(weights) == 3
    assert abs(sum(weights) / 3.0 - 1.0) < 1e-12
    assert weights[2] > weights[1] > weights[0]
    with pytest.raises(ValueError, match="All 4 classes"):
        compute_inverse_sqrt_class_weights(labels, num_labels=4)


def test_deterministic_epoch_order_and_dynamic_padding_retains_partial() -> None:
    o1 = deterministic_epoch_order(70, seed=42, epoch=1)
    o2 = deterministic_epoch_order(70, seed=42, epoch=1)
    o3 = deterministic_epoch_order(70, seed=42, epoch=2)
    assert o1 == o2 and o1 != o3
    assert sorted(o1) == list(range(70))
    batches = make_dynamic_batch_indices(o1, batch_size=32)
    assert [len(b) for b in batches] == [32, 32, 6]

    padded = collate_tokenized_batch(
        [
            {"id": "a", "input_ids": [101, 10, 102], "attention_mask": [1, 1, 1], "label": 1},
            {
                "id": "b",
                "input_ids": [101, 10, 20, 30, 102],
                "attention_mask": [1, 1, 1, 1, 1],
                "label": 2,
            },
        ],
        pad_token_id=0,
    )
    assert padded["input_ids"][0] == [101, 10, 102, 0, 0]
    assert padded["attention_mask"][0] == [1, 1, 1, 0, 0]
    assert "token_type_ids" not in padded


def _synthetic_fit_examples(n: int = 120) -> list[TextExample]:
    templates = [
        "Please help me understand why this message keeps showing up!",
        "I can't figure out where to update my home address, please advise.",
        "They haven't responded to my earlier email about the issue?",
        "I'm looking for instructions about changing preferences in the app.",
        "Could someone explain why that option disappeared yesterday?",
        "I don't know which button opens the settings menu, thanks!",
        "Where should I look to review my recent activity history?",
        "I've tried refreshing the page twice, yet it remains stuck.",
        "Do not hesitate to share steps for updating my contact details.",
        "It's unclear whether my profile changes saved properly today.",
        "Could you clarify how long verification usually takes to finish?",
        "I haven't received the confirmation notice in my inbox yet!",
        "Please tell me where I can view notifications inside the portal.",
        "I won't be able to check my laptop until later this evening.",
        "Is there a simple guide explaining how preferences are stored?",
        "That's not the screen I expected to see after logging in.",
        "We aren't receiving any alerts when new updates become available?",
        "I didn't notice the toggle button near the bottom of the screen.",
        "Can someone point me toward the correct help article, please?",
        "What's the usual way to rename a saved preference on mobile?",
        "I cannot locate the dropdown menu mentioned in the instructions.",
        "The screen keeps loading slowly whenever I open my profile page.",
        "They didn't mention that extra confirmation step in the guide!",
        "I'm curious where I should submit feedback about the interface.",
    ]
    return [
        TextExample(id=f"banking77:train:{i:05d}", text=templates[i % len(templates)], label=i % 77)
        for i in range(n)
    ]


def test_augmentation_deterministic_safe_and_schema_valid() -> None:
    id2label = validate_label_map(load_json(LABEL_MAP_PATH))
    fit_rows = _synthetic_fit_examples(120)

    aug1, s1 = augment_fit_examples(fit_rows, id2label, rate=0.12, seed=42, fold=0, epoch=1)
    aug2, s2 = augment_fit_examples(fit_rows, id2label, rate=0.12, seed=42, fold=0, epoch=1)
    assert [(x.id, x.text, x.label) for x in aug1] == [(x.id, x.text, x.label) for x in aug2]
    assert s1["rows_augmented"] == s2["rows_augmented"]
    assert 0.10 <= s1["realized_rate"] <= 0.15
    assert set(s1["by_method"].keys()) == set(METHODS)
    # Parent IDs and labels must stay identical.
    assert [x.id for x in aug1] == [x.id for x in fit_rows]
    assert [x.label for x in aug1] == [x.label for x in fit_rows]
    assert (
        sum(1 for a, b in zip(fit_rows, aug1, strict=True) if a.text != b.text)
        == s1["rows_augmented"]
    )

    # Protected fintech/currency/decimal text must not corrupt digits.
    import random

    protected = "Refund $49.50 USD not received on 2026-12-01?"
    assert apply_keyboard_typo(protected, random.Random(0)) is None
    punct_out = apply_dropped_punctuation(protected, random.Random(0))
    assert punct_out is not None and "$49.50" in punct_out and "2026-12-01" in punct_out

    report = build_augmentation_report(
        summary=s1,
        git_sha="a" * 40,
        config_sha256="b" * 64,
        seed=42,
        split_n=len(fit_rows),
        provenance="illustrative",
        schema_path=AUG_SCHEMA_PATH,
        generated_at="2026-12-24T00:00:00Z",
    )
    assert report["applied_to"] == "train_fold_only"
    assert report["never_on"] == ["val", "test", "oos"]
    assert len(report["examples"]) >= 10
    assert all(
        ex["label_changed"] is False and ex["before"] != ex["after"] for ex in report["examples"]
    )
    for forbidden_key in ("types", "n_rows_augmented", "labels_preserved"):
        assert forbidden_key not in report
