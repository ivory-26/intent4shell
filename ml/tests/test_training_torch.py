"""Optional real-PyTorch tests using a tiny random DistilBERT (skipped in lightweight CI)."""

from __future__ import annotations

from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from ml.src.config import load_training_config  # noqa: E402
from ml.src.train_fold import run_training_loop, seed_everything  # noqa: E402
from ml.src.train_losses import compute_rdrop_sym_kl_per_example, compute_training_loss  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_tiny_distilbert(num_labels: int = 77) -> transformers.DistilBertForSequenceClassification:
    cfg = transformers.DistilBertConfig(
        vocab_size=128,
        dim=32,
        hidden_dim=64,
        n_layers=2,
        n_heads=4,
        max_position_embeddings=32,
        num_labels=num_labels,
    )
    return transformers.DistilBertForSequenceClassification(cfg)


def _fake_encoded(n: int, prefix: str) -> list[dict[str, object]]:
    return [
        {
            "id": f"banking77:train:{prefix}{i:03d}",
            "input_ids": [1, (i % 50) + 2, (i % 40) + 3, 2],
            "attention_mask": [1, 1, 1, 1],
            "label": i % 77,
        }
        for i in range(n)
    ]


def test_rdrop_symmetry_zero_and_gradients_on_both_branches() -> None:
    z1 = torch.randn(4, 77, requires_grad=True)
    z2 = torch.randn(4, 77, requires_grad=True)
    labels = torch.tensor([0, 1, 2, 3])
    assert torch.allclose(compute_rdrop_sym_kl_per_example(z1, z1), torch.zeros(4), atol=1e-6)
    assert torch.allclose(
        compute_rdrop_sym_kl_per_example(z1, z2),
        compute_rdrop_sym_kl_per_example(z2, z1),
        atol=1e-6,
    )
    loss, info = compute_training_loss(
        z1, labels, logits2=z2, rdrop_alpha=0.5, label_smoothing=0.05
    )
    loss.backward()
    assert info["kl_sym_mean"] >= 0.0
    assert z1.grad is not None and torch.isfinite(z1.grad).all() and z1.grad.abs().sum() > 0
    assert z2.grad is not None and torch.isfinite(z2.grad).all() and z2.grad.abs().sum() > 0


def test_tiny_distilbert_interrupted_vs_uninterrupted_resume(tmp_path: Path) -> None:
    cfg = load_training_config(REPO_ROOT / "ml" / "configs" / "rung0_vanilla.yaml")
    id2label = {str(i): f"intent_{i}" for i in range(77)}
    fit_rows = _fake_encoded(24, "0")
    val_rows = _fake_encoded(12, "9")
    prov = {"config_hash": cfg.config_hash, "split_manifest_sha256": "a" * 64}

    seed_everything(42)
    m_full = _make_tiny_distilbert()
    res_full = run_training_loop(
        cfg=cfg,
        model=m_full,
        encoded_fit_fn=lambda _ep: (fit_rows, None),
        encoded_val=val_rows,
        class_weights=None,
        out_dir=tmp_path / "full",
        id2label=id2label,
        provenance_hashes=prov,
        device=torch.device("cpu"),
        max_epochs=2,
    )

    seed_everything(42)
    m_split = _make_tiny_distilbert()
    run_training_loop(
        cfg=cfg,
        model=m_split,
        encoded_fit_fn=lambda _ep: (fit_rows, None),
        encoded_val=val_rows,
        class_weights=None,
        out_dir=tmp_path / "split",
        id2label=id2label,
        provenance_hashes=prov,
        device=torch.device("cpu"),
        interrupt_after_epoch=1,
        max_epochs=2,
    )
    m_resume = _make_tiny_distilbert()
    res_resume = run_training_loop(
        cfg=cfg,
        model=m_resume,
        encoded_fit_fn=lambda _ep: (fit_rows, None),
        encoded_val=val_rows,
        class_weights=None,
        out_dir=tmp_path / "split",
        id2label=id2label,
        provenance_hashes=prov,
        device=torch.device("cpu"),
        resume=True,
        max_epochs=2,
    )

    assert res_full["epochs_completed"] == res_resume["epochs_completed"] == 2
    assert res_full["best_val_loss"] == pytest.approx(res_resume["best_val_loss"], abs=1e-5)
    assert res_full["history"][1]["train_loss"] == pytest.approx(
        res_resume["history"][1]["train_loss"], abs=1e-5
    )
