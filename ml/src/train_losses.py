"""FP32 supervised, label-smoothed, class-weighted, and R-Drop symmetric-KL losses."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any


def compute_ce_loss_per_example(
    logits: Any,
    labels: Any,
    *,
    label_smoothing: float = 0.0,
    class_weights: Any | None = None,
) -> Any:
    """Compute per-example cross-entropy in FP32 with optional smoothing and class weights."""
    import torch
    import torch.nn.functional as F

    logits_fp32 = logits.float()
    if logits_fp32.ndim != 2:
        raise ValueError(
            f"Expected 2D logits [batch, num_classes], got shape {tuple(logits_fp32.shape)}."
        )
    if labels.ndim != 1 or labels.shape[0] != logits_fp32.shape[0]:
        raise ValueError("labels must be 1D with the same batch size as logits.")
    if not (0.0 <= label_smoothing < 1.0):
        raise ValueError(f"label_smoothing must be in [0, 1), got {label_smoothing}.")

    weight_t = None
    if class_weights is not None:
        weight_t = torch.as_tensor(class_weights, dtype=torch.float32, device=logits_fp32.device)
        if weight_t.shape != (logits_fp32.shape[1],):
            raise ValueError(
                f"class_weights shape {tuple(weight_t.shape)} != ({logits_fp32.shape[1]},)."
            )

    # Compute per-example weighted CE explicitly so sample weighting is exact and unambiguous.
    per_ex = F.cross_entropy(
        logits_fp32,
        labels.long(),
        weight=weight_t,
        reduction="none",
        label_smoothing=float(label_smoothing),
    )
    if not torch.isfinite(per_ex).all():
        raise FloatingPointError("Non-finite per-example CE loss encountered.")
    return per_ex


def compute_rdrop_sym_kl_per_example(logits1: Any, logits2: Any) -> Any:
    """Compute per-example symmetric KL: KL(p1 || p2) + KL(p2 || p1) in FP32."""
    import torch
    import torch.nn.functional as F

    z1 = logits1.float()
    z2 = logits2.float()
    if z1.shape != z2.shape or z1.ndim != 2:
        raise ValueError(
            f"R-Drop logits must match [batch, C], got {tuple(z1.shape)} vs {tuple(z2.shape)}."
        )
    log_p1 = F.log_softmax(z1, dim=-1)
    log_p2 = F.log_softmax(z2, dim=-1)
    p1 = log_p1.exp()
    p2 = log_p2.exp()
    kl_12 = torch.sum(p1 * (log_p1 - log_p2), dim=-1)
    kl_21 = torch.sum(p2 * (log_p2 - log_p1), dim=-1)
    sym_kl = torch.clamp(kl_12 + kl_21, min=0.0)
    if not torch.isfinite(sym_kl).all():
        raise FloatingPointError("Non-finite R-Drop KL encountered.")
    return sym_kl


def compute_training_loss(
    logits1: Any,
    labels: Any,
    *,
    logits2: Any | None = None,
    label_smoothing: float = 0.0,
    class_weights: Sequence[float] | Any | None = None,
    rdrop_alpha: float = 0.0,
) -> tuple[Any, dict[str, float]]:
    """Compute sample-mean FP32 training loss for standard or R-Drop forward passes."""
    if rdrop_alpha > 0.0:
        if logits2 is None:
            raise ValueError("rdrop_alpha > 0 requires logits2 from a second dropout pass.")
        ce1 = compute_ce_loss_per_example(
            logits1, labels, label_smoothing=label_smoothing, class_weights=class_weights
        )
        ce2 = compute_ce_loss_per_example(
            logits2, labels, label_smoothing=label_smoothing, class_weights=class_weights
        )
        sym_kl = compute_rdrop_sym_kl_per_example(logits1, logits2)
        total_per_ex = 0.5 * (ce1 + ce2) + 0.5 * float(rdrop_alpha) * sym_kl
        loss = total_per_ex.mean()
        return loss, {
            "ce_mean": float((0.5 * (ce1 + ce2)).mean().detach().item()),
            "kl_sym_mean": float(sym_kl.mean().detach().item()),
            "total_loss": float(loss.detach().item()),
        }

    ce = compute_ce_loss_per_example(
        logits1, labels, label_smoothing=label_smoothing, class_weights=class_weights
    )
    loss = ce.mean()
    return loss, {
        "ce_mean": float(loss.detach().item()),
        "kl_sym_mean": 0.0,
        "total_loss": float(loss.detach().item()),
    }


def compute_validation_nll_sum(logits: Any, labels: Any) -> float:
    """Compute unsmoothed sum of cross-entropy NLL in FP32 for consistent model comparison."""
    import torch
    import torch.nn.functional as F

    z = logits.float()
    if not torch.isfinite(z).all():
        raise FloatingPointError("Non-finite validation logits encountered.")
    nll_sum = F.cross_entropy(z, labels.long(), reduction="sum")
    if not torch.isfinite(nll_sum):
        raise FloatingPointError("Non-finite validation NLL encountered.")
    return float(nll_sum.detach().item())
