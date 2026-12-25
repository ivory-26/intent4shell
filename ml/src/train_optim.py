"""LLRD parameter grouping (unique membership, bias/LayerNorm no-decay) and LR schedules."""

from __future__ import annotations

import math
from collections.abc import Iterable
from typing import Any

_NO_DECAY_SUBSTRINGS = (
    "bias",
    "LayerNorm.weight",
    "LayerNorm.bias",
    "layer_norm.weight",
    "layer_norm.bias",
)


def is_no_decay_param(name: str) -> bool:
    """Return True if *name* is a bias or LayerNorm parameter excluded from weight decay."""
    return any(token in name for token in _NO_DECAY_SUBSTRINGS)


def assign_distilbert_layer_bucket(name: str, *, num_layers: int = 6) -> str:
    """Map a DistilBERT parameter name to 'embeddings', 'layer_{i}', or 'head'."""
    if name.startswith(("pre_classifier", "classifier")):
        return "head"
    if "transformer.layer." in name:
        after = name.split("transformer.layer.", 1)[1]
        idx_str = after.split(".", 1)[0]
        idx = int(idx_str)
        if not (0 <= idx < num_layers):
            raise ValueError(f"Layer index {idx} out of range for num_layers={num_layers}: {name}")
        return f"layer_{idx}"
    if "embeddings" in name:
        return "embeddings"
    raise ValueError(f"Unrecognized DistilBERT parameter name for LLRD grouping: {name!r}")


def compute_bucket_lr(
    bucket: str, *, head_lr: float, llrd_decay: float, num_layers: int = 6
) -> float:
    """Compute layer-wise decayed learning rate (head -> top layer -> bottom -> embeddings)."""
    if head_lr <= 0.0:
        raise ValueError(f"head_lr must be > 0, got {head_lr}.")
    if not (0.0 < llrd_decay <= 1.0):
        raise ValueError(f"llrd_decay must be in (0, 1], got {llrd_decay}.")
    if llrd_decay == 1.0 or bucket == "head":
        return head_lr
    if bucket == "embeddings":
        return head_lr * (llrd_decay ** (num_layers + 1))
    if bucket.startswith("layer_"):
        layer_idx = int(bucket.split("_", 1)[1])
        exponent = num_layers - layer_idx
        return head_lr * (llrd_decay**exponent)
    raise ValueError(f"Unknown LLRD bucket: {bucket!r}")


def build_llrd_param_group_specs(
    named_params: Iterable[tuple[str, Any]],
    *,
    head_lr: float,
    weight_decay: float,
    llrd_decay: float = 1.0,
    num_layers: int = 6,
) -> list[dict[str, Any]]:
    """Pure-Python parameter grouping verifying every trainable parameter appears exactly once."""
    seen_ids: set[int] = set()
    trainable_count = 0
    buckets: dict[tuple[str, bool], list[Any]] = {}
    bucket_names: dict[tuple[str, bool], list[str]] = {}

    for name, param in named_params:
        if not getattr(param, "requires_grad", True):
            continue
        pid = id(param)
        if pid in seen_ids:
            raise ValueError(f"Duplicate trainable parameter encountered: {name!r}")
        seen_ids.add(pid)
        trainable_count += 1
        bucket = assign_distilbert_layer_bucket(name, num_layers=num_layers)
        no_decay = is_no_decay_param(name)
        key = (bucket, no_decay)
        buckets.setdefault(key, []).append(param)
        bucket_names.setdefault(key, []).append(name)

    if trainable_count == 0:
        raise ValueError("No trainable parameters found for optimizer grouping.")

    ordered_buckets = ["embeddings", *[f"layer_{i}" for i in range(num_layers)], "head"]
    groups: list[dict[str, Any]] = []
    grouped_total = 0
    for bucket in ordered_buckets:
        lr = compute_bucket_lr(
            bucket, head_lr=head_lr, llrd_decay=llrd_decay, num_layers=num_layers
        )
        for no_decay in (False, True):
            key = (bucket, no_decay)
            params = buckets.get(key)
            if not params:
                continue
            grouped_total += len(params)
            groups.append(
                {
                    "params": params,
                    "param_names": bucket_names[key],
                    "bucket": bucket,
                    "lr": lr,
                    "weight_decay": 0.0 if no_decay else float(weight_decay),
                }
            )
    if grouped_total != trainable_count:
        raise RuntimeError(
            f"Parameter group mismatch: grouped={grouped_total}, expected={trainable_count}."
        )
    return groups


def compute_lr_multiplier(
    step: int,
    *,
    total_steps: int,
    warmup_steps: int,
    schedule: str,
) -> float:
    """Compute multiplicative LR factor for linear or cosine schedule with optional warmup."""
    if total_steps <= 0:
        raise ValueError(f"total_steps must be positive, got {total_steps}.")
    if warmup_steps < 0 or warmup_steps >= total_steps:
        raise ValueError(f"warmup_steps ({warmup_steps}) must be in [0, {total_steps - 1}].")
    if step < 0:
        raise ValueError(f"step must be >= 0, got {step}.")
    if step >= total_steps:
        return 0.0
    if warmup_steps > 0 and step < warmup_steps:
        return float(step) / float(max(1, warmup_steps))
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    if schedule == "linear":
        return max(0.0, 1.0 - progress)
    if schedule == "cosine":
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))
    raise ValueError(f"Unsupported LR schedule: {schedule!r}")


def build_optimizer_and_scheduler(
    model: Any,
    *,
    head_lr: float,
    weight_decay: float,
    llrd_decay: float,
    schedule: str,
    warmup_ratio: float,
    total_steps: int,
    betas: tuple[float, float] = (0.9, 0.999),
    eps: float = 1e-8,
    num_layers: int | None = None,
) -> tuple[Any, Any, list[dict[str, Any]]]:
    """Build PyTorch AdamW + LambdaLR scheduler using verified LLRD parameter groups."""
    import torch

    if num_layers is None:
        num_layers = int(model.config.n_layers)
    specs = build_llrd_param_group_specs(
        model.named_parameters(),
        head_lr=head_lr,
        weight_decay=weight_decay,
        llrd_decay=llrd_decay,
        num_layers=num_layers,
    )
    torch_groups = [
        {
            "params": g["params"],
            "lr": g["lr"],
            "weight_decay": g["weight_decay"],
            "bucket": g["bucket"],
        }
        for g in specs
    ]
    optimizer = torch.optim.AdamW(torch_groups, betas=betas, eps=eps)
    warmup_steps = round(total_steps * warmup_ratio)
    warmup_steps = min(warmup_steps, max(0, total_steps - 1))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda s: compute_lr_multiplier(
            s, total_steps=total_steps, warmup_steps=warmup_steps, schedule=schedule
        ),
    )
    return optimizer, scheduler, specs
