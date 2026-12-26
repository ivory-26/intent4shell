"""Core PyTorch training, tokenization, seeding, and evaluation loop for IntentFit (Issue #3)."""

from __future__ import annotations

import math
import os
import random
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

if __package__ in (None, ""):
    from checkpointing import (
        capture_rng_states,
        load_verified_checkpoint,
        restore_rng_states,
        save_atomic_epoch_checkpoint,
        save_validation_logits_archive,
    )
    from config import TrainingConfig
    from contracts_io import EXPECTED_NUM_LABELS, EXPECTED_QUIRKY_LABELS
    from train_data import (
        TextExample,
        collate_tokenized_batch,
        deterministic_epoch_order,
        make_dynamic_batch_indices,
    )
    from train_losses import compute_training_loss, compute_validation_nll_sum
    from train_optim import build_optimizer_and_scheduler
else:
    from .checkpointing import (
        capture_rng_states,
        load_verified_checkpoint,
        restore_rng_states,
        save_atomic_epoch_checkpoint,
        save_validation_logits_archive,
    )
    from .config import TrainingConfig
    from .contracts_io import EXPECTED_NUM_LABELS, EXPECTED_QUIRKY_LABELS
    from .train_data import (
        TextExample,
        collate_tokenized_batch,
        deterministic_epoch_order,
        make_dynamic_batch_indices,
    )
    from .train_losses import compute_training_loss, compute_validation_nll_sum
    from .train_optim import build_optimizer_and_scheduler


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, PyTorch CPU, and CUDA RNGs deterministically."""
    import torch

    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def verify_label_order(id2label: dict[str, str], *, num_labels: int = EXPECTED_NUM_LABELS) -> None:
    """Assert exact 77-label order including both quirky BANKING77 labels."""
    if len(id2label) != num_labels:
        raise ValueError(f"Expected {num_labels} labels, got {len(id2label)}.")
    for idx_str, expected in EXPECTED_QUIRKY_LABELS.items():
        if num_labels == EXPECTED_NUM_LABELS and id2label.get(idx_str) != expected:
            raise ValueError(
                f"Quirky label mismatch at {idx_str}: expected {expected!r}, got {id2label.get(idx_str)!r}."
            )


def tokenize_examples(
    examples: Sequence[TextExample],
    tokenizer: Any,
    *,
    max_length: int,
) -> list[dict[str, Any]]:
    """Tokenize examples with dynamic-padding-ready output and no token_type_ids."""
    encoded = tokenizer(
        [ex.text for ex in examples],
        add_special_tokens=True,
        truncation=True,
        max_length=max_length,
        padding=False,
        return_token_type_ids=False,
    )
    return [
        {
            "id": ex.id,
            "input_ids": encoded["input_ids"][i],
            "attention_mask": encoded["attention_mask"][i],
            "label": ex.label,
        }
        for i, ex in enumerate(examples)
    ]


def evaluate_model(
    model: Any,
    encoded_val: Sequence[dict[str, Any]],
    *,
    batch_size: int,
    pad_token_id: int,
    device: Any,
    num_labels: int = EXPECTED_NUM_LABELS,
) -> tuple[float, float, np.ndarray, np.ndarray, list[str]]:
    """Run eval/inference_mode forward pass computing unsmoothed FP32 NLL and ordered raw logits."""
    import torch

    model.eval()
    all_logits: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []
    all_ids: list[str] = []
    nll_sum = 0.0
    correct = 0
    total = 0

    batches = make_dynamic_batch_indices(list(range(len(encoded_val))), batch_size)
    oom_err = getattr(getattr(torch, "cuda", None), "OutOfMemoryError", ())
    with torch.inference_mode():
        for b_idx in batches:
            batch = collate_tokenized_batch(
                [encoded_val[i] for i in b_idx], pad_token_id=pad_token_id
            )
            input_ids = torch.tensor(batch["input_ids"], dtype=torch.long, device=device)
            attention_mask = torch.tensor(batch["attention_mask"], dtype=torch.long, device=device)
            labels = torch.tensor(batch["labels"], dtype=torch.long, device=device)
            try:
                logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
            except oom_err as exc:
                raise RuntimeError(
                    f"CUDA out of memory during evaluation (batch_size={batch_size}); "
                    "retry with a smaller eval batch size."
                ) from exc
            except RuntimeError as exc:
                if "out of memory" in str(exc).lower():
                    raise RuntimeError(
                        f"Out of memory during evaluation (batch_size={batch_size}); "
                        "retry with a smaller eval batch size."
                    ) from exc
                raise
            if logits.ndim != 2 or logits.shape[1] != num_labels:
                raise ValueError(
                    f"Expected val logits [B,{num_labels}], got {tuple(logits.shape)}."
                )
            if not torch.isfinite(logits).all():
                raise FloatingPointError("Non-finite validation logits detected.")
            nll_sum += compute_validation_nll_sum(logits, labels)
            preds = torch.argmax(logits.float(), dim=-1)
            correct += int((preds == labels).sum().item())
            total += int(labels.shape[0])
            all_logits.append(logits.float().cpu().numpy())
            all_labels.append(labels.cpu().numpy())
            all_ids.extend(batch["ids"])

    if total != len(encoded_val):
        raise RuntimeError(f"Validation coverage mismatch: {total} != {len(encoded_val)}.")
    return (
        nll_sum / float(total),
        correct / float(total),
        np.concatenate(all_logits, axis=0).astype(np.float32),
        np.concatenate(all_labels, axis=0).astype(np.int64),
        all_ids,
    )


def run_training_loop(
    *,
    cfg: TrainingConfig,
    model: Any,
    encoded_fit_fn: Callable[[int], tuple[list[dict[str, Any]], dict[str, Any] | None]],
    encoded_val: Sequence[dict[str, Any]],
    class_weights: Sequence[float] | None,
    out_dir: Path,
    id2label: dict[str, str],
    provenance_hashes: dict[str, str],
    device: Any,
    fold: int | None = None,
    pad_token_id: int = 0,
    num_labels: int = EXPECTED_NUM_LABELS,
    resume: bool = False,
    interrupt_after_epoch: int | None = None,
    max_epochs: int | None = None,
    smoke: bool = False,
) -> dict[str, Any]:
    """Execute custom PyTorch training loop with FP16 AMP, LLRD, R-Drop, and atomic resume."""
    import torch

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    model.to(device)

    use_amp = bool(cfg.raw["training"]["fp16_amp"]) and device.type == "cuda"
    epochs_to_run = int(max_epochs or cfg.epochs)
    batch_size = cfg.batch_size
    accum_steps = cfg.grad_accum_steps
    clip_norm = float(cfg.raw["training"]["gradient_clip_norm"])

    # Probe epoch-1 length to compute exact optimizer update count.
    ep1_rows, _ = encoded_fit_fn(1)
    batches_per_epoch = math.ceil(len(ep1_rows) / float(batch_size))
    updates_per_epoch = math.ceil(batches_per_epoch / float(accum_steps))
    total_updates = updates_per_epoch * cfg.epochs

    opt_cfg = cfg.raw["optimizer"]
    optimizer, scheduler, group_specs = build_optimizer_and_scheduler(
        model,
        head_lr=float(opt_cfg["head_lr"]),
        weight_decay=float(opt_cfg["weight_decay"]),
        llrd_decay=cfg.llrd_decay,
        schedule=str(opt_cfg["schedule"]),
        warmup_ratio=float(opt_cfg["warmup_ratio"]),
        total_steps=total_updates,
        betas=(float(opt_cfg["betas"][0]), float(opt_cfg["betas"][1])),
        eps=float(opt_cfg["eps"]),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    start_epoch = 1
    global_step = 0
    best_val_loss = float("inf")
    best_epoch: int | None = None
    history: list[dict[str, Any]] = []
    aug_summaries: list[dict[str, Any]] = []
    skipped_amp_steps = 0
    wall_start = time.perf_counter()
    prior_wall_s = 0.0

    ckpt_latest = out_dir / "checkpoint_latest.pt"
    if resume and not ckpt_latest.is_file():
        raise FileNotFoundError(f"Cannot resume without checkpoint: {ckpt_latest}")
    if not resume and ckpt_latest.exists():
        raise FileExistsError(f"Refusing to overwrite checkpoint: {ckpt_latest}")
    if resume:
        ckpt = load_verified_checkpoint(ckpt_latest, expected_hashes=provenance_hashes)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        if use_amp and ckpt.get("scaler_state_dict") is not None:
            scaler.load_state_dict(ckpt["scaler_state_dict"])
        restore_rng_states(ckpt["rng_states"])
        start_epoch = int(ckpt["epoch"]) + 1
        global_step = int(ckpt["global_step"])
        best_val_loss = float(ckpt["best_val_loss"])
        best_epoch = ckpt["best_epoch"]
        history = list(ckpt["history"])
        aug_summaries = list(ckpt.get("aug_summaries", []))
        prior_wall_s = float(ckpt.get("wall_time_s", 0.0))
        skipped_amp_steps = int(ckpt.get("skipped_amp_steps", 0))

    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    logits_dir = out_dir / "val_logits"

    for epoch in range(start_epoch, epochs_to_run + 1):
        ep_start = time.perf_counter()
        encoded_fit, aug_summary = encoded_fit_fn(epoch)
        if aug_summary is not None:
            aug_summaries.append({"epoch": epoch, **aug_summary})

        order = deterministic_epoch_order(len(encoded_fit), seed=cfg.seed, epoch=epoch)
        batches = make_dynamic_batch_indices(order, batch_size)
        model.train()
        optimizer.zero_grad(set_to_none=True)

        train_loss_sum = 0.0
        train_samples = 0
        for step_idx, b_idx in enumerate(batches, start=1):
            batch = collate_tokenized_batch(
                [encoded_fit[i] for i in b_idx], pad_token_id=pad_token_id
            )
            bsz = len(batch["labels"])
            input_ids = torch.tensor(batch["input_ids"], dtype=torch.long, device=device)
            attention_mask = torch.tensor(batch["attention_mask"], dtype=torch.long, device=device)
            labels = torch.tensor(batch["labels"], dtype=torch.long, device=device)
            if bool((labels < 0).any() or (labels >= num_labels).any()):
                raise ValueError("Training labels out of valid range.")

            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                logits1 = model(input_ids=input_ids, attention_mask=attention_mask).logits
                logits2 = (
                    model(input_ids=input_ids, attention_mask=attention_mask).logits
                    if cfg.rdrop_alpha > 0.0
                    else None
                )

            if logits1.ndim != 2 or logits1.shape[1] != num_labels:
                raise ValueError(f"Expected logits [B,{num_labels}], got {tuple(logits1.shape)}.")
            loss, loss_info = compute_training_loss(
                logits1,
                labels,
                logits2=logits2,
                label_smoothing=cfg.label_smoothing,
                class_weights=class_weights,
                rdrop_alpha=cfg.rdrop_alpha,
            )
            train_loss_sum += loss_info["total_loss"] * float(bsz)
            train_samples += bsz

            scaled_loss = loss / float(accum_steps)
            if use_amp:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

            if step_idx % accum_steps == 0 or step_idx == len(batches):
                if use_amp:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), clip_norm)
                    old_scale = scaler.get_scale()
                    scaler.step(optimizer)
                    scaler.update()
                    step_succeeded = scaler.get_scale() >= old_scale
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), clip_norm)
                    optimizer.step()
                    step_succeeded = True
                optimizer.zero_grad(set_to_none=True)
                if step_succeeded:
                    scheduler.step()
                    global_step += 1
                else:
                    skipped_amp_steps += 1

        if train_samples != len(encoded_fit):
            raise RuntimeError(
                f"Training coverage mismatch: {train_samples} != {len(encoded_fit)}."
            )

        val_loss, val_acc, val_logits, val_labels, val_ids = evaluate_model(
            model,
            encoded_val,
            batch_size=batch_size,
            pad_token_id=pad_token_id,
            device=device,
            num_labels=num_labels,
        )
        ep_time_s = time.perf_counter() - ep_start
        wall_time_s = prior_wall_s + (time.perf_counter() - wall_start)
        head_lr_now = float(optimizer.param_groups[-1]["lr"])
        train_loss_epoch = train_loss_sum / float(train_samples)

        # Fold holdout labels must never choose the model which produces their OOF logits.
        # For fold runs the best pointer denotes only the predeclared final epoch.
        is_best = (epoch == cfg.epochs) if fold is not None else val_loss < best_val_loss
        if is_best:
            best_val_loss = val_loss
            best_epoch = epoch

        entry = {
            "rung": cfg.rung,
            "fold": fold,
            "epoch": epoch,
            "train_loss": round(train_loss_epoch, 6),
            "val_loss": round(val_loss, 6),
            "val_acc": round(val_acc, 6),
            "lr": round(head_lr_now, 10),
            "epoch_time_s": round(ep_time_s, 3),
            "gpu": gpu_name,
            "seed": cfg.seed,
            "config_hash": cfg.config_hash,
            "wall_time_s": round(wall_time_s, 3),
            "params": {"total": int(total_params), "trainable": int(trainable_params)},
            "status": "smoke" if smoke else "measured",
        }
        history.append(entry)

        save_validation_logits_archive(
            logits_dir / f"epoch_{epoch}_val_logits.npz",
            logits_fp32=val_logits,
            labels=val_labels,
            ids=val_ids,
            id2label=id2label,
            meta={
                "rung": cfg.rung,
                "fold": fold,
                "epoch": epoch,
                "config_hash": cfg.config_hash,
                "seed": cfg.seed,
                "val_loss_unsmoothed": round(val_loss, 6),
                "val_acc": round(val_acc, 6),
                "provenance_hashes": provenance_hashes,
            },
        )
        save_atomic_epoch_checkpoint(
            out_dir,
            payload={
                "epoch": epoch,
                "global_step": global_step,
                "skipped_amp_steps": skipped_amp_steps,
                "best_val_loss": best_val_loss,
                "best_epoch": best_epoch,
                "history": history,
                "aug_summaries": aug_summaries,
                "wall_time_s": wall_time_s,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "scaler_state_dict": scaler.state_dict() if use_amp else None,
                "rng_states": capture_rng_states(),
                "provenance_hashes": provenance_hashes,
            },
            is_best=is_best,
        )
        if interrupt_after_epoch is not None and epoch == interrupt_after_epoch:
            break

    return {
        "rung": cfg.rung,
        "name": cfg.name,
        "fold": fold,
        "config_hash": cfg.config_hash,
        "seed": cfg.seed,
        "gpu": gpu_name,
        "epochs_completed": len(history),
        "global_step": global_step,
        "skipped_amp_steps": skipped_amp_steps,
        "best_epoch": best_epoch,
        "best_val_loss": round(best_val_loss, 6) if math.isfinite(best_val_loss) else None,
        "wall_time_s": round(prior_wall_s + (time.perf_counter() - wall_start), 3),
        "param_group_count": len(group_specs),
        "history": history,
        "aug_summaries": aug_summaries,
    }
