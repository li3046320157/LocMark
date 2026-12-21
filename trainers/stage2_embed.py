from __future__ import annotations

import logging
import math
from collections.abc import Mapping, Sequence
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from config import ExperimentConfig
from utils.experiment import append_jsonl, load_checkpoint, save_checkpoint
from utils.metrics import evaluate_task, evaluate_watermarks
from watermark.layout import WatermarkSlot, extract_patches, write_patches_


@torch.no_grad()
def initialize_watermarks(
    encoder: nn.Module,
    parameters: Mapping[str, nn.Parameter],
    slots: Sequence[WatermarkSlot],
    payloads: torch.Tensor,
    saliency_masks: torch.Tensor,
    strength: float,
) -> torch.Tensor:
    slot_ids = torch.arange(len(slots), device=payloads.device)
    base_patches = extract_patches(parameters, slots).detach()
    target_patches = base_patches + strength * saliency_masks * encoder(payloads, slot_ids)
    write_patches_(parameters, slots, target_patches)
    return target_patches.detach()


def _learning_rate_factor(epoch: int, total_epochs: int, warmup_epochs: int, minimum_factor: float) -> float:
    if warmup_epochs > 0 and epoch < warmup_epochs:
        return max(minimum_factor, (epoch + 1) / warmup_epochs)
    remaining = max(1, total_epochs - warmup_epochs)
    progress = min(1.0, max(0.0, (epoch - warmup_epochs) / remaining))
    return minimum_factor + (1 - minimum_factor) * 0.5 * (1 + math.cos(math.pi * progress))


def train_host_model(
    model: nn.Module,
    encoder: nn.Module,
    decoder: nn.Module,
    parameters: Mapping[str, nn.Parameter],
    slots: Sequence[WatermarkSlot],
    payloads: torch.Tensor,
    saliency_masks: torch.Tensor,
    train_loader,
    val_loader,
    cfg: ExperimentConfig,
    run_dir: Path,
    key_fingerprint: str,
) -> Path:
    logging.info("Stage 2: embedding and fine-tuning %d block/component slots", len(slots))
    encoder.eval()
    decoder.eval()
    for parameter in encoder.parameters():
        parameter.requires_grad_(False)
    for parameter in decoder.parameters():
        parameter.requires_grad_(False)

    if cfg.trainable_target_only:
        target_ids = {id(parameter) for parameter in parameters.values()}
        for parameter in model.parameters():
            parameter.requires_grad_(id(parameter) in target_ids)
        for parameter in model.model.head.parameters():
            parameter.requires_grad_(True)
        logging.info("Stage 2 optimizer scope: watermarkable matrices and classification head")
    else:
        for parameter in model.parameters():
            parameter.requires_grad_(True)
        logging.info("Stage 2 optimizer scope: all host parameters")

    target_patches = initialize_watermarks(
        encoder,
        parameters,
        slots,
        payloads,
        saliency_masks,
        cfg.watermark_strength,
    )
    trainable_parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer_kwargs = {
        "lr": cfg.stage2_lr,
        "weight_decay": cfg.weight_decay,
    }
    optimizer = None
    if cfg.fused_optimizer and payloads.device.type == "cuda":
        try:
            optimizer = torch.optim.AdamW(trainable_parameters, fused=True, **optimizer_kwargs)
            logging.info("Stage 2 optimizer: fused AdamW")
        except (TypeError, RuntimeError) as error:
            logging.info("Fused AdamW unavailable; falling back to standard AdamW: %s", error)
    if optimizer is None:
        optimizer = torch.optim.AdamW(trainable_parameters, **optimizer_kwargs)
        logging.info("Stage 2 optimizer: standard AdamW")
    minimum_factor = cfg.stage2_min_lr / cfg.stage2_lr
    amp_enabled = cfg.amp and payloads.device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)
    slot_ids = torch.arange(len(slots), device=payloads.device)
    checkpoint_path = run_dir / "checkpoints" / "host_best.pt"
    history_path = run_dir / "stage2_metrics.jsonl"
    best_score = -float("inf")

    for epoch in range(cfg.stage2_epochs):
        current_factor = _learning_rate_factor(
            epoch, cfg.stage2_epochs, cfg.warmup_epochs, minimum_factor
        )
        for group in optimizer.param_groups:
            group["lr"] = cfg.stage2_lr * current_factor
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        steps = 0
        progress = tqdm(train_loader, desc=f"Stage 2 {epoch + 1}/{cfg.stage2_epochs}")
        for batch_index, (images, labels) in enumerate(progress):
            images = images.to(payloads.device, non_blocking=True)
            labels = labels.to(payloads.device, non_blocking=True)
            if batch_index % cfg.grad_accum_steps == 0:
                optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=amp_enabled):
                logits = model(images)
                task_loss = F.cross_entropy(logits, labels)
                current_patches = extract_patches(parameters, slots)
                patch_loss = F.mse_loss(current_patches, target_patches)
                bit_logits, slot_logits = decoder(current_patches)
                watermark_loss = F.binary_cross_entropy_with_logits(bit_logits, payloads)
                localization_loss = F.cross_entropy(slot_logits, slot_ids)
                loss = (
                    task_loss
                    + cfg.patch_reg_weight * patch_loss
                    + cfg.watermark_loss_weight
                    * (watermark_loss + cfg.localization_loss_weight * localization_loss)
                )
            scaled_loss = loss / cfg.grad_accum_steps
            scaler.scale(scaled_loss).backward()
            is_last_batch = cfg.max_train_batches is not None and batch_index + 1 >= cfg.max_train_batches
            should_step = ((batch_index + 1) % cfg.grad_accum_steps == 0) or is_last_batch
            if should_step:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable_parameters, cfg.grad_clip)
                scaler.step(optimizer)
                scaler.update()

            running_loss += loss.item()
            correct += logits.argmax(dim=1).eq(labels).sum().item()
            total += labels.numel()
            steps += 1
            progress.set_postfix(loss=f"{loss.item():.4f}", acc=f"{correct / max(total, 1):.4f}")
            if cfg.max_train_batches is not None and batch_index + 1 >= cfg.max_train_batches:
                break
        validation = evaluate_task(model, val_loader, payloads.device, cfg.max_eval_batches)
        watermark_summary, _ = evaluate_watermarks(
            decoder,
            extract_patches(parameters, slots),
            payloads,
            slots,
            cfg.bit_threshold,
            cfg.auth_threshold,
        )
        metrics = {
            "epoch": epoch + 1,
            "train_loss": running_loss / max(steps, 1),
            "train_accuracy": correct / max(total, 1),
            "val_loss": validation["loss"],
            "val_accuracy": validation["accuracy"],
            "watermark_bit_accuracy": watermark_summary["bit_accuracy"],
            "watermark_slot_accuracy": watermark_summary["slot_accuracy"],
            "learning_rate": optimizer.param_groups[0]["lr"],
        }
        append_jsonl(history_path, metrics)
        logging.info(
            "Stage 2 epoch %d: val_acc=%.4f bit_acc=%.4f slot_acc=%.4f",
            epoch + 1,
            metrics["val_accuracy"],
            metrics["watermark_bit_accuracy"],
            metrics["watermark_slot_accuracy"],
        )
        score = metrics["val_accuracy"] + 0.01 * (
            metrics["watermark_bit_accuracy"] + metrics["watermark_slot_accuracy"]
        )
        if score > best_score:
            best_score = score
            save_checkpoint(
                checkpoint_path,
                {
                    "model": model.state_dict(),
                    "encoder": encoder.state_dict(),
                    "decoder": decoder.state_dict(),
                    "epoch": epoch + 1,
                    "metrics": metrics,
                    "layout": [slot.to_dict() for slot in slots],
                    "key_fingerprint": key_fingerprint,
                    "dataset": cfg.dataset,
                    "embed_mode": cfg.embed_mode,
                },
            )

    checkpoint = load_checkpoint(checkpoint_path, payloads.device)
    model.load_state_dict(checkpoint["model"])
    encoder.load_state_dict(checkpoint["encoder"])
    decoder.load_state_dict(checkpoint["decoder"])
    return checkpoint_path
