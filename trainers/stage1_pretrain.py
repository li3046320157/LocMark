from __future__ import annotations

import logging
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from config import ExperimentConfig
from utils.attacks import augment_patches
from utils.experiment import append_jsonl, load_checkpoint, save_checkpoint


@torch.no_grad()
def _codec_metrics(decoder: nn.Module, patches: torch.Tensor, payloads: torch.Tensor) -> dict:
    bit_logits, slot_logits = decoder(patches)
    bit_accuracy = (torch.sigmoid(bit_logits).round() == payloads).float().mean().item()
    slot_ids = torch.arange(payloads.shape[0], device=payloads.device)
    slot_accuracy = slot_logits.argmax(dim=1).eq(slot_ids).float().mean().item()
    return {"bit_accuracy": bit_accuracy, "slot_accuracy": slot_accuracy}


def train_codec(
    encoder: nn.Module,
    decoder: nn.Module,
    base_patches: torch.Tensor,
    saliency_masks: torch.Tensor,
    payloads: torch.Tensor,
    cfg: ExperimentConfig,
    run_dir: Path,
) -> dict:
    logging.info("Stage 1: pre-training codec for %d hierarchical slots", payloads.shape[0])
    optimizer = torch.optim.AdamW(
        list(encoder.parameters()) + list(decoder.parameters()),
        lr=cfg.stage1_lr,
        weight_decay=1e-5,
    )
    num_slots = payloads.shape[0]
    checkpoint_path = run_dir / "checkpoints" / "codec_best.pt"
    history_path = run_dir / "stage1_metrics.jsonl"
    best_score = -1.0

    for epoch in range(cfg.stage1_epochs):
        encoder.train()
        decoder.train()
        loss_sum = 0.0
        progress = tqdm(range(cfg.stage1_steps_per_epoch), desc=f"Stage 1 {epoch + 1}/{cfg.stage1_epochs}")
        for _ in progress:
            slot_ids = torch.randint(0, num_slots, (cfg.codec_batch_size,), device=payloads.device)
            batch_payloads = payloads[slot_ids]
            patterns = encoder(batch_payloads, slot_ids)
            embedded = base_patches[slot_ids] + cfg.watermark_strength * saliency_masks[slot_ids] * patterns
            distorted = augment_patches(embedded) if cfg.codec_augmentation else embedded
            bit_logits, slot_logits = decoder(distorted)
            bit_loss = F.binary_cross_entropy_with_logits(bit_logits, batch_payloads)
            slot_loss = F.cross_entropy(slot_logits, slot_ids)
            loss = bit_loss + slot_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(encoder.parameters()) + list(decoder.parameters()), cfg.grad_clip)
            optimizer.step()
            loss_sum += loss.item()
            progress.set_postfix(loss=f"{loss.item():.4f}")

        encoder.eval()
        decoder.eval()
        slot_ids = torch.arange(num_slots, device=payloads.device)
        with torch.no_grad():
            validation_patches = (
                base_patches
                + cfg.watermark_strength * saliency_masks * encoder(payloads, slot_ids)
            )
            metrics = _codec_metrics(decoder, validation_patches, payloads)
        metrics.update({"epoch": epoch + 1, "loss": loss_sum / cfg.stage1_steps_per_epoch})
        append_jsonl(history_path, metrics)
        score = metrics["bit_accuracy"] + metrics["slot_accuracy"]
        logging.info(
            "Stage 1 epoch %d: loss=%.4f bit_acc=%.4f slot_acc=%.4f",
            epoch + 1,
            metrics["loss"],
            metrics["bit_accuracy"],
            metrics["slot_accuracy"],
        )
        if score > best_score:
            best_score = score
            save_checkpoint(
                checkpoint_path,
                {
                    "encoder": encoder.state_dict(),
                    "decoder": decoder.state_dict(),
                    "epoch": epoch + 1,
                    "metrics": metrics,
                    "num_slots": num_slots,
                    "watermark_length": cfg.watermark_length,
                    "patch_size": cfg.watermark_patch_size,
                },
            )

    checkpoint = load_checkpoint(checkpoint_path, payloads.device)
    encoder.load_state_dict(checkpoint["encoder"])
    decoder.load_state_dict(checkpoint["decoder"])
    return checkpoint["metrics"]


def load_codec(encoder: nn.Module, decoder: nn.Module, path: Path, device: torch.device) -> dict:
    checkpoint = load_checkpoint(path, device)
    encoder.load_state_dict(checkpoint["encoder"])
    decoder.load_state_dict(checkpoint["decoder"])
    return checkpoint
