from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from watermark.layout import WatermarkSlot, extract_patches


def _normalize(mask: torch.Tensor, maximum: float = 5.0) -> torch.Tensor:
    dims = tuple(range(1, mask.ndim))
    mean = mask.mean(dim=dims, keepdim=True).clamp_min(1e-8)
    return (mask / mean).clamp(max=maximum)


def compute_saliency_masks(
    model: nn.Module,
    parameters: Mapping[str, nn.Parameter],
    slots: Sequence[WatermarkSlot],
    mode: str,
    train_loader,
    device: torch.device,
    fisher_batches: int,
) -> torch.Tensor:
    base = extract_patches(parameters, slots).detach()
    if mode == "uniform":
        return torch.ones_like(base)
    if mode == "swem":
        return _normalize(base.abs())
    if mode == "threshold":
        flattened = base.abs().flatten(1)
        thresholds = torch.quantile(flattened.float(), 0.7, dim=1).view(-1, 1, 1, 1)
        return (base.abs() >= thresholds).to(base.dtype)
    if mode != "fisher":
        raise ValueError(f"Unsupported saliency mode: {mode}")

    logging.info("Estimating diagonal Fisher masks from %d training batches", fisher_batches)
    was_training = model.training
    model.train()
    fisher = torch.zeros_like(base, dtype=torch.float32)
    batches = 0
    for images, labels in train_loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        model.zero_grad(set_to_none=True)
        F.cross_entropy(model(images), labels).backward()
        for index, slot in enumerate(slots):
            gradient = parameters[slot.parameter_name].grad
            if gradient is None:
                continue
            fisher[index, 0].add_(
                gradient[
                    slot.row : slot.row + slot.patch_size,
                    slot.col : slot.col + slot.patch_size,
                ].detach().float().pow(2)
            )
        batches += 1
        if batches >= fisher_batches:
            break
    model.zero_grad(set_to_none=True)
    model.train(was_training)
    if batches == 0:
        raise RuntimeError("Cannot estimate Fisher masks from an empty training loader")
    fisher.div_(batches)
    inverse_sensitivity = torch.rsqrt(fisher + 1e-12)
    return _normalize(inverse_sensitivity.to(base.dtype))
