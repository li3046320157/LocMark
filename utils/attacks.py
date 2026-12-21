from __future__ import annotations

from contextlib import contextmanager
from collections.abc import Mapping, Sequence

import torch
import torch.nn as nn

from watermark.layout import WatermarkSlot


def _quantize_tensor(tensor: torch.Tensor, bits: int) -> torch.Tensor:
    maximum = tensor.abs().amax().clamp_min(1e-8)
    scale = (2 ** (bits - 1) - 1) / maximum
    return torch.round(tensor * scale) / scale


def augment_patches(patches: torch.Tensor) -> torch.Tensor:
    """Differentiable attack augmentation used by codec pre-training."""
    output = patches
    draw = torch.rand((), device=patches.device).item()
    if draw < 0.25:
        output = output + torch.randn_like(output) * 0.002
    elif draw < 0.50:
        quantized = _quantize_tensor(output, bits=8)
        output = output + (quantized - output).detach()
    elif draw < 0.75:
        keep_ratio = float(torch.empty((), device=patches.device).uniform_(0.7, 1.0).item())
        output = output * (torch.rand_like(output) < keep_ratio).to(output.dtype)
    return output


@contextmanager
def restore_parameters(parameters: Mapping[str, nn.Parameter]):
    backups = {name: parameter.detach().cpu().clone() for name, parameter in parameters.items()}
    try:
        yield
    finally:
        with torch.no_grad():
            for name, parameter in parameters.items():
                parameter.copy_(backups[name].to(parameter.device, dtype=parameter.dtype))


def _selected_slots(
    slots: Sequence[WatermarkSlot],
    target_slot_ids: Sequence[int] | None,
) -> list[WatermarkSlot]:
    if target_slot_ids is None:
        return list(slots)
    wanted = {int(slot_id) for slot_id in target_slot_ids}
    selected = [slot for slot in slots if slot.slot_id in wanted]
    found = {slot.slot_id for slot in selected}
    missing = sorted(wanted - found)
    if missing:
        raise ValueError(f"Unknown watermark slot ids: {missing}")
    return selected


def _patch(parameter: nn.Parameter, slot: WatermarkSlot) -> torch.Tensor:
    return parameter[
        slot.row : slot.row + slot.patch_size,
        slot.col : slot.col + slot.patch_size,
    ]


def _neighbor_start(parameter: nn.Parameter, slot: WatermarkSlot, offset: int) -> tuple[int, int]:
    rows, cols = parameter.shape
    delta = max(1, abs(int(offset))) * slot.patch_size
    row = slot.row + delta
    col = slot.col + delta
    if row > rows - slot.patch_size:
        row = max(0, slot.row - delta)
    if col > cols - slot.patch_size:
        col = max(0, slot.col - delta)
    if row == slot.row and rows > slot.patch_size:
        row = max(0, slot.row - slot.patch_size)
    if col == slot.col and cols > slot.patch_size:
        col = max(0, slot.col - slot.patch_size)
    return row, col


@torch.no_grad()
def apply_attack_(
    parameters: Mapping[str, nn.Parameter],
    slots: Sequence[WatermarkSlot],
    name: str,
    value: float,
    *,
    target_slot_ids: Sequence[int] | None = None,
    global_parameters: Mapping[str, nn.Parameter] | None = None,
    neighbor_offset: int = 1,
) -> None:
    """Apply a model attack in-place.

    ``parameters`` is the watermark registry used by the keyed layout. Global
    attacks can additionally receive all 2-D model parameters through
    ``global_parameters``; targeted attacks always operate on watermark slots.
    """
    watermark_scope = parameters
    global_scope = global_parameters if global_parameters is not None else parameters
    selected = _selected_slots(slots, target_slot_ids)

    if name in {"targeted_erase", "slot_erase", "block_erase", "component_erase"}:
        for slot in selected:
            _patch(watermark_scope[slot.parameter_name], slot).zero_()
        return

    if name == "neighbor_erase":
        for slot in selected:
            parameter = watermark_scope[slot.parameter_name]
            row, col = _neighbor_start(parameter, slot, neighbor_offset)
            parameter[row : row + slot.patch_size, col : col + slot.patch_size].zero_()
        return

    if name == "slot_reinitialize":
        for slot in selected:
            parameter = watermark_scope[slot.parameter_name]
            patch = _patch(parameter, slot)
            std = parameter.detach().float().std().clamp_min(1e-6).to(parameter.dtype)
            mean = parameter.detach().float().mean().to(parameter.dtype)
            patch.copy_(torch.randn_like(patch) * std + mean)
        return

    for parameter in global_scope.values():
        if parameter.ndim != 2:
            continue
        if name == "random_pruning":
            keep_ratio = float(value)
            parameter.mul_((torch.rand_like(parameter) < keep_ratio).to(parameter.dtype))
        elif name == "magnitude_pruning":
            keep_ratio = float(value)
            if keep_ratio <= 0:
                parameter.zero_()
            elif keep_ratio < 1:
                threshold = torch.quantile(parameter.detach().abs().float(), 1.0 - keep_ratio)
                parameter.mul_((parameter.abs() >= threshold).to(parameter.dtype))
        elif name == "quantization":
            parameter.copy_(_quantize_tensor(parameter, int(value)))
        elif name == "gaussian_noise":
            parameter.add_(torch.randn_like(parameter) * float(value))
        elif name == "uniform_noise":
            amplitude = abs(float(value))
            parameter.add_((torch.rand_like(parameter) * 2.0 - 1.0) * amplitude)
        elif name in {"structured_row_pruning", "structured_col_pruning"}:
            keep_ratio = min(1.0, max(0.0, float(value)))
            axis = 0 if name == "structured_row_pruning" else 1
            count = parameter.shape[axis]
            keep_count = max(1, int(round(count * keep_ratio))) if keep_ratio > 0 else 0
            if keep_count == 0:
                parameter.zero_()
            elif keep_count < count:
                scores = parameter.detach().abs().float().mean(dim=1 if axis == 0 else 0)
                keep_indices = scores.topk(keep_count, largest=True).indices
                mask = torch.zeros(count, dtype=torch.bool, device=parameter.device)
                mask[keep_indices] = True
                if axis == 0:
                    parameter.mul_(mask.view(-1, 1).to(parameter.dtype))
                else:
                    parameter.mul_(mask.view(1, -1).to(parameter.dtype))
        elif name == "svd_compression":
            keep_ratio = min(1.0, max(0.0, float(value)))
            if keep_ratio <= 0:
                parameter.zero_()
            elif keep_ratio < 1:
                rows, cols = parameter.shape
                rank = max(1, int(round(min(rows, cols) * keep_ratio)))
                matrix = parameter.detach().float()
                u, singular_values, vh = torch.linalg.svd(matrix, full_matrices=False)
                reconstructed = (u[:, :rank] * singular_values[:rank]) @ vh[:rank, :]
                parameter.copy_(reconstructed.to(dtype=parameter.dtype))
        else:
            raise ValueError(f"Unsupported attack: {name}")
