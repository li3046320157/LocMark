from __future__ import annotations

import hashlib
import hmac
from dataclasses import asdict, dataclass
from typing import Mapping, Sequence

import torch
import torch.nn as nn


@dataclass(frozen=True)
class WatermarkSlot:
    slot_id: int
    block_id: int
    component: str
    parameter_name: str
    row: int
    col: int
    patch_size: int

    def to_dict(self) -> dict:
        return asdict(self)


def _parse_parameter_name(name: str) -> tuple[int, str]:
    parts = name.split(".")
    if len(parts) < 5 or parts[0] != "blocks":
        raise ValueError(f"Unexpected watermark parameter name: {name}")
    return int(parts[1]), ".".join(parts[2:-1])


def build_layout(
    parameters: Mapping[str, nn.Parameter],
    key: bytes,
    model_name: str,
    patch_size: int,
) -> list[WatermarkSlot]:
    slots: list[WatermarkSlot] = []
    for slot_id, (name, parameter) in enumerate(parameters.items()):
        if parameter.ndim != 2:
            raise ValueError(f"Watermark parameters must be matrices: {name} has shape {tuple(parameter.shape)}")
        rows, cols = parameter.shape
        if rows < patch_size or cols < patch_size:
            raise ValueError(f"Patch size {patch_size} does not fit {name} with shape {tuple(parameter.shape)}")
        digest = hmac.new(key, f"layout|{model_name}|{name}".encode("utf-8"), hashlib.sha256).digest()
        row = int.from_bytes(digest[:8], "big") % (rows - patch_size + 1)
        col = int.from_bytes(digest[8:16], "big") % (cols - patch_size + 1)
        block_id, component = _parse_parameter_name(name)
        slots.append(
            WatermarkSlot(
                slot_id=slot_id,
                block_id=block_id,
                component=component,
                parameter_name=name,
                row=row,
                col=col,
                patch_size=patch_size,
            )
        )
    return slots


def extract_patches(
    parameters: Mapping[str, nn.Parameter], slots: Sequence[WatermarkSlot]
) -> torch.Tensor:
    patches = []
    for slot in slots:
        parameter = parameters[slot.parameter_name]
        patch = parameter[
            slot.row : slot.row + slot.patch_size,
            slot.col : slot.col + slot.patch_size,
        ]
        patches.append(patch.unsqueeze(0))
    return torch.stack(patches, dim=0)


@torch.no_grad()
def write_patches_(
    parameters: Mapping[str, nn.Parameter],
    slots: Sequence[WatermarkSlot],
    patches: torch.Tensor,
) -> None:
    if len(slots) != patches.shape[0]:
        raise ValueError("Patch count does not match layout slot count")
    for slot, patch in zip(slots, patches):
        parameters[slot.parameter_name][
            slot.row : slot.row + slot.patch_size,
            slot.col : slot.col + slot.patch_size,
        ].copy_(patch.squeeze(0))
