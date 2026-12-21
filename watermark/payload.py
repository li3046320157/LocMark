from __future__ import annotations

import hashlib
import hmac
import os
from pathlib import Path
from typing import Sequence

import torch

from watermark.layout import WatermarkSlot


def load_or_create_key(path: Path) -> bytes:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        key = path.read_bytes()
        if len(key) < 16:
            raise ValueError(f"Key file must contain at least 16 bytes: {path}")
        return key
    key = os.urandom(32)
    path.write_bytes(key)
    try:
        path.chmod(0o600)
    except OSError:
        pass
    return key


def key_fingerprint(key: bytes) -> str:
    return hashlib.sha256(key).hexdigest()[:16]


def _derive_bits(key: bytes, namespace: str, length: int) -> list[int]:
    output: list[int] = []
    counter = 0
    while len(output) < length:
        digest = hmac.new(key, f"{namespace}|{counter}".encode("utf-8"), hashlib.sha256).digest()
        for value in digest:
            output.extend((value >> shift) & 1 for shift in range(7, -1, -1))
        counter += 1
    return output[:length]


def payloads_for_slots(
    key: bytes,
    slots: Sequence[WatermarkSlot],
    watermark_length: int,
    device: torch.device,
) -> torch.Tensor:
    payloads = []
    for slot in slots:
        namespace = f"payload|block={slot.block_id}|component={slot.component}|slot={slot.slot_id}"
        payloads.append(_derive_bits(key, namespace, watermark_length))
    return torch.tensor(payloads, dtype=torch.float32, device=device)
