"""Comparator schemes evaluated on the same keyed patches and decision rule as LocMark.

- PatchHMAC: fragile cryptographic integrity. The owner stores HMAC-SHA256 of
  each keyed patch (granularity="patch") or of the whole matrix that carries
  the slot (granularity="matrix"). Zero distortion and zero payload.
- QIMWatermark: classic semi-fragile dithered quantization index modulation.
  Each slot carries the same 64 keyed payload bits as LocMark, written into 64
  key-selected entries of its patch with step delta.
- ProjectionVerifier: Uchida-style white-box projection watermark (ViT
  adaptation trained in runs/paper_evidence/attacks/*/projection_baseline__lr1).

Every scheme reports per-slot authentication; the model is accepted when at
least 90% of slots authenticate, exactly as for LocMark.
"""
from __future__ import annotations

import hashlib
import hmac

import torch

from evaluators.v2_audit import slot_state
from watermark.layout import extract_patches

QIM_BITS_PER_SLOT = 64


def _patch_bytes(tensor: torch.Tensor) -> bytes:
    return tensor.detach().float().cpu().contiguous().numpy().tobytes()


class PatchHMAC:
    def __init__(self, key: bytes, slots, cfg, granularity: str = "patch"):
        if granularity not in ("patch", "matrix"):
            raise ValueError(granularity)
        self.key, self.slots, self.cfg, self.granularity = key, slots, cfg, granularity
        self.digests = None

    def _digest(self, model) -> list[bytes]:
        parameters = model.watermark_parameters(self.cfg.components)
        result = []
        for slot in self.slots:
            tensor = parameters[slot.parameter_name]
            if self.granularity == "patch":
                tensor = tensor[slot.row:slot.row + slot.patch_size, slot.col:slot.col + slot.patch_size]
            message = f"{self.granularity}|{slot.parameter_name}".encode() + _patch_bytes(tensor)
            result.append(hmac.new(self.key, message, hashlib.sha256).digest())
        return result

    def register(self, model) -> None:
        self.digests = self._digest(model)

    def state(self, model, target_ids=None) -> dict:
        matches = [hmac.compare_digest(a, b) for a, b in zip(self._digest(model), self.digests)]
        return slot_state(matches, sum(matches) / len(matches), self.slots, target_ids)


class QIMWatermark:
    def __init__(self, key: bytes, slots, payloads: torch.Tensor, cfg, delta: float):
        self.slots, self.payloads, self.cfg, self.delta = slots, payloads, cfg, float(delta)
        size = slots[0].patch_size ** 2
        self.positions, self.dither = [], []
        for slot in slots:
            seed = int.from_bytes(hmac.new(key, f"qim|{slot.slot_id}".encode(), hashlib.sha256).digest()[:8], "big") % (2 ** 63)
            generator = torch.Generator().manual_seed(seed)
            self.positions.append(torch.randperm(size, generator=generator)[:QIM_BITS_PER_SLOT])
            self.dither.append(torch.rand(QIM_BITS_PER_SLOT, generator=generator) * self.delta)

    def _lattice(self, values, dither, bits):
        offset = dither + bits * self.delta / 2
        return torch.round((values - offset) / self.delta) * self.delta + offset

    @torch.no_grad()
    def embed_(self, model) -> float:
        """Write the payload in place; returns the mean absolute weight change."""
        parameters = model.watermark_parameters(self.cfg.components)
        changes = []
        for index, slot in enumerate(self.slots):
            patch = parameters[slot.parameter_name][slot.row:slot.row + slot.patch_size, slot.col:slot.col + slot.patch_size]
            flat = patch.reshape(-1)
            positions = self.positions[index].to(flat.device)
            bits = self.payloads[index].to(flat)
            values = flat[positions]
            marked = self._lattice(values, self.dither[index].to(flat), bits)
            changes.append((marked - values).abs().mean().item())
            flat[positions] = marked
            patch.copy_(flat.view_as(patch))
        return sum(changes) / len(changes)

    @torch.no_grad()
    def state(self, model, target_ids=None) -> dict:
        patches = extract_patches(model.watermark_parameters(self.cfg.components), self.slots)
        accuracies = []
        for index in range(len(self.slots)):
            values = patches[index].reshape(-1)[self.positions[index].to(patches.device)]
            dither = self.dither[index].to(values)
            zero = (values - self._lattice(values, dither, torch.zeros_like(values))).abs()
            one = (values - self._lattice(values, dither, torch.ones_like(values))).abs()
            bits = (one < zero).to(values)
            accuracies.append(bits.eq(self.payloads[index].to(values)).float().mean().item())
        authenticated = [a >= self.cfg.auth_threshold for a in accuracies]
        return slot_state(authenticated, sum(accuracies) / len(accuracies), self.slots, target_ids)


class ProjectionVerifier:
    def __init__(self, projection: torch.Tensor, payloads: torch.Tensor, slots, cfg):
        self.projection, self.payloads, self.slots, self.cfg = projection, payloads, slots, cfg

    @torch.no_grad()
    def state(self, model, target_ids=None) -> dict:
        patches = extract_patches(model.watermark_parameters(self.cfg.components), self.slots).flatten(1).float()
        scores = torch.bmm(patches.unsqueeze(1), self.projection.to(patches)).squeeze(1) * 100
        matches = (scores >= 0).eq(self.payloads.to(patches.device).bool()).float()
        accuracies = matches.mean(1)
        return slot_state((accuracies >= self.cfg.auth_threshold).tolist(), matches.mean().item(), self.slots, target_ids)


def qim_step(cfg) -> float:
    """Fixed a priori: twice the dataset LocMark embedding strength."""
    return 2.0 * float(cfg.watermark_strength)


def payload_capacity(method: str) -> int:
    return {"locmark": 64, "qim": QIM_BITS_PER_SLOT, "projection": 64, "hmac_patch": 0, "hmac_matrix": 0}[method]


def describe() -> dict:
    return {"qim_step_rule": "delta = 2 x dataset watermark_strength; tolerates per-entry error below delta/4",
            "qim_bits_per_slot": QIM_BITS_PER_SLOT, "hmac": "HMAC-SHA256 over FP32 bytes",
            "decision": "model accepted at >=90% authenticated slots"}
