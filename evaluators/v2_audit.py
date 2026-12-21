"""Decoder-only audit shared by the supplementary evidence runners.

No training and no task evaluation happen here. Every measurement reads the
keyed patches through a verification state function; LocMark uses its
registered V2 decoder and the comparators plug in their own per-slot rule, so
all methods face exactly the same perturbations. Task accuracy for
function-changing attacks is taken from the formal attack runs that measured it.
"""
from __future__ import annotations

import hashlib
import json
import os
from contextlib import contextmanager
from pathlib import Path
from statistics import mean
from typing import Callable

import torch

from config import ExperimentConfig
from evaluators.audit import detection_metrics
from models.codec_net import HolographicDecoder
from models.vit_host import UniversalViT
from utils.attacks import apply_attack_
from utils.experiment import load_checkpoint
from utils.metrics import evaluate_watermarks
from watermark.layout import build_layout, extract_patches
from watermark.payload import key_fingerprint, payloads_for_slots

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_ACCEPT_RATE = 0.90
# Severity tiers fixed before any supplementary measurement from the maximum
# utility drop over all twelve formal V2 hosts in
# runs/paper_evidence/attacks/*/global_attacks__locked_suite:
#   benign <= 0.5 pp, moderate <= 2.5 pp, heavy <= 11 pp (mean ~2 pp), destructive >= 40 pp.
BENIGN_ATTACKS = (("quantization", 8), ("gaussian_noise", 0.001), ("magnitude_pruning", 0.9))
MODERATE_ATTACKS = (("uniform_noise", 0.005), ("magnitude_pruning", 0.7))
HEAVY_ATTACKS = (("gaussian_noise", 0.005), ("uniform_noise", 0.01))
DESTRUCTIVE_ATTACKS = (("random_pruning", 0.7), ("quantization", 4), ("svd_compression", 0.25))
SEVERITY_TIERS = {"benign": BENIGN_ATTACKS, "moderate": MODERATE_ATTACKS, "heavy": HEAVY_ATTACKS,
                  "destructive": DESTRUCTIVE_ATTACKS}
TRACE_KEYS = ("slot_precision", "slot_recall", "slot_f1", "block_precision", "block_recall",
              "component_precision", "component_recall", "false_positive_rate", "flagged_slot_count")
StateFn = Callable[[torch.nn.Module, list | None], dict]


def file_sha(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, value) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False))
    os.replace(temporary, path)


def read_json(path: Path):
    path = Path(path)
    return json.loads(path.read_text()) if path.is_file() else None


def reusable(path: Path, signature: dict):
    """Return a completed summary with identical provenance, else None."""
    previous = read_json(path)
    if previous and previous.get("status") == "completed" and previous.get("signature") == signature:
        return previous
    return None


@contextmanager
def restored(parameters):
    """Device-side backup of only the tensors an attack may touch."""
    backup = {name: p.detach().clone() for name, p in parameters.items()}
    try:
        yield
    finally:
        with torch.no_grad():
            for name, p in parameters.items():
                p.copy_(backup[name])


def build_model(cfg: ExperimentConfig, state: dict, device: torch.device) -> UniversalViT:
    model = UniversalViT(cfg.dataset, cfg.model_name, pretrained=False, gradient_checkpointing=False)
    model.load_state_dict(state)
    return model.to(device).eval()


def load_host(source: Path, decoder_path: Path, device: torch.device):
    """Frozen watermarked host with its keyed layout, payloads and a registered decoder."""
    source = Path(source)
    cfg = ExperimentConfig.load(source / "config.json")
    key = cfg.resolved_key_file.read_bytes()
    checkpoint = load_checkpoint(source / "checkpoints/host_best.pt", torch.device("cpu"))
    if checkpoint.get("key_fingerprint") != key_fingerprint(key):
        raise ValueError("Host key fingerprint mismatch: " + str(source))
    model = build_model(cfg, checkpoint["model"], device)
    parameters = model.watermark_parameters(cfg.components)
    slots = build_layout(parameters, key, cfg.model_name, cfg.watermark_patch_size)
    if checkpoint.get("layout") != [s.to_dict() for s in slots]:
        raise ValueError("Host layout mismatch: " + str(source))
    payloads = payloads_for_slots(key, slots, cfg.watermark_length, device)
    decoder = HolographicDecoder(cfg.watermark_length, len(slots), cfg.watermark_patch_size).to(device)
    decoder.load_state_dict(load_checkpoint(Path(decoder_path), torch.device("cpu"))["decoder"])
    decoder.eval()
    for p in decoder.parameters():
        p.requires_grad_(False)
    del checkpoint
    return cfg, model, decoder, slots, payloads


def slot_state(authenticated, bit_accuracy: float, slots, target_ids=None, extra=None) -> dict:
    """Common decision for any per-slot verifier: model accepted at >=90% authenticated slots."""
    rows = [{"slot_id": s.slot_id, "authenticated": bool(a)} for s, a in zip(slots, authenticated)]
    rate = sum(r["authenticated"] for r in rows) / len(rows)
    state = {"accepted": rate >= MODEL_ACCEPT_RATE, "bit_accuracy": float(bit_accuracy),
             "authenticated_slot_rate": rate, "flagged_slot_ids": [r["slot_id"] for r in rows if not r["authenticated"]],
             **(extra or {})}
    if target_ids is not None:
        trace = detection_metrics(rows, slots, target_ids)
        state.update({key: trace[key] for key in TRACE_KEYS})
    return state


def decoder_state_fn(decoder, slots, payloads, cfg) -> StateFn:
    """LocMark V2 rule: bit 0.5, slot 0.75, model accepted when at least 90% of slots authenticate."""
    def state(model, target_ids=None):
        parameters = model.watermark_parameters(cfg.components)
        summary, rows = evaluate_watermarks(decoder, extract_patches(parameters, slots), payloads, slots,
                                            cfg.bit_threshold, cfg.auth_threshold)
        return slot_state([r["authenticated"] for r in rows], summary["bit_accuracy"], slots, target_ids,
                          {"slot_id_accuracy": summary["slot_accuracy"]})
    return state


def watermark_state(decoder, model, slots, payloads, cfg, target_ids=None) -> dict:
    return decoder_state_fn(decoder, slots, payloads, cfg)(model, target_ids)


def audit_model(model, state: StateFn, slots, cfg, seed: int, attack_suite=None) -> dict:
    """Clean state, physical single-slot/block/component tampering, neighbor controls and global attacks."""
    torch.manual_seed(int(seed))
    parameters = model.watermark_parameters(cfg.components)
    result = {"clean": state(model, []), "single_slot": [], "neighbor": [], "block": [], "component": [], "global": []}
    for slot in slots:
        touched = {slot.parameter_name: parameters[slot.parameter_name]}
        for attack in ("slot_erase", "slot_reinitialize"):
            with restored(touched):
                apply_attack_(parameters, slots, attack, 1.0, target_slot_ids=[slot.slot_id])
                result["single_slot"].append({"slot_id": slot.slot_id, "block_id": slot.block_id,
                                              "component": slot.component, "attack": attack,
                                              **state(model, [slot.slot_id])})
        with restored(touched):
            apply_attack_(parameters, slots, "neighbor_erase", 1.0, target_slot_ids=[slot.slot_id], neighbor_offset=1)
            observed = state(model, [])
            result["neighbor"].append({"slot_id": slot.slot_id, "false_alarm": observed["flagged_slot_count"] > 0,
                                       "accepted": observed["accepted"], "flagged_slot_ids": observed["flagged_slot_ids"]})
    groups = [("block", "block_erase", block, [s.slot_id for s in slots if s.block_id == block])
              for block in sorted({s.block_id for s in slots})]
    groups += [("component", "component_erase", component, [s.slot_id for s in slots if s.component == component])
               for component in cfg.components]
    for kind, attack, label, ids in groups:
        touched = {s.parameter_name: parameters[s.parameter_name] for s in slots if s.slot_id in ids}
        with restored(touched):
            apply_attack_(parameters, slots, attack, 1.0, target_slot_ids=ids)
            result[kind].append({"target": label, **state(model, ids)})
    global_parameters = {n: p for n, p in model.named_parameters() if p.ndim == 2 and p.is_floating_point()}
    for spec in (attack_suite if attack_suite is not None else cfg.audit_attack_suite):
        with restored(global_parameters):
            apply_attack_(parameters, slots, spec["name"], spec["value"], global_parameters=global_parameters)
            result["global"].append({"attack": spec["name"], "value": spec["value"], **state(model, None)})
    return result


def tier_rate(rows, attacks):
    selected = [g for g in rows if (g["attack"], g["value"]) in attacks]
    return mean(float(g["accepted"]) for g in selected) if selected else None


def summarize_audit(audit: dict) -> dict:
    single, neighbor = audit["single_slot"], audit["neighbor"]
    benign = [g for g in audit["global"] if (g["attack"], g["value"]) in BENIGN_ATTACKS]
    return {
        "clean_accepted": audit["clean"]["accepted"], "clean_bit_accuracy": audit["clean"]["bit_accuracy"],
        "clean_flagged_slots": len(audit["clean"]["flagged_slot_ids"]),
        "single_slot_detection_rate": mean(float(r["slot_recall"] == 1.0) for r in single),
        "single_slot_f1": mean(r["slot_f1"] for r in single),
        "single_slot_block_recall": mean(r["block_recall"] for r in single),
        "single_slot_component_recall": mean(r["component_recall"] for r in single),
        "single_slot_false_positive_rate": mean(r["false_positive_rate"] for r in single),
        "single_slot_model_accepted_rate": mean(float(r["accepted"]) for r in single),
        "neighbor_detection_rate": mean(float(r["false_alarm"]) for r in neighbor),
        "block_erase_recall": mean(r["block_recall"] for r in audit["block"]),
        "block_erase_precision": mean(r["block_precision"] for r in audit["block"]),
        "component_erase_recall": mean(r["component_recall"] for r in audit["component"]),
        "benign_acceptance_rate": mean(float(g["accepted"]) for g in benign) if benign else None,
        "benign_alarm_free_rate": mean(float(g["accepted"] and not g["flagged_slot_ids"]) for g in benign) if benign else None,
        **{f"{tier}_acceptance_rate": tier_rate(audit["global"], attacks) for tier, attacks in SEVERITY_TIERS.items()},
        "global_acceptance": {f"{g['attack']}={g['value']}": g["accepted"] for g in audit["global"]},
        "global_authenticated_slot_rate": {f"{g['attack']}={g['value']}": g["authenticated_slot_rate"] for g in audit["global"]},
    }
