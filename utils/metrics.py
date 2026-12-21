from __future__ import annotations

import math
from collections.abc import Sequence

import torch
import torch.nn as nn

from watermark.layout import WatermarkSlot


@torch.no_grad()
def evaluate_task(
    model: nn.Module,
    loader,
    device: torch.device,
    max_batches: int | None = None,
) -> dict:
    was_training = model.training
    model.eval()
    correct = 0
    total = 0
    loss_sum = 0.0
    criterion = nn.CrossEntropyLoss(reduction="sum")
    for batch_index, (images, labels) in enumerate(loader):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        logits = model(images)
        loss_sum += criterion(logits, labels).item()
        correct += logits.argmax(dim=1).eq(labels).sum().item()
        total += labels.numel()
        if max_batches is not None and batch_index + 1 >= max_batches:
            break
    model.train(was_training)
    return {
        "loss": loss_sum / max(total, 1),
        "accuracy": correct / max(total, 1),
        "samples": total,
    }


def wilson_interval(successes: int, trials: int, z: float = 1.96) -> tuple[float, float]:
    if trials == 0:
        return 0.0, 0.0
    proportion = successes / trials
    denominator = 1 + z * z / trials
    center = (proportion + z * z / (2 * trials)) / denominator
    margin = z * math.sqrt(proportion * (1 - proportion) / trials + z * z / (4 * trials * trials)) / denominator
    return max(0.0, center - margin), min(1.0, center + margin)


def binomial_tail(successes: int, trials: int, probability: float = 0.5) -> float:
    if successes <= 0:
        return 1.0
    if successes > trials:
        return 0.0
    log_probability = (
        math.lgamma(trials + 1)
        - math.lgamma(successes + 1)
        - math.lgamma(trials - successes + 1)
        + successes * math.log(probability)
        + (trials - successes) * math.log1p(-probability)
    )
    term = math.exp(log_probability)
    total = term
    for count in range(successes, trials):
        term *= ((trials - count) / (count + 1)) * (probability / (1 - probability))
        total += term
    return min(1.0, total)


@torch.no_grad()
def evaluate_watermarks(
    decoder: nn.Module,
    patches: torch.Tensor,
    expected_payloads: torch.Tensor,
    slots: Sequence[WatermarkSlot],
    bit_threshold: float,
    auth_threshold: float,
) -> tuple[dict, list[dict]]:
    was_training = decoder.training
    decoder.eval()
    bit_logits, slot_logits = decoder(patches)
    bit_predictions = (torch.sigmoid(bit_logits) >= bit_threshold).to(expected_payloads.dtype)
    bit_matches = bit_predictions.eq(expected_payloads)
    predicted_slots = slot_logits.argmax(dim=1)
    expected_slots = torch.arange(len(slots), device=patches.device)
    rows = []
    for index, slot in enumerate(slots):
        accuracy = bit_matches[index].float().mean().item()
        predicted_slot_id = int(predicted_slots[index].item())
        if 0 <= predicted_slot_id < len(slots):
            predicted_slot_info = slots[predicted_slot_id]
            predicted_block = predicted_slot_info.block_id
            predicted_component = predicted_slot_info.component
            predicted_parameter = predicted_slot_info.parameter_name
        else:
            predicted_block = None
            predicted_component = None
            predicted_parameter = None
        rows.append(
            {
                "slot_id": slot.slot_id,
                "block_id": slot.block_id,
                "component": slot.component,
                "parameter_name": slot.parameter_name,
                "row": slot.row,
                "col": slot.col,
                "bit_accuracy": accuracy,
                "authenticated": accuracy >= auth_threshold,
                "predicted_slot": predicted_slot_id,
                "predicted_block": predicted_block,
                "predicted_component": predicted_component,
                "predicted_parameter_name": predicted_parameter,
                "slot_correct": bool(predicted_slots[index].eq(expected_slots[index]).item()),
            }
        )
    successes = int(bit_matches.sum().item())
    trials = int(bit_matches.numel())
    lower, upper = wilson_interval(successes, trials)
    summary = {
        "bit_accuracy": successes / trials,
        "slot_accuracy": predicted_slots.eq(expected_slots).float().mean().item(),
        "authenticated_slot_rate": sum(row["authenticated"] for row in rows) / len(rows),
        "bit_successes": successes,
        "bit_trials": trials,
        "bit_accuracy_ci95_low": lower,
        "bit_accuracy_ci95_high": upper,
        "random_guess_p_value": binomial_tail(successes, trials),
    }
    decoder.train(was_training)
    return summary, rows
