from __future__ import annotations

import csv
import hashlib
import json
import logging
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from config import ExperimentConfig
from utils.attacks import apply_attack_, restore_parameters
from utils.experiment import save_json
from utils.metrics import evaluate_task, evaluate_watermarks
from watermark.layout import WatermarkSlot, extract_patches
from watermark.payload import payloads_for_slots


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _plot_training(run_dir: Path) -> None:
    source = run_dir / "stage2_metrics.jsonl"
    if not source.exists():
        return
    records = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not records:
        return
    epochs = [row["epoch"] for row in records]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(epochs, [row["train_accuracy"] for row in records], label="train")
    axes[0].plot(epochs, [row["val_accuracy"] for row in records], label="validation")
    axes[0].set(xlabel="Epoch", ylabel="Accuracy", title="Task accuracy")
    axes[0].legend()
    axes[1].plot(epochs, [row["watermark_bit_accuracy"] for row in records], label="bit")
    axes[1].plot(epochs, [row["watermark_slot_accuracy"] for row in records], label="slot")
    axes[1].set(xlabel="Epoch", ylabel="Accuracy", title="Watermark verification")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(run_dir / "results" / "training_curves.png", dpi=220)
    plt.close(fig)


def _plot_localization(run_dir: Path, rows: list[dict], components: tuple[str, ...]) -> None:
    blocks = sorted({int(row["block_id"]) for row in rows})
    matrix = np.full((len(blocks), len(components)), np.nan, dtype=float)
    for row in rows:
        matrix[int(row["block_id"]), components.index(row["component"])] = float(row["bit_accuracy"])
    fig, axis = plt.subplots(figsize=(8, 6))
    image = axis.imshow(matrix, vmin=0.0, vmax=1.0, cmap="viridis", aspect="auto")
    axis.set_xticks(range(len(components)), components, rotation=25, ha="right")
    axis.set_yticks(range(len(blocks)), blocks)
    axis.set(xlabel="Component", ylabel="Transformer block", title="Hierarchical watermark bit accuracy")
    fig.colorbar(image, ax=axis, label="Bit accuracy")
    fig.tight_layout()
    fig.savefig(run_dir / "results" / "localization_heatmap.png", dpi=220)
    plt.close(fig)


def _plot_attacks(run_dir: Path, rows: list[dict]) -> None:
    labels = [f"{row['attack']}\n{row['value']}" for row in rows]
    x = np.arange(len(rows))
    fig, axis = plt.subplots(figsize=(max(10, len(rows) * 1.2), 4.5))
    axis.plot(x, [row["task_accuracy"] for row in rows], marker="o", label="task")
    axis.plot(x, [row["bit_accuracy"] for row in rows], marker="s", label="watermark bits")
    axis.plot(x, [row["slot_accuracy"] for row in rows], marker="^", label="slot localization")
    axis.set_xticks(x, labels, rotation=30, ha="right")
    axis.set_ylim(0.0, 1.02)
    axis.set_ylabel("Accuracy")
    axis.set_title("Robustness under model attacks")
    axis.legend()
    fig.tight_layout()
    fig.savefig(run_dir / "results" / "attack_robustness.png", dpi=220)
    plt.close(fig)


def evaluate_experiment(
    model: nn.Module,
    decoder: nn.Module,
    parameters: Mapping[str, nn.Parameter],
    slots: Sequence[WatermarkSlot],
    payloads: torch.Tensor,
    key: bytes,
    test_loader,
    cfg: ExperimentConfig,
    run_dir: Path,
) -> dict:
    logging.info("Evaluating clean task, 48-slot localization, statistics, and attack robustness")
    global_parameters = OrderedDict(
        (name, parameter)
        for name, parameter in model.named_parameters()
        if parameter.ndim == 2 and parameter.is_floating_point()
    )
    clean_task = evaluate_task(model, test_loader, payloads.device, cfg.max_eval_batches)
    clean_watermark, clean_rows = evaluate_watermarks(
        decoder,
        extract_patches(parameters, slots),
        payloads,
        slots,
        cfg.bit_threshold,
        cfg.auth_threshold,
    )
    wrong_key = hashlib.sha256(key + b"|wrong-key-control").digest()
    wrong_payloads = payloads_for_slots(wrong_key, slots, cfg.watermark_length, payloads.device)
    wrong_key_summary, _ = evaluate_watermarks(
        decoder,
        extract_patches(parameters, slots),
        wrong_payloads,
        slots,
        cfg.bit_threshold,
        cfg.auth_threshold,
    )
    _write_csv(run_dir / "results" / "clean_slot_metrics.csv", clean_rows)

    attack_rows: list[dict] = []
    attack_slot_rows: list[dict] = []
    for attack in cfg.attack_suite:
        with restore_parameters(global_parameters):
            apply_attack_(
                parameters,
                slots,
                attack["name"],
                attack["value"],
                global_parameters=global_parameters,
            )
            task = evaluate_task(model, test_loader, payloads.device, cfg.max_eval_batches)
            watermark, slot_rows = evaluate_watermarks(
                decoder,
                extract_patches(parameters, slots),
                payloads,
                slots,
                cfg.bit_threshold,
                cfg.auth_threshold,
            )
            attack_rows.append(
                {
                    "attack": attack["name"],
                    "value": attack["value"],
                    "task_accuracy": task["accuracy"],
                    "bit_accuracy": watermark["bit_accuracy"],
                    "slot_accuracy": watermark["slot_accuracy"],
                    "authenticated_slot_rate": watermark["authenticated_slot_rate"],
                    "random_guess_p_value": watermark["random_guess_p_value"],
                }
            )
            for row in slot_rows:
                attack_slot_rows.append({"attack": attack["name"], "value": attack["value"], **row})
        logging.info(
            "Attack %s=%s: task=%.4f bit=%.4f slot=%.4f",
            attack["name"],
            attack["value"],
            attack_rows[-1]["task_accuracy"],
            attack_rows[-1]["bit_accuracy"],
            attack_rows[-1]["slot_accuracy"],
        )

    _write_csv(run_dir / "results" / "attack_summary.csv", attack_rows)
    _write_csv(run_dir / "results" / "attack_slot_metrics.csv", attack_slot_rows)
    summary = {
        "dataset": cfg.dataset,
        "embed_mode": cfg.embed_mode,
        "num_slots": len(slots),
        "clean_task": clean_task,
        "clean_watermark": clean_watermark,
        "wrong_key_control": wrong_key_summary,
        "attacks": attack_rows,
    }
    save_json(run_dir / "results" / "summary.json", summary)
    _plot_training(run_dir)
    _plot_localization(run_dir, clean_rows, cfg.components)
    _plot_attacks(run_dir, attack_rows)
    return summary
