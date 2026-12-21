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


def _list_text(values: Sequence[object]) -> str:
    return json.dumps(list(values), separators=(",", ":"))


def _unique_in_order(values: Sequence[object]) -> list[object]:
    result: list[object] = []
    for value in values:
        if value not in result:
            result.append(value)
    return result


def detection_metrics(
    slot_rows: Sequence[Mapping[str, object]],
    slots: Sequence[WatermarkSlot],
    target_slot_ids: Sequence[int],
) -> dict:
    """Turn per-slot authentication into ground-truth tamper metrics."""
    all_ids = {slot.slot_id for slot in slots}
    target_ids = {int(slot_id) for slot_id in target_slot_ids}
    observed = {int(row["slot_id"]): row for row in slot_rows}
    flagged = {slot_id for slot_id, row in observed.items() if not bool(row["authenticated"])}
    true_positive = flagged & target_ids
    false_positive = flagged - target_ids
    false_negative = target_ids - flagged
    true_negative = all_ids - target_ids - flagged

    def ratio(numerator: int, denominator: int) -> float:
        return numerator / denominator if denominator else 0.0

    target_blocks = {slot.block_id for slot in slots if slot.slot_id in target_ids}
    flagged_blocks = {slot.block_id for slot in slots if slot.slot_id in flagged}
    target_components = {slot.component for slot in slots if slot.slot_id in target_ids}
    flagged_components = {slot.component for slot in slots if slot.slot_id in flagged}
    block_tp = target_blocks & flagged_blocks
    component_tp = target_components & flagged_components
    slot_precision = ratio(len(true_positive), len(flagged)) if target_ids else (1.0 if not flagged else 0.0)
    slot_recall = ratio(len(true_positive), len(target_ids)) if target_ids else 1.0
    slot_f1 = (
        2.0 * slot_precision * slot_recall / (slot_precision + slot_recall)
        if slot_precision + slot_recall
        else 0.0
    )
    return {
        "target_slot_count": len(target_ids),
        "flagged_slot_count": len(flagged),
        "true_positive_slots": len(true_positive),
        "false_positive_slots": len(false_positive),
        "false_negative_slots": len(false_negative),
        "true_negative_slots": len(true_negative),
        "slot_precision": slot_precision,
        "slot_recall": slot_recall,
        "slot_f1": slot_f1,
        "block_precision": ratio(len(block_tp), len(flagged_blocks))
        if target_ids
        else (1.0 if not flagged_blocks else 0.0),
        "block_recall": ratio(len(block_tp), len(target_blocks)) if target_ids else 1.0,
        "component_precision": ratio(len(component_tp), len(flagged_components))
        if target_ids
        else (1.0 if not flagged_components else 0.0),
        "component_recall": ratio(len(component_tp), len(target_components))
        if target_ids
        else 1.0,
        "false_positive_rate": ratio(len(false_positive), len(all_ids - target_ids)),
        "target_slot_ids": sorted(target_ids),
        "flagged_slot_ids": sorted(flagged),
        "false_positive_slot_ids": sorted(false_positive),
        "target_block_ids": sorted(target_blocks),
        "flagged_block_ids": sorted(flagged_blocks),
        "target_components": sorted(target_components),
        "flagged_components": sorted(flagged_components),
    }


def _case_summary(
    case: Mapping[str, object],
    slots: Sequence[WatermarkSlot],
    slot_rows: Sequence[dict],
    target_slot_ids: Sequence[int],
    task: dict | None,
) -> dict:
    metrics = detection_metrics(slot_rows, slots, target_slot_ids)
    summary = {
        "case_id": case["case_id"],
        "kind": case["kind"],
        "attack": case["attack"],
        "value": case["value"],
        "operation_slot_ids": list(case.get("operation_slot_ids", [])),
        "target_slot_ids": metrics.pop("target_slot_ids"),
        "flagged_slot_ids": metrics.pop("flagged_slot_ids"),
        "false_positive_slot_ids": metrics.pop("false_positive_slot_ids"),
        "target_block_ids": metrics.pop("target_block_ids"),
        "flagged_block_ids": metrics.pop("flagged_block_ids"),
        "target_components": metrics.pop("target_components"),
        "flagged_components": metrics.pop("flagged_components"),
        "task_evaluated": task is not None,
        "task_accuracy": None if task is None else task["accuracy"],
        "task_loss": None if task is None else task["loss"],
        **metrics,
    }
    return summary


def _run_case(
    model: nn.Module,
    decoder: nn.Module,
    parameters: Mapping[str, nn.Parameter],
    global_parameters: Mapping[str, nn.Parameter],
    slots: Sequence[WatermarkSlot],
    payloads: torch.Tensor,
    test_loader,
    cfg: ExperimentConfig,
    case: Mapping[str, object],
    target_slot_ids: Sequence[int],
    evaluate_task_case: bool,
) -> tuple[dict, list[dict]]:
    with restore_parameters(global_parameters):
        apply_attack_(
            parameters,
            slots,
            str(case["attack"]),
            float(case["value"]),
            target_slot_ids=case.get("operation_slot_ids"),
            global_parameters=global_parameters,
            neighbor_offset=cfg.audit_neighbor_offset,
        )
        task = evaluate_task(model, test_loader, payloads.device, cfg.max_eval_batches) if evaluate_task_case else None
        watermark, rows = evaluate_watermarks(
            decoder,
            extract_patches(parameters, slots),
            payloads,
            slots,
            cfg.bit_threshold,
            cfg.auth_threshold,
        )
        enriched_rows = []
        target_set = {int(slot_id) for slot_id in target_slot_ids}
        operation_set = {int(slot_id) for slot_id in case.get("operation_slot_ids", [])}
        for row in rows:
            enriched_rows.append(
                {
                    "case_id": case["case_id"],
                    "kind": case["kind"],
                    "attack": case["attack"],
                    "value": case["value"],
                    "operation_slot": row["slot_id"] in operation_set,
                    "ground_truth_target": row["slot_id"] in target_set,
                    "detected_anomaly": not row["authenticated"],
                    **row,
                }
            )
        summary = _case_summary(case, slots, enriched_rows, target_slot_ids, task)
        summary["bit_accuracy"] = watermark["bit_accuracy"]
        summary["slot_accuracy"] = watermark["slot_accuracy"]
        summary["authenticated_slot_rate"] = watermark["authenticated_slot_rate"]
        summary["random_guess_p_value"] = watermark["random_guess_p_value"]
        return summary, enriched_rows


def _matrix_csv(path: Path, matrix: np.ndarray, row_name: str, labels: Sequence[object]) -> None:
    rows = []
    for index, label in enumerate(labels):
        row = {row_name: label}
        row.update({str(column): int(matrix[index, column]) for column in range(matrix.shape[1])})
        rows.append(row)
    _write_csv(path, rows)


def _plot_audit_attacks(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    if not rows:
        return
    labels = [f"{row['attack']}\n{row['value']}" for row in rows]
    x = np.arange(len(rows))
    fig, axis = plt.subplots(figsize=(max(12, len(rows) * 1.15), 5))
    axis.plot(x, [float(row["task_accuracy"] or 0.0) for row in rows], marker="o", label="task")
    axis.plot(x, [float(row["bit_accuracy"]) for row in rows], marker="s", label="watermark bits")
    axis.plot(x, [float(row["slot_recall"]) for row in rows], marker="^", label="tamper slot recall")
    axis.set_xticks(x, labels, rotation=35, ha="right")
    axis.set_ylim(0.0, 1.02)
    axis.set_ylabel("Score")
    axis.set_title("Extended robustness attacks")
    axis.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)


def _plot_traceability(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    selected = [row for row in rows if row["kind"] in {"single_slot", "block", "component", "multi_slot"}]
    if not selected:
        return
    labels = [str(row["case_id"]).replace("_", "\n") for row in selected]
    x = np.arange(len(selected))
    fig, axis = plt.subplots(figsize=(max(12, len(selected) * 0.55), 5))
    axis.plot(x, [float(row["slot_recall"]) for row in selected], label="slot recall")
    axis.plot(x, [float(row["block_recall"]) for row in selected], label="block recall")
    axis.plot(x, [float(row["component_recall"]) for row in selected], label="component recall")
    axis.set_xticks(x, labels, rotation=75, ha="right", fontsize=7)
    axis.set_ylim(0.0, 1.02)
    axis.set_ylabel("Recall")
    axis.set_title("Ground-truth localization traceability")
    axis.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)


def _plot_heatmap(path: Path, matrix: np.ndarray, labels: Sequence[object], title: str) -> None:
    fig, axis = plt.subplots(figsize=(8, 7))
    image = axis.imshow(matrix, vmin=0.0, vmax=1.0, cmap="magma", aspect="auto")
    axis.set_xticks(range(len(labels)), labels, rotation=70, ha="right")
    axis.set_yticks(range(len(labels)), labels)
    axis.set_title(title)
    fig.colorbar(image, ax=axis, label="Detected")
    fig.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)


@torch.no_grad()
def _threshold_sweep(
    decoder: nn.Module,
    patches: torch.Tensor,
    clean_payloads: torch.Tensor,
    wrong_payloads: torch.Tensor,
    slots: Sequence[WatermarkSlot],
) -> list[dict]:
    was_training = decoder.training
    decoder.eval()
    clean_logits, _ = decoder(patches)
    wrong_logits, _ = decoder(patches)
    clean_probabilities = torch.sigmoid(clean_logits)
    wrong_probabilities = torch.sigmoid(wrong_logits)
    clean_bit_accuracy = clean_probabilities.ge(0.5).eq(clean_payloads).float().mean(dim=1)
    wrong_bit_accuracy = wrong_probabilities.ge(0.5).eq(wrong_payloads).float().mean(dim=1)
    decoder.train(was_training)

    thresholds = [round(value, 2) for value in np.arange(0.50, 0.96, 0.05)]
    rows = []
    for threshold in thresholds:
        clean_authenticated = int(clean_bit_accuracy.ge(threshold).sum().item())
        wrong_authenticated = int(wrong_bit_accuracy.ge(threshold).sum().item())
        rows.append(
            {
                "auth_threshold": threshold,
                "clean_authenticated_slots": clean_authenticated,
                "clean_authenticated_rate": clean_authenticated / max(len(slots), 1),
                "wrong_key_authenticated_slots": wrong_authenticated,
                "wrong_key_false_auth_rate": wrong_authenticated / max(len(slots), 1),
                "clean_mean_bit_accuracy": float(clean_bit_accuracy.mean().item()),
                "wrong_key_mean_bit_accuracy": float(wrong_bit_accuracy.mean().item()),
            }
        )
    return rows


def _plot_threshold_sweep(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    if not rows:
        return
    thresholds = [float(row["auth_threshold"]) for row in rows]
    clean = [float(row["clean_authenticated_rate"]) for row in rows]
    wrong = [float(row["wrong_key_false_auth_rate"]) for row in rows]
    fig, axis = plt.subplots(figsize=(7, 4.5))
    axis.plot(thresholds, clean, marker="o", label="clean authentication rate")
    axis.plot(thresholds, wrong, marker="s", label="wrong-key false authentication rate")
    axis.axvline(0.75, color="black", linestyle="--", linewidth=1, label="default threshold")
    axis.set_xlabel("Authentication threshold")
    axis.set_ylabel("Rate")
    axis.set_ylim(-0.02, 1.02)
    axis.set_title("Authentication threshold sensitivity")
    axis.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)


def evaluate_audit_experiment(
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
    """Run extended attacks and ground-truth localization without retraining."""
    audit_dir = run_dir / "results" / "audit"
    audit_dir.mkdir(parents=True, exist_ok=True)
    all_slot_ids = [slot.slot_id for slot in slots]
    global_parameters = OrderedDict(
        (name, parameter)
        for name, parameter in model.named_parameters()
        if parameter.ndim == 2 and parameter.is_floating_point()
    )
    logging.info(
        "Audit: %d global matrices, %d watermark slots, %d extended attacks",
        len(global_parameters),
        len(slots),
        len(cfg.audit_attack_suite),
    )

    clean_task = evaluate_task(model, test_loader, payloads.device, cfg.max_eval_batches)
    clean_watermark, _ = evaluate_watermarks(
        decoder,
        extract_patches(parameters, slots),
        payloads,
        slots,
        cfg.bit_threshold,
        cfg.auth_threshold,
    )
    wrong_key = hashlib.sha256(key + b"|wrong-key-control").digest()
    wrong_payloads = payloads_for_slots(wrong_key, slots, cfg.watermark_length, payloads.device)
    threshold_rows = _threshold_sweep(
        decoder,
        extract_patches(parameters, slots),
        payloads,
        wrong_payloads,
        slots,
    )

    global_summaries: list[dict] = []
    global_slot_rows: list[dict] = []
    for index, attack in enumerate(cfg.audit_attack_suite):
        case = {
            "case_id": f"global_{index:02d}_{attack['name']}_{attack['value']}",
            "kind": "global_attack",
            "attack": attack["name"],
            "value": attack["value"],
            "operation_slot_ids": all_slot_ids,
        }
        summary, rows = _run_case(
            model,
            decoder,
            parameters,
            global_parameters,
            slots,
            payloads,
            test_loader,
            cfg,
            case,
            all_slot_ids,
            True,
        )
        global_summaries.append(summary)
        global_slot_rows.extend(rows)
        logging.info(
            "Audit attack %s=%s: task=%.4f bits=%.4f slot_recall=%.4f",
            attack["name"],
            attack["value"],
            summary["task_accuracy"],
            summary["bit_accuracy"],
            summary["slot_recall"],
        )

    trace_summaries: list[dict] = []
    trace_slot_rows: list[dict] = []
    single_slot_cases: list[tuple[int, set[int]]] = []
    block_cases: list[tuple[int, set[int]]] = []
    component_cases: list[tuple[str, set[int]]] = []
    target_slots = list(slots)
    if cfg.audit_max_targets is not None:
        target_slots = target_slots[: cfg.audit_max_targets]

    def add_case(
        case_id: str,
        kind: str,
        attack: str,
        value: float,
        operation_ids: Sequence[int],
        truth_ids: Sequence[int],
        task_eval: bool = False,
    ) -> None:
        case = {
            "case_id": case_id,
            "kind": kind,
            "attack": attack,
            "value": value,
            "operation_slot_ids": list(operation_ids),
        }
        summary, rows = _run_case(
            model,
            decoder,
            parameters,
            global_parameters,
            slots,
            payloads,
            test_loader,
            cfg,
            case,
            truth_ids,
            task_eval,
        )
        trace_summaries.append(summary)
        trace_slot_rows.extend(rows)

    for slot in target_slots:
        add_case(
            f"single_slot_erase_s{slot.slot_id:02d}",
            "single_slot",
            "slot_erase",
            1.0,
            [slot.slot_id],
            [slot.slot_id],
        )
        single_slot_cases.append((slot.slot_id, set(trace_summaries[-1]["flagged_slot_ids"])))
        add_case(
            f"single_slot_reinit_s{slot.slot_id:02d}",
            "single_slot",
            "slot_reinitialize",
            1.0,
            [slot.slot_id],
            [slot.slot_id],
        )
        single_slot_cases.append((slot.slot_id, set(trace_summaries[-1]["flagged_slot_ids"])))
        add_case(
            f"negative_neighbor_s{slot.slot_id:02d}",
            "negative_control",
            "neighbor_erase",
            1.0,
            [slot.slot_id],
            [],
        )

    block_ids = _unique_in_order([slot.block_id for slot in slots])
    for block_id in block_ids:
        ids = [slot.slot_id for slot in slots if slot.block_id == block_id]
        add_case(
            f"block_erase_b{int(block_id):02d}",
            "block",
            "block_erase",
            1.0,
            ids,
            ids,
            cfg.audit_task_eval,
        )
        block_cases.append((int(block_id), set(trace_summaries[-1]["flagged_block_ids"])))

    for component in cfg.components:
        ids = [slot.slot_id for slot in slots if slot.component == component]
        if not ids:
            continue
        add_case(
            f"component_erase_{component.replace('.', '_')}",
            "component",
            "component_erase",
            1.0,
            ids,
            ids,
            cfg.audit_task_eval,
        )
        component_cases.append((component, set(trace_summaries[-1]["flagged_components"])))

    first_block = min(block_ids) if block_ids else 0
    last_block = max(block_ids) if block_ids else 0
    two_block_ids = [slot.slot_id for slot in slots if slot.block_id in {first_block, last_block}]
    add_case("multi_block_erase_edges", "multi_slot", "block_erase", 1.0, two_block_ids, two_block_ids, cfg.audit_task_eval)
    first_component = cfg.components[0] if cfg.components else "attn.qkv"
    same_component_ids = [slot.slot_id for slot in slots if slot.component == first_component]
    add_case(
        "multi_component_erase_all_blocks",
        "multi_slot",
        "component_erase",
        1.0,
        same_component_ids,
        same_component_ids,
        cfg.audit_task_eval,
    )

    _write_csv(audit_dir / "extended_attack_summary.csv", global_summaries)
    _write_csv(audit_dir / "extended_attack_slot_metrics.csv", global_slot_rows)
    _write_csv(audit_dir / "traceability_summary.csv", trace_summaries)
    _write_csv(audit_dir / "traceability_slot_metrics.csv", trace_slot_rows)
    _write_csv(audit_dir / "threshold_sweep.csv", threshold_rows)
    _plot_threshold_sweep(audit_dir / "threshold_sensitivity.png", threshold_rows)

    slot_matrix = np.zeros((len(slots), len(slots)), dtype=float)
    for target_id, flagged_ids in single_slot_cases:
        for flagged_id in flagged_ids:
            if 0 <= target_id < len(slots) and 0 <= flagged_id < len(slots):
                slot_matrix[target_id, flagged_id] += 1.0
    if single_slot_cases:
        slot_matrix /= 2.0
    _matrix_csv(audit_dir / "slot_detection_matrix.csv", slot_matrix, "true_slot", all_slot_ids)
    _plot_heatmap(audit_dir / "slot_detection_heatmap.png", slot_matrix, all_slot_ids, "Single-slot tamper detection")

    block_labels = [int(block_id) for block_id in block_ids]
    block_matrix = np.zeros((len(block_labels), len(block_labels)), dtype=float)
    for target_block, flagged_blocks in block_cases:
        if target_block not in block_labels:
            continue
        row = block_labels.index(target_block)
        for flagged_block in flagged_blocks:
            if flagged_block in block_labels:
                block_matrix[row, block_labels.index(flagged_block)] = 1.0
    _matrix_csv(audit_dir / "block_detection_matrix.csv", block_matrix, "true_block", block_labels)
    if block_labels:
        _plot_heatmap(audit_dir / "block_detection_heatmap.png", block_matrix, block_labels, "Block-level tamper detection")

    component_labels = list(cfg.components)
    component_matrix = np.zeros((len(component_labels), len(component_labels)), dtype=float)
    for target_component, flagged_components in component_cases:
        if target_component not in component_labels:
            continue
        row = component_labels.index(target_component)
        for flagged_component in flagged_components:
            if flagged_component in component_labels:
                component_matrix[row, component_labels.index(flagged_component)] = 1.0
    _matrix_csv(audit_dir / "component_detection_matrix.csv", component_matrix, "true_component", component_labels)
    if component_labels:
        _plot_heatmap(
            audit_dir / "component_detection_heatmap.png",
            component_matrix,
            component_labels,
            "Component-level tamper detection",
        )

    _plot_audit_attacks(audit_dir / "extended_attack_robustness.png", global_summaries)
    _plot_traceability(audit_dir / "traceability_recall.png", trace_summaries)

    summary = {
        "dataset": cfg.dataset,
        "embed_mode": cfg.embed_mode,
        "num_slots": len(slots),
        "clean_task": clean_task,
        "clean_watermark": clean_watermark,
        "threshold_sweep": threshold_rows,
        "global_attack_count": len(global_summaries),
        "traceability_case_count": len(trace_summaries),
        "single_slot_case_count": len(single_slot_cases),
        "global_attacks": global_summaries,
        "traceability": trace_summaries,
    }
    save_json(audit_dir / "audit_summary.json", summary)
    return summary
