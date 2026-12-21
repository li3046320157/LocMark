#!/usr/bin/env python3
"""Stage 3 verifier V2: decoder-only contrastive rejection, old hosts unchanged."""
from __future__ import annotations
import argparse
import csv
import fcntl
import gc
import hashlib
import json
import os
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
import torch
import torch.nn.functional as F
from config import DATASET_PRESETS, ExperimentConfig
from models.codec_net import HolographicDecoder
from models.vit_host import UniversalViT
from utils.experiment import configure_runtime, load_checkpoint, save_checkpoint, seed_everything
from utils.metrics import evaluate_watermarks
from watermark.layout import build_layout, extract_patches
from watermark.payload import key_fingerprint, payloads_for_slots

FORMAL_ROOT = PROJECT_ROOT / "runs/paper_evidence/verifiers"
VALIDATION_ROOT = PROJECT_ROOT / "runs/paper_evidence/_validation"
VERSION = "stage3_posthoc_contrastive_rejection_verifier_v2"
FAMILY = "verifier_refinement"
HASH_CACHE = {}
NEGATIVE_CACHE = {}
CONTROL_SEEDS = [42, 123, 3407]


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def file_hash(path):
    path = Path(path)
    s = path.stat()
    signature = (str(path.resolve()), s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)
    if signature not in HASH_CACHE:
        h = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
                h.update(block)
        HASH_CACHE[signature] = h.hexdigest()
    return HASH_CACHE[signature]


def tensor_hash(value):
    array = value.detach().cpu().contiguous().numpy()
    h = hashlib.sha256()
    h.update(str((array.shape, str(array.dtype))).encode())
    h.update(array.tobytes())
    return h.hexdigest()


def read_json(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w") as handle:
        json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def within(path, root):
    try:
        Path(path).resolve().relative_to(Path(root).resolve())
        return True
    except ValueError:
        return False


def now():
    return datetime.now(timezone.utc).isoformat()


def resolve_output(args):
    root = Path(args.output_root or FORMAL_ROOT)
    root = (root if root.is_absolute() else PROJECT_ROOT / root).resolve()
    if args.smoke or args.pilot:
        if root == VALIDATION_ROOT.resolve() or not within(root, VALIDATION_ROOT):
            raise ValueError("Smoke/pilot must use --output-root runs/paper_evidence/_validation/<name>")
        scope = "validation"
    else:
        if root != FORMAL_ROOT.resolve() or args.steps != 2000 or args.batch_size != 64 or args.lr != 1e-4:
            raise ValueError("Formal V2 requires default root, steps=2000, batch64, lr1e-4")
        scope = "formal"
    return root, scope


def decoder_snapshot(decoder):
    return {name: value.detach().cpu().clone() for name, value in decoder.state_dict().items()}


def match_probability(bit_logits, payloads):
    probabilities = torch.sigmoid(bit_logits)
    return (probabilities * payloads + (1 - probabilities) * (1 - payloads)).mean(dim=1)


def augment(patches, std=0.0005, quantize_probability=0.05):
    result = patches + std * torch.randn_like(patches)
    if quantize_probability:
        low = result.amin(dim=(1, 2, 3), keepdim=True)
        span = (result.amax(dim=(1, 2, 3), keepdim=True) - low).clamp_min(1e-8)
        quantized = ((result - low) / span * 255).round() / 255 * span + low
        selected = torch.rand((len(result), 1, 1, 1), device=result.device) < quantize_probability
        result = torch.where(selected, quantized, result)
    return result


def contrastive_loss(bit_logits, slot_logits, payloads, slot_ids):
    count = len(payloads)
    positive, negative = bit_logits[:count], bit_logits[count:]
    positive_bce = F.binary_cross_entropy_with_logits(positive, payloads)
    slot_ce = F.cross_entropy(slot_logits[:count], slot_ids)
    # Explicit rejection encoding. A 0.5 target would not constrain bit signs,
    # and sign-based authentication could still accept all expected bits.
    negative_bce = F.binary_cross_entropy_with_logits(negative, 1 - payloads)
    pos_margin = F.relu(0.95 - match_probability(positive, payloads)).mean()
    neg_margin = F.relu(match_probability(negative, payloads) - 0.4).mean()
    total = positive_bce + slot_ce + negative_bce + 5.0 * (pos_margin + neg_margin)
    return total, {"positive_bce": float(positive_bce.detach()), "slot_ce": float(slot_ce.detach()),
                   "negative_complement_bce": float(negative_bce.detach()),
                   "positive_margin": float(pos_margin.detach()), "negative_margin": float(neg_margin.detach())}


def evaluate_row(decoder, patches, payloads, slots, cfg, name, role, extra=None):
    metrics, _ = evaluate_watermarks(decoder, patches, payloads, slots, cfg.bit_threshold, cfg.auth_threshold)
    return {"case": name, "role": role, "training_negative": role == "training_negative",
            "model_accept90": metrics["authenticated_slot_rate"] >= 0.9,
            "bit_threshold": cfg.bit_threshold, "auth_threshold": cfg.auth_threshold,
            "required_authenticated_slot_rate": 0.9, **metrics, **(extra or {})}


def source_path(dataset, spec, seed):
    path = PROJECT_ROOT / "runs" / dataset / "paper_matrix" / spec / ("seed" + str(seed))
    if not (path / "config.json").is_file() or not (path / "checkpoints/host_best.pt").is_file():
        raise FileNotFoundError("Source run missing: " + str(path))
    return path.resolve()


def negative_pretrained(cfg, key, slots, device, root):
    identity = {"dataset": cfg.dataset, "model_name": cfg.model_name, "components": list(cfg.components),
                "watermark_patch_size": cfg.watermark_patch_size, "key_fingerprint": key_fingerprint(key),
                "key_sha256": hashlib.sha256(key).hexdigest(), "layout_sha256": canonical_hash([s.to_dict() for s in slots]),
                "pretrained": True}
    cache_id = canonical_hash(identity)
    if cache_id not in NEGATIVE_CACHE:
        path = root / "_negative_cache" / (cache_id + ".pt")
        if path.is_file():
            record = load_checkpoint(path, torch.device("cpu"))
            if record.get("identity") != identity or tensor_hash(record["patches"]) != record.get("patch_sha256"):
                raise ValueError("Pretrained negative patch cache fingerprint mismatch")
        else:
            try:
                host = UniversalViT(cfg.dataset, cfg.model_name, pretrained=True, gradient_checkpointing=False)
            except (OSError, RuntimeError) as error:
                raise RuntimeError("Original pretrained weights unavailable in offline cache: " + str(error)) from error
            parameters = host.watermark_parameters(cfg.components)
            clean_slots = build_layout(parameters, key, cfg.model_name, cfg.watermark_patch_size)
            if [s.to_dict() for s in clean_slots] != [s.to_dict() for s in slots]:
                raise ValueError("Pretrained source layout mismatch")
            patches = extract_patches(parameters, clean_slots).detach().cpu().clone()
            record = {"identity": identity, "patches": patches, "patch_sha256": tensor_hash(patches)}
            save_checkpoint(path, record)
            del parameters, clean_slots, host
            gc.collect()
        NEGATIVE_CACHE[cache_id] = record
    record = NEGATIVE_CACHE[cache_id]
    return record["patches"].to(device), {"identity": identity, "negative_pretrain_fingerprint": record["patch_sha256"],
                                          "training_negative_scope": "cached_original_pretrained_keyed_patches_only"}


def load_holdout_patches(cfg, slots, device):
    """Called only after all training and all checkpoint selections are fixed."""
    host = UniversalViT(cfg.dataset, cfg.model_name, pretrained=False, gradient_checkpointing=False)
    result = []
    for seed in CONTROL_SEEDS:
        baseline = PROJECT_ROOT / "runs" / cfg.dataset / "baseline_vit" / ("seed" + str(seed))
        path = baseline / "checkpoints/baseline_best.pt"
        baseline_cfg = ExperimentConfig.load(baseline / "config.json")
        if baseline_cfg.dataset != cfg.dataset or baseline_cfg.model_name != cfg.model_name or baseline_cfg.seed != seed:
            raise ValueError("Holdout baseline config mismatch")
        checkpoint = load_checkpoint(path, torch.device("cpu"))
        if checkpoint.get("dataset") != cfg.dataset or checkpoint.get("seed") != seed or checkpoint.get("method") != "unwatermarked_baseline":
            raise ValueError("Holdout baseline checkpoint metadata mismatch")
        host.load_state_dict(checkpoint["model"])
        parameters = host.watermark_parameters(cfg.components)
        patches = extract_patches(parameters, slots).detach().clone().to(device)
        result.append((seed, patches, {"baseline_seed": seed, "baseline_run": str(baseline),
                                      "baseline_checkpoint_sha256": file_hash(path),
                                      "same_seed": seed == cfg.seed, "used_for_training_or_selection": False}))
        del checkpoint, parameters
    del host
    gc.collect()
    return result


def selected_payload(decoder, evidence, step, metrics):
    return {"decoder": decoder_snapshot(decoder), "protocol_hash": evidence["protocol_hash"],
            "protocol": VERSION, "key_fingerprint": evidence["key_fingerprint"],
            "source_checkpoint_sha256": evidence["source_checkpoint_sha256"],
            "dataset": evidence["dataset"], "source_spec": evidence["source_spec"], "seed": evidence["seed"],
            "selected_step": step, "selection_metrics": metrics}


def run_case(dataset, spec, seed, args, root, scope, source_override=None, case_dir_override=None):
    source = Path(source_override).resolve() if source_override is not None else source_path(dataset, spec, seed)
    cfg = ExperimentConfig.load(source / "config.json")
    if cfg.dataset != dataset or cfg.seed != seed or cfg.bit_threshold != 0.5 or cfg.auth_threshold != 0.75:
        raise ValueError("Source identity or fixed authentication thresholds mismatch")
    key = cfg.resolved_key_file.read_bytes()
    if len(key) < 16:
        raise ValueError("Source key is invalid")
    seed_everything(seed, cfg.deterministic)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is required; no CPU fallback")
    configure_runtime(cfg, device)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    checkpoint_path = source / "checkpoints/host_best.pt"
    source_sha = file_hash(checkpoint_path)
    checkpoint = load_checkpoint(checkpoint_path, torch.device("cpu"))
    if checkpoint.get("key_fingerprint") != key_fingerprint(key):
        raise ValueError("Source key/checkpoint fingerprint mismatch")
    host = UniversalViT(cfg.dataset, cfg.model_name, pretrained=False, gradient_checkpointing=False)
    host.load_state_dict(checkpoint["model"])
    parameters = host.watermark_parameters(cfg.components)
    slots = build_layout(parameters, key, cfg.model_name, cfg.watermark_patch_size)
    if checkpoint.get("layout") != [s.to_dict() for s in slots]:
        raise ValueError("Source actual layout mismatch")
    positives = extract_patches(parameters, slots).detach().clone().to(device)
    initial_decoder = checkpoint["decoder"]
    del checkpoint, parameters, host
    gc.collect()
    negatives, negative_identity = negative_pretrained(cfg, key, slots, device, root)
    payloads = payloads_for_slots(key, slots, cfg.watermark_length, device)
    steps = 4 if args.smoke else args.steps
    check_every = 2 if args.smoke else 50
    milestones = [steps] if not args.pilot else [x for x in (500, 1000, 2000) if x <= steps]
    if steps not in milestones:
        milestones.append(steps)
    protocol = {
        "version": VERSION, "host_updated": False, "key_updated": False,
        "decoder_initialization": "original_source_decoder", "positive_scope": "fixed_source_host_actual_keyed_patches",
        **negative_identity, "negative_target": "1-minus-payload explicit rejection encoding",
        "positive_match_probability_margin": 0.95, "negative_match_probability_margin": 0.4,
        "margin_weight": 5.0, "positive_bce_weight": 1.0, "positive_slot_ce_weight": 1.0,
        "negative_bce_weight": 1.0, "gaussian_std_both": 0.0005, "quantize_8bit_probability_both": 0.05,
        "steps": steps, "batch_size_each_class": args.batch_size, "learning_rate": args.lr,
        "optimizer": "AdamW", "weight_decay": 1e-5, "grad_clip": 1.0,
        "checkpoint_selection": "training positive bit accuracy plus training pretrained negative rejected slot rate; latest ties",
        "check_every_steps": check_every, "bit_threshold": 0.5, "auth_threshold": 0.75,
        "model_accept_slot_rate": 0.9, "baseline_holdout_seeds": CONTROL_SEEDS,
        "baseline_used_for_training_or_selection": False, "pilot_exploratory": args.pilot,
    }
    evidence = {"family": FAMILY, "scope": scope, "protocol": protocol, "dataset": dataset, "seed": seed,
                "source_spec": spec, "spec": spec, "source_run": str(source), "case": "verifier_refinement",
                "key_fingerprint": key_fingerprint(key), "source_checkpoint_sha256": source_sha,
                "source_config_sha256": file_hash(source / "config.json"),
                "negative_pretrain_fingerprint": negative_identity["negative_pretrain_fingerprint"],
                "code_sha256": {name: file_hash(PROJECT_ROOT / name) for name in
                                ("scripts/refine_authentication_verifier.py", "models/codec_net.py",
                                 "models/vit_host.py", "utils/metrics.py", "watermark/layout.py", "watermark/payload.py")}}
    evidence["protocol_hash"] = canonical_hash(evidence)
    case_dir = Path(case_dir_override).resolve() if case_dir_override is not None else root / dataset / spec / ("seed" + str(seed))
    if case_dir_override is None and not within(case_dir, root):
        raise ValueError("Verifier case output escapes output root")
    case_dir.mkdir(parents=True, exist_ok=True)
    previous = read_json(case_dir / "provenance.json")
    if previous is not None and previous != evidence:
        raise ValueError("Verifier provenance changed; use a fresh validation root")
    atomic_json(case_dir / "provenance.json", evidence)
    previous_summary = read_json(case_dir / "summary.json")
    if previous_summary and previous_summary.get("protocol_hash") == evidence["protocol_hash"]:
        path = case_dir / "decoder.pt"
        if path.is_file() and file_hash(path) == previous_summary.get("decoder_sha256"):
            if previous_summary.get("status") == "completed":
                print("[reused verifier]", dataset, spec, seed, flush=True)
                return previous_summary
            raise RuntimeError("Preserved previous failed verifier; review failure before using a fresh validation root")
    if (case_dir / "decoder.pt").exists():
        target = case_dir / "incomplete_attempts" / str(time.time_ns())
        target.mkdir(parents=True, exist_ok=True)
        for p in case_dir.glob("decoder*.pt"):
            shutil.move(str(p), str(target / p.name))
        if (case_dir / "training_metrics.jsonl").exists():
            shutil.move(str(case_dir / "training_metrics.jsonl"), str(target / "training_metrics.jsonl"))
    decoder = HolographicDecoder(cfg.watermark_length, len(slots), cfg.watermark_patch_size).to(device)
    decoder.load_state_dict(initial_decoder)
    optimizer = torch.optim.AdamW(decoder.parameters(), lr=args.lr, weight_decay=1e-5)
    best_score, best = float("-inf"), None
    history = []
    started = time.perf_counter()
    atomic_json(case_dir / "state.json", {"status": "training", "protocol_hash": evidence["protocol_hash"], "updated_at": now()})
    for step in range(1, steps + 1):
        decoder.train()
        ids = torch.randint(0, len(slots), (args.batch_size,), device=device)
        batch = torch.cat([augment(positives[ids]), augment(negatives[ids])])
        bit_logits, slot_logits = decoder(batch)
        loss, parts = contrastive_loss(bit_logits, slot_logits, payloads[ids], ids)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(decoder.parameters(), 1.0)
        optimizer.step()
        if step % check_every == 0 or step == steps or step in milestones:
            decoder.eval()
            positive_row = evaluate_row(decoder, positives, payloads, slots, cfg, "source_watermarked_host", "training_positive")
            negative_row = evaluate_row(decoder, negatives, payloads, slots, cfg, "original_pretrained", "training_negative")
            score = positive_row["bit_accuracy"] + 1 - negative_row["authenticated_slot_rate"]
            metrics = {"step": step, "loss": float(loss.detach()), "selection_score": score,
                       "positive_bit_accuracy": positive_row["bit_accuracy"],
                       "positive_authenticated_slot_rate": positive_row["authenticated_slot_rate"],
                       "negative_pretrained_bit_accuracy": negative_row["bit_accuracy"],
                       "negative_pretrained_authenticated_slot_rate": negative_row["authenticated_slot_rate"],
                       "elapsed_seconds": time.perf_counter() - started, **parts}
            history.append(metrics)
            with (case_dir / "training_metrics.jsonl").open("a") as handle:
                handle.write(json.dumps(metrics, sort_keys=True) + "\n")
            if score >= best_score:
                best_score = score
                best = selected_payload(decoder, evidence, step, metrics)
                save_checkpoint(case_dir / "decoder.pt", best)
            if step in milestones:
                save_checkpoint(case_dir / ("decoder_upto" + str(step) + ".pt"), best)
            if step % 100 == 0 or step == steps:
                print("[refine]", dataset, spec, seed, step, "pos_auth", round(positive_row["authenticated_slot_rate"], 4),
                      "pretrain_auth", round(negative_row["authenticated_slot_rate"], 4),
                      "pos_ba", round(positive_row["bit_accuracy"], 4), "neg_ba", round(negative_row["bit_accuracy"], 4), flush=True)
    training_seconds = time.perf_counter() - started
    # Only now read fully held-out trained baselines. Never choose/tune a
    # checkpoint or extend training based on these controls.
    holdouts = load_holdout_patches(cfg, slots, device)
    milestone_rows = []
    for milestone in milestones:
        selected = load_checkpoint(case_dir / ("decoder_upto" + str(milestone) + ".pt"), torch.device("cpu"))
        decoder.load_state_dict(selected["decoder"])
        rows = [evaluate_row(decoder, positives, payloads, slots, cfg, "source_watermarked_host", "training_positive"),
                evaluate_row(decoder, negatives, payloads, slots, cfg, "original_pretrained", "training_negative")]
        for donor_seed, patches, metadata in holdouts:
            rows.append(evaluate_row(decoder, patches, payloads, slots, cfg,
                                     "trained_baseline_seed" + str(donor_seed), "heldout_trained_baseline", metadata))
        passed = rows[0]["model_accept90"] and not rows[1]["model_accept90"] and not any(row["model_accept90"] for row in rows[2:])
        milestone_rows.append({"budget_steps": milestone, "selected_step": selected["selected_step"],
                               "checkpoint_selected_using": "training_metrics_only", "controls": rows, "gate_passed": passed})
        atomic_json(case_dir / ("pilot_" + str(milestone) + ".json"), milestone_rows[-1])
        print("[pilot gate]", dataset, spec, seed, "budget", milestone, "pass", passed,
              [(row["case"], round(row["bit_accuracy"], 4), round(row["authenticated_slot_rate"], 4)) for row in rows], flush=True)
    final = load_checkpoint(case_dir / "decoder.pt", torch.device("cpu"))
    decoder.load_state_dict(initial_decoder)
    legacy = [evaluate_row(decoder, positives, payloads, slots, cfg, "source_watermarked_host", "legacy_positive"),
              evaluate_row(decoder, negatives, payloads, slots, cfg, "original_pretrained", "legacy_pretrained_negative")]
    for donor_seed, patches, metadata in holdouts:
        legacy.append(evaluate_row(decoder, patches, payloads, slots, cfg, "trained_baseline_seed" + str(donor_seed), "legacy_holdout", metadata))
    passed = milestone_rows[-1]["gate_passed"]
    summary = {**evidence, "status": "completed" if passed else "failed",
               "failure_reason": None if passed else "positive rejected or training negative/heldout baseline falsely accepted",
               "decoder_sha256": file_hash(case_dir / "decoder.pt"),
               "decoder_path": str(case_dir / "decoder.pt"), "selected_step": final["selected_step"],
               "training_seconds": training_seconds, "steps_completed": steps, "selection_metrics": final["selection_metrics"],
               "holdout_controls": milestone_rows[-1]["controls"], "pilot_milestones": milestone_rows,
               "legacy_controls": legacy, "completed_at": now(),
               "source_host_unchanged": file_hash(checkpoint_path) == source_sha,
               "limitations": "Posthoc V2 decoder; fixed source positives and original-pretrained negatives are training data. Trained-baseline controls are not used for training or checkpoint selection. Pilot controls are exploratory."}
    if not summary["source_host_unchanged"]:
        summary["status"] = "failed"
        summary["failure_reason"] = "Source host checkpoint changed"
    atomic_json(case_dir / "summary.json", summary)
    atomic_json(case_dir / "state.json", {"status": summary["status"], "protocol_hash": evidence["protocol_hash"],
                                         "updated_at": now(), "failure_reason": summary["failure_reason"]})
    del decoder, initial_decoder, positives, negatives, payloads, holdouts, final, best
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return summary



def refine_one(source_run, output_dir, steps=2000, batch_size=64, lr=1e-4,
               device="cuda", scope="formal"):
    """Refine one completed host, including an independently keyed host.

    ``source_run`` supplies only the frozen host checkpoint/config/key; no
    source host or decoder is updated. ``output_dir`` is the complete case
    directory (for example .../verifier_stage3/), and the case is still
    subject to the same baseline holdout gate as the CLI.
    """
    source = Path(source_run).resolve()
    cfg = ExperimentConfig.load(source / "config.json")
    spec = source.parent.name
    args = argparse.Namespace(device=device, steps=steps, batch_size=batch_size,
                              lr=lr, smoke=(scope != "formal"), pilot=False,
                              output_root=None)
    output = Path(output_dir).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    root = output.parent
    return run_case(cfg.dataset, spec, cfg.seed, args, root, scope,
                    source_override=source, case_dir_override=output)

def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--datasets", nargs="+", choices=list(DATASET_PRESETS), default=list(DATASET_PRESETS))
    p.add_argument("--seeds", nargs="+", type=int, default=CONTROL_SEEDS)
    p.add_argument("--specs", nargs="+", default=["main_swem"])
    p.add_argument("--all-specs", action="store_true")
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--device", default="cuda")
    p.add_argument("--output-root")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--pilot", action="store_true", help="Exploratory 500/1000/2000 trajectory; validation output only")
    args = p.parse_args()
    if args.steps < 1 or args.batch_size < 1 or args.lr <= 0:
        p.error("Training budget must be positive")
    return args


def main():
    args = parse_args()
    root, scope = resolve_output(args)
    root.mkdir(parents=True, exist_ok=True)
    records = []
    with (root / ".runner.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            for dataset in args.datasets:
                matrix = PROJECT_ROOT / "runs" / dataset / "paper_matrix"
                specs = sorted(path.name for path in matrix.iterdir() if path.is_dir() and any((path / ("seed" + str(seed)) / "config.json").is_file() for seed in args.seeds)) if args.all_specs else args.specs
                for spec in specs:
                    for seed in args.seeds:
                        record = run_case(dataset, spec, seed, args, root, scope)
                        records.append(record)
                        atomic_json(root / "summary.json", {"family": FAMILY, "scope": scope,
                                    "status": "completed" if all(r["status"] == "completed" for r in records) else "failed",
                                    "case_count": len(records), "records": records, "updated_at": now()})
                        if record["status"] != "completed":
                            print("[verifier gate FAILED: stopping]", dataset, spec, seed, flush=True)
                            return 2
        except BaseException as error:
            atomic_json(root / "last_failure.json", {"status": "failed", "updated_at": now(),
                                                   "exception": type(error).__name__, "message": str(error)})
            raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
