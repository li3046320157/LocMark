from __future__ import annotations

import logging
import os
from pathlib import Path

# timm resolves Hugging Face weights during module import. Set the endpoint
# before importing timm-dependent model modules.
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import torch

from config import ExperimentConfig, build_arg_parser, config_from_args
from evaluators.audit import evaluate_audit_experiment
from evaluators.pipeline import evaluate_experiment
from models.codec_net import HolographicDecoder, HolographicEncoder
from models.vit_host import UniversalViT
from trainers.stage1_pretrain import load_codec, train_codec
from trainers.stage2_embed import train_host_model
from utils.data_factory import get_data_loaders
from utils.experiment import (
    configure_logging,
    configure_runtime,
    create_run_dir,
    load_checkpoint,
    save_json,
    seed_everything,
)
from watermark.layout import build_layout, extract_patches
from watermark.payload import key_fingerprint, load_or_create_key, payloads_for_slots
from watermark.saliency import compute_saliency_masks


def _resolve_config() -> ExperimentConfig:
    args = build_arg_parser().parse_args()
    requested = config_from_args(args)
    if args.run_dir and args.stage in {"train", "evaluate", "audit"}:
        stored_path = Path(args.run_dir).expanduser().resolve() / "config.json"
        if stored_path.exists():
            stored = ExperimentConfig.load(stored_path)
            stored.stage = args.stage
            stored.run_dir = str(Path(args.run_dir).expanduser().resolve())
            stored.device = requested.device
            stored.num_workers = requested.num_workers
            stored.eval_num_workers = requested.eval_num_workers
            stored.eval_batch_size = requested.eval_batch_size
            stored.prefetch_factor = requested.prefetch_factor
            if args.fast:
                stored.deterministic = False
            if args.no_amp:
                stored.amp = False
            stored.smoke = requested.smoke
            stored.overwrite_run = requested.overwrite_run
            stored.audit_max_targets = requested.audit_max_targets
            stored.audit_task_eval = requested.audit_task_eval
            stored.audit_neighbor_offset = requested.audit_neighbor_offset
            if requested.smoke:
                stored.max_train_batches = requested.max_train_batches
                stored.max_eval_batches = requested.max_eval_batches
            return stored
    return requested


def _load_host_checkpoint(
    model: UniversalViT,
    encoder: HolographicEncoder,
    decoder: HolographicDecoder,
    checkpoint_path: Path,
    device: torch.device,
    expected_fingerprint: str,
) -> dict:
    checkpoint = load_checkpoint(checkpoint_path, device)
    if checkpoint.get("key_fingerprint") != expected_fingerprint:
        raise ValueError("The verification key does not match this experiment checkpoint")
    model.load_state_dict(checkpoint["model"])
    encoder.load_state_dict(checkpoint["encoder"])
    decoder.load_state_dict(checkpoint["decoder"])
    return checkpoint


def main() -> None:
    cfg = _resolve_config()
    run_dir = create_run_dir(cfg)
    configure_logging(run_dir)
    seed_everything(cfg.seed, cfg.deterministic)
    if cfg.stage == "audit":
        cfg.save(run_dir / "results" / "audit" / "audit_config.json")
    else:
        cfg.save(run_dir / "config.json")

    if cfg.device.startswith("cuda") and not torch.cuda.is_available():
        logging.warning("CUDA was requested but is unavailable; using CPU")
        device = torch.device("cpu")
    else:
        device = torch.device(cfg.device)
    configure_runtime(cfg, device)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    logging.info("Run directory: %s", run_dir)
    logging.info("Dataset=%s mode=%s stage=%s device=%s", cfg.dataset, cfg.embed_mode, cfg.stage, device)

    data = get_data_loaders(cfg)
    use_pretrained = cfg.pretrained and cfg.stage not in {"evaluate", "audit"}
    model = UniversalViT(
        cfg.dataset,
        cfg.model_name,
        pretrained=use_pretrained,
        gradient_checkpointing=cfg.gradient_checkpointing,
    ).to(device)
    parameters = model.watermark_parameters(cfg.components)

    key = load_or_create_key(cfg.resolved_key_file)
    fingerprint = key_fingerprint(key)
    slots = build_layout(parameters, key, cfg.model_name, cfg.watermark_patch_size)
    payloads = payloads_for_slots(key, slots, cfg.watermark_length, device)
    save_json(
        run_dir / "layout.json",
        {
            "key_fingerprint": fingerprint,
            "num_slots": len(slots),
            "slots": [slot.to_dict() for slot in slots],
        },
    )

    encoder = HolographicEncoder(
        cfg.watermark_length,
        len(slots),
        cfg.watermark_patch_size,
        cfg.codec_hidden_dim,
    ).to(device)
    decoder = HolographicDecoder(cfg.watermark_length, len(slots), cfg.watermark_patch_size).to(device)
    codec_path = run_dir / "checkpoints" / "codec_best.pt"
    host_path = run_dir / "checkpoints" / "host_best.pt"

    if cfg.stage in {"evaluate", "audit"}:
        _load_host_checkpoint(model, encoder, decoder, host_path, device, fingerprint)
        if cfg.stage == "audit":
            summary = evaluate_audit_experiment(
                model,
                decoder,
                parameters,
                slots,
                payloads,
                key,
                data.test,
                cfg,
                run_dir,
            )
            logging.info("Audit complete: %s", run_dir / "results" / "audit" / "audit_summary.json")
            print(summary)
            return
        summary = evaluate_experiment(
            model, decoder, parameters, slots, payloads, key, data.test, cfg, run_dir
        )
        logging.info("Evaluation complete: %s", run_dir / "results" / "summary.json")
        print(summary)
        return

    saliency_masks = compute_saliency_masks(
        model,
        parameters,
        slots,
        cfg.embed_mode,
        data.train,
        device,
        cfg.fisher_batches,
    )
    base_patches = extract_patches(parameters, slots).detach()

    if cfg.stage in {"all", "codec"}:
        train_codec(encoder, decoder, base_patches, saliency_masks, payloads, cfg, run_dir)
    else:
        load_codec(encoder, decoder, codec_path, device)

    if cfg.stage == "codec":
        logging.info("Codec stage complete: %s", codec_path)
        return

    train_host_model(
        model,
        encoder,
        decoder,
        parameters,
        slots,
        payloads,
        saliency_masks,
        data.train,
        data.val,
        cfg,
        run_dir,
        fingerprint,
    )
    _load_host_checkpoint(model, encoder, decoder, host_path, device, fingerprint)
    summary = evaluate_experiment(model, decoder, parameters, slots, payloads, key, data.test, cfg, run_dir)
    logging.info("Experiment complete: %s", run_dir / "results" / "summary.json")
    print(summary)


if __name__ == "__main__":
    main()
