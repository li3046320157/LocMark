from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Optional, Tuple


DATASET_PRESETS = {
    "mnist": {"num_classes": 10, "in_channels": 1, "stage2_epochs": 20, "strength": 0.05},
    "cifar10": {"num_classes": 10, "in_channels": 3, "stage2_epochs": 40, "strength": 0.03},
    "cifar100": {"num_classes": 100, "in_channels": 3, "stage2_epochs": 50, "strength": 0.02},
    "cub200": {"num_classes": 200, "in_channels": 3, "stage2_epochs": 50, "strength": 0.01},
}

SUPPORTED_COMPONENTS = (
    "attn.qkv",
    "attn.proj",
    "mlp.fc1",
    "mlp.fc2",
)


@dataclass
class ExperimentConfig:
    dataset: str = "cifar10"
    stage: str = "all"
    embed_mode: str = "swem"
    model_name: str = "vit_base_patch16_224"
    pretrained: bool = True
    seed: int = 42
    device: str = "cuda"

    image_size: int = 224
    batch_size: int = 4
    eval_batch_size: int = 64
    num_workers: int = 6
    eval_num_workers: int = 0
    prefetch_factor: int = 2
    val_fraction: float = 0.1

    watermark_length: int = 64
    watermark_patch_size: int = 64
    components: Tuple[str, ...] = SUPPORTED_COMPONENTS
    watermark_strength: float = 0.03

    codec_hidden_dim: int = 256
    codec_batch_size: int = 128
    stage1_epochs: int = 30
    stage1_steps_per_epoch: int = 100
    stage1_lr: float = 1e-3

    stage2_epochs: int = 40
    stage2_lr: float = 1e-4
    stage2_min_lr: float = 1e-6
    warmup_epochs: int = 5
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    patch_reg_weight: float = 1.0
    watermark_loss_weight: float = 0.1
    localization_loss_weight: float = 1.0
    codec_augmentation: bool = True
    fisher_batches: int = 20
    grad_accum_steps: int = 4
    trainable_target_only: bool = True
    gradient_checkpointing: bool = True

    bit_threshold: float = 0.5
    auth_threshold: float = 0.75
    amp: bool = True
    deterministic: bool = True
    fused_optimizer: bool = True
    smoke: bool = False
    max_train_batches: Optional[int] = None
    max_eval_batches: Optional[int] = None

    project_root: str = str(Path(__file__).resolve().parent)
    run_dir: Optional[str] = None
    key_file: Optional[str] = None
    overwrite_run: bool = False
    audit_max_targets: Optional[int] = None
    audit_task_eval: bool = False
    audit_neighbor_offset: int = 1

    @property
    def data_dir(self) -> Path:
        return Path(self.project_root) / "data"

    @property
    def runs_dir(self) -> Path:
        return Path(self.project_root) / "runs"

    @property
    def resolved_key_file(self) -> Path:
        if self.key_file:
            return Path(self.key_file).expanduser().resolve()
        return Path(self.project_root) / "secrets" / "locmark.key"

    @property
    def preset(self) -> dict:
        return DATASET_PRESETS[self.dataset]

    @property
    def attack_suite(self) -> list[dict]:
        if self.smoke:
            return [
                {"name": "magnitude_pruning", "value": 0.9},
                {"name": "targeted_erase", "value": 1.0},
            ]
        return [
            {"name": "random_pruning", "value": 0.9},
            {"name": "random_pruning", "value": 0.7},
            {"name": "magnitude_pruning", "value": 0.9},
            {"name": "magnitude_pruning", "value": 0.7},
            {"name": "quantization", "value": 8},
            {"name": "quantization", "value": 4},
            {"name": "gaussian_noise", "value": 0.001},
            {"name": "gaussian_noise", "value": 0.005},
            {"name": "targeted_erase", "value": 1.0},
        ]

    @property
    def audit_attack_suite(self) -> list[dict]:
        """Extended attacks used by the checkpoint-only audit stage."""
        suite = list(self.attack_suite)
        if self.smoke:
            return suite + [
                {"name": "structured_row_pruning", "value": 0.5},
                {"name": "svd_compression", "value": 0.5},
            ]
        return suite + [
            {"name": "structured_row_pruning", "value": 0.7},
            {"name": "structured_row_pruning", "value": 0.5},
            {"name": "structured_col_pruning", "value": 0.7},
            {"name": "structured_col_pruning", "value": 0.5},
            {"name": "svd_compression", "value": 0.5},
            {"name": "svd_compression", "value": 0.25},
            {"name": "uniform_noise", "value": 0.005},
            {"name": "uniform_noise", "value": 0.01},
        ]

    def to_dict(self) -> dict:
        result = asdict(self)
        result["components"] = list(self.components)
        return result

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "ExperimentConfig":
        raw = json.loads(path.read_text(encoding="utf-8"))
        valid = {item.name for item in fields(cls)}
        raw = {key: value for key, value in raw.items() if key in valid}
        if "components" in raw:
            raw["components"] = tuple(raw["components"])
        return cls(**raw)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="LocMark hierarchical Transformer watermark experiments")
    parser.add_argument("--dataset", choices=DATASET_PRESETS, default="cifar10")
    parser.add_argument(
        "--stage",
        choices=("all", "codec", "train", "evaluate", "audit"),
        default="all",
    )
    parser.add_argument("--mode", choices=("swem", "uniform", "threshold", "fisher"), default="swem")
    parser.add_argument("--run-dir", type=str, default=None)
    parser.add_argument(
        "--overwrite-run",
        action="store_true",
        help="Clear an existing training run directory before starting",
    )
    parser.add_argument("--key-file", type=str, default=None)
    parser.add_argument("--components", nargs="+", choices=SUPPORTED_COMPONENTS, default=list(SUPPORTED_COMPONENTS))
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--grad-accum-steps", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=6)
    parser.add_argument(
        "--eval-num-workers",
        type=int,
        default=0,
        help="Validation/test workers; defaults to 0 for small-container /dev/shm safety",
    )
    parser.add_argument("--prefetch-factor", type=int, default=2)
    parser.add_argument("--stage1-epochs", type=int, default=30)
    parser.add_argument("--stage1-steps", type=int, default=100)
    parser.add_argument("--stage1-lr", type=float, default=None)
    parser.add_argument("--stage2-epochs", type=int, default=None)
    parser.add_argument("--stage2-lr", type=float, default=None)
    parser.add_argument("--patch-reg-weight", type=float, default=None)
    parser.add_argument("--watermark-loss-weight", type=float, default=None)
    parser.add_argument("--localization-loss-weight", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--warmup-epochs", type=int, default=None)
    parser.add_argument("--max-train-batches", type=int, default=None)
    parser.add_argument("--max-eval-batches", type=int, default=None)
    parser.add_argument("--strength", type=float, default=None)
    parser.add_argument("--patch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument(
        "--no-codec-augmentation",
        action="store_true",
        help="Disable codec distortion augmentation during Stage 1",
    )
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--train-all", action="store_true")
    parser.add_argument("--no-gradient-checkpointing", action="store_true")
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Enable throughput-oriented CUDA settings; disables strict determinism",
    )
    parser.add_argument(
        "--no-fused-optimizer",
        action="store_true",
        help="Disable CUDA fused AdamW when the installed PyTorch supports it",
    )
    parser.add_argument(
        "--audit-max-targets",
        type=int,
        default=None,
        help="Limit single-slot traceability cases; omit for all watermark slots",
    )
    parser.add_argument(
        "--audit-task-eval",
        action="store_true",
        help="Also evaluate classification for grouped audit attacks",
    )
    parser.add_argument(
        "--audit-neighbor-offset",
        type=int,
        default=1,
        help="Patch-size multiples used by non-watermark neighbor controls",
    )
    return parser


def config_from_args(args: argparse.Namespace) -> ExperimentConfig:
    preset = DATASET_PRESETS[args.dataset]
    cfg = ExperimentConfig(
        dataset=args.dataset,
        stage=args.stage,
        embed_mode=args.mode,
        pretrained=not args.no_pretrained,
        seed=args.seed,
        device=args.device,
        batch_size=args.batch_size,
        eval_batch_size=args.eval_batch_size,
        num_workers=max(0, args.num_workers),
        eval_num_workers=max(0, args.eval_num_workers),
        prefetch_factor=max(1, args.prefetch_factor),
        watermark_patch_size=args.patch_size,
        components=tuple(args.components),
        watermark_strength=args.strength if args.strength is not None else preset["strength"],
        stage1_epochs=args.stage1_epochs,
        stage1_steps_per_epoch=args.stage1_steps,
        stage1_lr=args.stage1_lr if args.stage1_lr is not None else 1e-3,
        stage2_epochs=args.stage2_epochs if args.stage2_epochs is not None else preset["stage2_epochs"],
        stage2_lr=args.stage2_lr if args.stage2_lr is not None else 1e-4,
        patch_reg_weight=args.patch_reg_weight if args.patch_reg_weight is not None else 1.0,
        watermark_loss_weight=args.watermark_loss_weight if args.watermark_loss_weight is not None else 0.1,
        localization_loss_weight=(
            args.localization_loss_weight
            if args.localization_loss_weight is not None
            else 1.0
        ),
        weight_decay=args.weight_decay if args.weight_decay is not None else 1e-4,
        warmup_epochs=args.warmup_epochs if args.warmup_epochs is not None else 5,
        max_train_batches=args.max_train_batches,
        max_eval_batches=args.max_eval_batches,
        grad_accum_steps=max(1, args.grad_accum_steps),
        trainable_target_only=not args.train_all,
        gradient_checkpointing=not args.no_gradient_checkpointing,
        run_dir=args.run_dir,
        key_file=args.key_file,
        overwrite_run=args.overwrite_run,
        amp=not args.no_amp,
        deterministic=not args.fast,
        fused_optimizer=not args.no_fused_optimizer,
        smoke=args.smoke,
        codec_augmentation=not args.no_codec_augmentation,
        audit_max_targets=None if args.audit_max_targets is None else max(1, args.audit_max_targets),
        audit_task_eval=args.audit_task_eval,
        audit_neighbor_offset=max(1, args.audit_neighbor_offset),
    )
    if cfg.smoke:
        cfg.stage1_epochs = 1
        cfg.stage1_steps_per_epoch = 2
        cfg.stage2_epochs = 1
        cfg.warmup_epochs = 0
        cfg.num_workers = 0
        cfg.batch_size = min(cfg.batch_size, 2)
        cfg.eval_batch_size = min(cfg.eval_batch_size, 2)
        cfg.codec_batch_size = 16
        cfg.fisher_batches = 1
        cfg.audit_max_targets = cfg.audit_max_targets or 2
        cfg.max_train_batches = cfg.max_train_batches or 2
        cfg.max_eval_batches = cfg.max_eval_batches or 2
    return cfg
