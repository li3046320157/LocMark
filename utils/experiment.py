from __future__ import annotations

import json
import logging
import os
import random
import shutil
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from config import ExperimentConfig


_INTEROP_CONFIGURED = False


def available_cpu_count() -> int:
    """Respect affinity and container CPU quota, not the host's core count."""
    count = os.cpu_count() or 1
    if hasattr(os, "sched_getaffinity"):
        count = min(count, len(os.sched_getaffinity(0)))
    for quota_path, period_path in (
        (Path("/sys/fs/cgroup/cpu.max"), None),
        (Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us"),
         Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us")),
    ):
        try:
            values = quota_path.read_text().split()
            quota = int(values[0])
            period = int(values[1]) if period_path is None else int(period_path.read_text())
            if quota > 0 and period > 0:
                count = min(count, max(1, quota // period))
                break
        except (OSError, ValueError, IndexError):
            continue
    return max(1, count)


def seed_everything(seed: int, deterministic: bool = True) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:
        torch.backends.cudnn.benchmark = True


def configure_runtime(cfg: ExperimentConfig, device: torch.device) -> None:
    """Configure host CPU threads and GPU math for the selected execution mode."""
    global _INTEROP_CONFIGURED
    cpu_count = available_cpu_count()
    effective_workers = min(max(0, cfg.num_workers), max(0, cpu_count - 2))
    main_threads = max(1, min(4, cpu_count - effective_workers))
    if torch.get_num_threads() != main_threads:
        torch.set_num_threads(main_threads)
    # Some PyTorch builds abort natively on a second inter-op setter call.
    if not _INTEROP_CONFIGURED:
        _INTEROP_CONFIGURED = True
        if torch.get_num_interop_threads() != 1:
            try:
                torch.set_num_interop_threads(1)
            except RuntimeError:
                logging.warning("Inter-op pool was initialized before runtime configuration")

    if device.type == "cuda":
        use_fast_math = not cfg.deterministic
        torch.backends.cuda.matmul.allow_tf32 = use_fast_math
        torch.backends.cudnn.allow_tf32 = use_fast_math
        logging.info(
            "CUDA runtime: AMP=%s TF32=%s cuDNN benchmark=%s",
            cfg.amp,
            use_fast_math,
            torch.backends.cudnn.benchmark,
        )
    logging.info(
        "CPU runtime: %d cores, main PyTorch threads=%d, DataLoader workers=%d, prefetch=%d",
        cpu_count,
        torch.get_num_threads(),
        effective_workers,
        cfg.prefetch_factor,
    )


def create_run_dir(cfg: ExperimentConfig) -> Path:
    if cfg.run_dir:
        run_dir = Path(cfg.run_dir).expanduser().resolve()
        if cfg.overwrite_run:
            if cfg.stage == "evaluate":
                raise ValueError("--overwrite-run cannot be used with --stage evaluate")
            if run_dir.exists():
                if run_dir == Path(cfg.project_root).resolve() or run_dir == Path("/"):
                    raise ValueError(f"Refusing to delete unsafe run directory: {run_dir}")
                logging.warning("Clearing existing run directory: %s", run_dir)
                shutil.rmtree(run_dir)
        if cfg.stage == "evaluate" and not run_dir.exists():
            raise FileNotFoundError(f"Run directory does not exist: {run_dir}")
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_dir = cfg.runs_dir / cfg.dataset / cfg.embed_mode / f"{timestamp}_seed{cfg.seed}"
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    (run_dir / "results").mkdir(parents=True, exist_ok=True)
    cfg.run_dir = str(run_dir)
    return run_dir


def configure_logging(run_dir: Path) -> None:
    handlers = [logging.StreamHandler(), logging.FileHandler(run_dir / "experiment.log", encoding="utf-8")]
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=handlers,
        force=True,
    )


def append_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True) + "\n")


def save_json(path: Path, data: dict | list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")


def save_checkpoint(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    try:
        torch.save(payload, temporary)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def load_checkpoint(path: Path, device: torch.device) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    return torch.load(path, map_location=device)
