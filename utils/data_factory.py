from __future__ import annotations

import logging
import os
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms
from torchvision.transforms import InterpolationMode

from config import ExperimentConfig
from utils.experiment import available_cpu_count


@dataclass(frozen=True)
class DataBundle:
    train: DataLoader
    val: DataLoader
    test: DataLoader
    num_classes: int
    in_channels: int


class CUB200Dataset(Dataset):
    """Read the official CUB split without moving or duplicating source images."""

    def __init__(self, root: Path, train: bool, transform=None):
        self.root = root
        self.transform = transform
        image_lines = (root / "images.txt").read_text(encoding="utf-8").splitlines()
        split_lines = (root / "train_test_split.txt").read_text(encoding="utf-8").splitlines()
        labels_lines = (root / "image_class_labels.txt").read_text(encoding="utf-8").splitlines()
        image_paths = {int(line.split()[0]): line.split(maxsplit=1)[1] for line in image_lines}
        split = {int(line.split()[0]): int(line.split()[1]) for line in split_lines}
        labels = {int(line.split()[0]): int(line.split()[1]) - 1 for line in labels_lines}
        self.samples = [
            (root / "images" / image_paths[index], labels[index])
            for index in sorted(image_paths)
            if bool(split[index]) == train
        ]
        if not self.samples or not self.samples[0][0].exists():
            raise FileNotFoundError("Official CUB image tree is incomplete")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        path, label = self.samples[index]
        with Image.open(path) as image:
            image = image.convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, label


def _transforms(dataset: str, image_size: int):
    stats = {
        "mnist": ((0.1307,), (0.3081,)),
        "cifar10": ((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
        "cifar100": ((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)),
        "cub200": ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    }
    mean, std = stats[dataset]
    train_transform = transforms.Compose(
        [
            transforms.Resize(256, interpolation=InterpolationMode.BICUBIC),
            transforms.RandomCrop(image_size),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )
    eval_transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size), interpolation=InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )
    return train_transform, eval_transform


def _torchvision_dataset(name: str, root: Path, train: bool, transform):
    if name == "mnist":
        return datasets.MNIST(root, train=train, download=True, transform=transform)
    if name == "cifar10":
        return datasets.CIFAR10(root, train=train, download=True, transform=transform)
    if name == "cifar100":
        return datasets.CIFAR100(root, train=train, download=True, transform=transform)
    raise ValueError(name)


def _cub_dataset(root: Path, train: bool, transform):
    cub_root = root / "CUB_200_2011"
    try:
        return CUB200Dataset(cub_root, train=train, transform=transform)
    except (FileNotFoundError, OSError):
        legacy_split = cub_root / ("train" if train else "test")
        if not legacy_split.exists():
            raise FileNotFoundError(
                f"CUB-200 was not found under {cub_root}. Extract CUB_200_2011.tgz without moving images."
            )
        return datasets.ImageFolder(legacy_split, transform=transform)


def _make_dataset(name: str, root: Path, train: bool, transform):
    if name == "cub200":
        return _cub_dataset(root, train, transform)
    return _torchvision_dataset(name, root, train, transform)


def _seed_worker(worker_id: int) -> None:
    """Keep image workers deterministic and prevent CPU thread oversubscription."""
    del worker_id
    worker_seed = torch.initial_seed() % (2**32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)
    torch.set_num_threads(1)


def _shared_memory_bytes() -> int | None:
    try:
        stats = os.statvfs("/dev/shm")
    except (FileNotFoundError, OSError):
        return None
    return stats.f_bavail * stats.f_frsize


def _loader(
    dataset,
    batch_size: int,
    shuffle: bool,
    workers: int,
    prefetch_factor: int,
    seed: int,
    image_size: int,
    channels: int,
    role: str,
    drop_last: bool = False,
) -> DataLoader:
    generator = torch.Generator().manual_seed(seed)
    cpu_count = available_cpu_count()
    effective_workers = min(max(0, workers), max(0, cpu_count - 2))
    effective_prefetch = max(1, prefetch_factor)
    shm_bytes = _shared_memory_bytes()

    # A 64 MiB container cannot hold several prefetched 224x224 validation batches.
    # Keep training workers for throughput, but use the main process for eval there.
    if role != "train" and shm_bytes is not None and shm_bytes < 256 * 1024**2:
        if effective_workers > 0:
            logging.info(
                "%s DataLoader: /dev/shm=%d MiB; forcing num_workers=0 to avoid bus errors",
                role,
                shm_bytes // 1024**2,
            )
        effective_workers = 0
        effective_prefetch = 1

    estimated_batch_bytes = max(1, batch_size * channels * image_size * image_size * 4)
    if role == "train" and shm_bytes is not None:
        budget = int(shm_bytes * 0.75)
        while (
            effective_workers > 0
            and effective_workers * effective_prefetch * estimated_batch_bytes * 1.25 > budget
        ):
            if effective_prefetch > 1:
                effective_prefetch -= 1
            else:
                effective_workers -= 1

    if effective_workers != workers or effective_prefetch != prefetch_factor:
        logging.info(
            "%s DataLoader adjusted: workers %d->%d, prefetch %d->%d, /dev/shm=%s MiB",
            role,
            workers,
            effective_workers,
            prefetch_factor,
            effective_prefetch,
            "unknown" if shm_bytes is None else shm_bytes // 1024**2,
        )

    pin_memory = torch.cuda.is_available()
    loader_kwargs = {
        "batch_size": batch_size,
        "shuffle": shuffle,
        "num_workers": effective_workers,
        "pin_memory": pin_memory,
        "generator": generator,
        "drop_last": drop_last,
    }
    if effective_workers > 0:
        loader_kwargs.update(
            {
                "persistent_workers": role == "train",
                "prefetch_factor": effective_prefetch,
                "worker_init_fn": _seed_worker,
            }
        )
    if pin_memory:
        loader_kwargs["pin_memory_device"] = "cuda"

    try:
        return DataLoader(dataset, **loader_kwargs)
    except (TypeError, RuntimeError) as error:
        # Older PyTorch versions do not accept pin_memory_device.
        if "pin_memory_device" not in loader_kwargs:
            raise
        logging.warning("pin_memory_device is unavailable; using generic pinned memory: %s", error)
        loader_kwargs.pop("pin_memory_device")
        return DataLoader(dataset, **loader_kwargs)


def get_data_loaders(cfg: ExperimentConfig) -> DataBundle:
    name = cfg.dataset.lower()
    train_transform, eval_transform = _transforms(name, cfg.image_size)
    train_view = _make_dataset(name, cfg.data_dir, True, train_transform)
    val_view = _make_dataset(name, cfg.data_dir, True, eval_transform)
    test_dataset = _make_dataset(name, cfg.data_dir, False, eval_transform)

    dataset_size = len(train_view)
    val_size = max(1, int(round(dataset_size * cfg.val_fraction)))
    indices = torch.randperm(dataset_size, generator=torch.Generator().manual_seed(cfg.seed)).tolist()
    val_indices = indices[:val_size]
    train_indices = indices[val_size:]
    train_dataset = Subset(train_view, train_indices)
    val_dataset = Subset(val_view, val_indices)

    return DataBundle(
        train=_loader(
            train_dataset,
            cfg.batch_size,
            True,
            cfg.num_workers,
            cfg.prefetch_factor,
            cfg.seed,
            cfg.image_size,
            cfg.preset["in_channels"],
            "train",
            drop_last=True,
        ),
        val=_loader(
            val_dataset,
            cfg.eval_batch_size,
            False,
            cfg.eval_num_workers,
            cfg.prefetch_factor,
            cfg.seed,
            cfg.image_size,
            cfg.preset["in_channels"],
            "val",
        ),
        test=_loader(
            test_dataset,
            cfg.eval_batch_size,
            False,
            cfg.eval_num_workers,
            cfg.prefetch_factor,
            cfg.seed,
            cfg.image_size,
            cfg.preset["in_channels"],
            "test",
        ),
        num_classes=cfg.preset["num_classes"],
        in_channels=cfg.preset["in_channels"],
    )
