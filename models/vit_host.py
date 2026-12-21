from __future__ import annotations

from collections import OrderedDict

import timm
import torch
import torch.nn as nn

from config import DATASET_PRESETS


class UniversalViT(nn.Module):
    """ViT host with an explicit registry of watermarkable components."""

    def __init__(
        self,
        dataset_name: str,
        model_name: str,
        pretrained: bool = True,
        gradient_checkpointing: bool = False,
    ):
        super().__init__()
        dataset_name = dataset_name.lower()
        if dataset_name not in DATASET_PRESETS:
            raise ValueError(f"Unsupported dataset: {dataset_name}")
        preset = DATASET_PRESETS[dataset_name]
        self.dataset_name = dataset_name
        self.model_name = model_name
        self.model = timm.create_model(
            model_name,
            pretrained=pretrained,
            in_chans=preset["in_channels"],
            num_classes=preset["num_classes"],
        )
        if gradient_checkpointing and hasattr(self.model, "set_grad_checkpointing"):
            self.model.set_grad_checkpointing(enable=True)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.model(images)

    def watermark_parameters(self, components: tuple[str, ...]) -> "OrderedDict[str, nn.Parameter]":
        registry: "OrderedDict[str, nn.Parameter]" = OrderedDict()
        for block_id, block in enumerate(self.model.blocks):
            available = {
                "attn.qkv": block.attn.qkv.weight,
                "attn.proj": block.attn.proj.weight,
                "mlp.fc1": block.mlp.fc1.weight,
                "mlp.fc2": block.mlp.fc2.weight,
            }
            for component in components:
                if component not in available:
                    raise ValueError(f"Unsupported watermark component: {component}")
                registry[f"blocks.{block_id}.{component}.weight"] = available[component]
        return registry

    @property
    def num_blocks(self) -> int:
        return len(self.model.blocks)
