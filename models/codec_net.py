from __future__ import annotations

import torch
import torch.nn as nn


class HolographicEncoder(nn.Module):
    def __init__(self, watermark_length: int, num_slots: int, patch_size: int, hidden_dim: int = 256):
        super().__init__()
        self.patch_size = patch_size
        self.slot_embedding = nn.Embedding(num_slots, 64)
        self.net = nn.Sequential(
            nn.Linear(watermark_length + 64, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2),
            nn.GELU(),
            nn.Linear(hidden_dim * 2, patch_size * patch_size),
            nn.Tanh(),
        )
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, watermark: torch.Tensor, slot_ids: torch.Tensor) -> torch.Tensor:
        slot_features = self.slot_embedding(slot_ids)
        encoded = self.net(torch.cat((watermark, slot_features), dim=1))
        return encoded.view(-1, 1, self.patch_size, self.patch_size)


class HolographicDecoder(nn.Module):
    def __init__(self, watermark_length: int, num_slots: int, patch_size: int):
        super().__init__()
        self.patch_size = patch_size
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 128),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.projection = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 512),
            nn.LayerNorm(512),
            nn.GELU(),
        )
        self.watermark_head = nn.Linear(512, watermark_length)
        self.slot_head = nn.Linear(512, num_slots)

    def forward(self, patches: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.projection(self.features(patches))
        return self.watermark_head(features), self.slot_head(features)
