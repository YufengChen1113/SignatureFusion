from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class AdaptiveFusionOutputHead(nn.Module):
    """Pixel-wise source weighting and logit-space detail refinement head."""

    def __init__(self, channels: int = 32, variant: str = "pixel_gate", hidden_channels: int = 16) -> None:
        super().__init__()
        self.channels = int(channels)
        self.variant = variant
        self.gate_features = nn.Sequential(
            nn.Conv2d(self.channels + 3, hidden_channels, 3, padding=1),
            nn.GELU(),
        )
        self.gate_projection = nn.Conv2d(hidden_channels, 1, 1)
        nn.init.zeros_(self.gate_projection.weight)
        nn.init.zeros_(self.gate_projection.bias)

    def source_weight(self, features: torch.Tensor, gray: torch.Tensor, ir: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=features.device.type, enabled=False):
            features, gray, ir = features.float(), gray.float(), ir.float()
            evidence = torch.cat((features, gray, ir, (gray - ir).abs()), dim=1)
            return torch.sigmoid(self.gate_projection(self.gate_features(evidence)))

    def forward(
        self,
        features: torch.Tensor,
        gray: torch.Tensor,
        ir: torch.Tensor,
        fusion_residual: torch.Tensor,
    ) -> torch.Tensor:
        with torch.autocast(device_type=features.device.type, enabled=False):
            gray, ir = gray.float(), ir.float()
            weight = self.source_weight(features, gray, ir)
            base = (gray + ir) * 0.5 + (weight - 0.5) * (gray - ir)
            logits = torch.logit(base.clamp(1e-4, 1.0 - 1e-4)) + fusion_residual.float()
            return torch.sigmoid(logits)
