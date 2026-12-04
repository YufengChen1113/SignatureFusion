from __future__ import annotations

import copy
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .convnext import get_convnext_arch
from .output_head import AdaptiveFusionOutputHead
from .signature_modules import (
    MODES,
    SignatureCrossAttention,
    SignatureReadout,
    SignatureSelectionUpsample,
    calibrate_readouts,
)


def _refine_block(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1),
        nn.GroupNorm(math.gcd(8, cout) if cout >= 16 else 1, cout),
        nn.GELU(),
        nn.Conv2d(cout, cout, 3, padding=1),
        nn.GELU(),
    )


def luminance(vi: torch.Tensor) -> torch.Tensor:
    weights = vi.new_tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)
    return (vi * weights).sum(1, keepdim=True).clamp(0.0, 1.0)


class ConvNeXtStages(nn.Module):
    """Multi-scale four-stage feature extractor wrapping DINOv3 ConvNeXt-L."""

    def __init__(self, backbone: nn.Module, frozen: bool = True) -> None:
        super().__init__()
        self.backbone = backbone
        self.channels = tuple(backbone.embed_dims)
        self.frozen = frozen
        if frozen:
            self.backbone.requires_grad_(False).eval()

    def train(self, mode: bool = True):
        super().train(mode)
        if self.frozen:
            self.backbone.eval()
        return self

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        outputs = []
        for downsample, stage in zip(self.backbone.downsample_layers, self.backbone.stages):
            x = stage(downsample(x))
            outputs.append(x)
        return outputs


class SignatureFusion(nn.Module):
    """SignatureFusion network with dual ConvNeXt-L encoders, four SPIA stages, and five CPGU stages."""

    def __init__(
        self,
        encoder_vi: nn.Module,
        encoder_ir: nn.Module,
        channels: tuple[int, ...] = (192, 384, 768, 1536),
        width: int = 32,
        descriptor_dim: int = 4,
        window_size: int = 3,
        query_chunk_size: int = 4096,
        mode: str = "full",
    ) -> None:
        super().__init__()
        self.encoder_vi = encoder_vi
        self.encoder_ir = encoder_ir
        self.width = width

        self.stage_projection = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(c, width, 1),
                nn.GroupNorm(math.gcd(8, width) if width >= 16 else 1, width),
                nn.GELU(),
            )
            for c in channels
        ])
        opts = dict(
            descriptor_dim=descriptor_dim,
            window_size=window_size,
            query_chunk_size=query_chunk_size,
        )
        self.interactions = nn.ModuleList([SignatureCrossAttention(width, **opts) for _ in channels])
        self.deep_merge = _refine_block(2 * width, width)
        self.decoder = nn.ModuleList([SignatureSelectionUpsample(width, **opts) for _ in range(3)])

        self.detail_full = _refine_block(1, width)
        self.detail_half = nn.Sequential(nn.Conv2d(width, width, 3, stride=2, padding=1), nn.GELU())
        self.up_half = SignatureSelectionUpsample(width, **opts)
        self.up_full = SignatureSelectionUpsample(width, **opts)

        self.residual_head = nn.Conv2d(width, 1, 1)
        nn.init.normal_(self.residual_head.weight, std=1e-3)
        nn.init.zeros_(self.residual_head.bias)
        self.output_head = AdaptiveFusionOutputHead(width, "pixel_gate")

        self.register_buffer("rgb_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("rgb_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        self.head_vi = nn.Conv2d(width, 1, 1)
        self.head_ir = nn.Conv2d(width, 1, 1)
        for head in (self.head_vi, self.head_ir):
            nn.init.normal_(head.weight, std=1e-3)
            nn.init.zeros_(head.bias)

        self.set_readout_mode(mode)
        self.set_training_epoch(1)

    def signature_readouts(self) -> dict[str, SignatureReadout]:
        return {name: m for name, m in self.named_modules() if isinstance(m, SignatureReadout)}

    def set_readout_mode(self, mode: str):
        if mode not in MODES:
            raise ValueError(f"Unknown mode {mode!r}; expected one of {MODES}")
        for m in self.modules():
            if isinstance(m, SignatureReadout):
                m.mode = mode
        self.readout_mode = mode
        return self

    def calibrate(self, captures: dict[str, list], target_kl: float = 0.05, max_queries: int = 128) -> None:
        device_type = next(self.parameters()).device.type
        with torch.autocast(device_type=device_type, enabled=False):
            calibrate_readouts(self, captures, target_kl=target_kl, max_queries=max_queries)

    def train(self, mode: bool = True):
        super().train(mode)
        for encoder in (self.encoder_vi, self.encoder_ir):
            encoder.eval()
        return self

    def set_training_epoch(self, epoch: int, freeze_epochs: int = 10) -> bool:
        unfreeze = epoch >= (freeze_epochs + 1)
        for encoder in (self.encoder_vi, self.encoder_ir):
            encoder.requires_grad_(False)
            backbone = getattr(encoder, "backbone", encoder)
            if unfreeze:
                backbone.stages[-1].requires_grad_(True)
                if hasattr(backbone, "downsample_layers"):
                    backbone.downsample_layers[-1].requires_grad_(True)
            if hasattr(encoder, "frozen"):
                encoder.frozen = not unfreeze
            encoder.eval()
        self.training_epoch = epoch
        self.last_stage_unfrozen = unfreeze
        return unfreeze

    def parameter_groups(self, fusion_lr: float = 2e-4, backbone_lr: float = 1e-5) -> list[dict]:
        backbone_ids = {
            id(p) for enc in (self.encoder_vi, self.encoder_ir) for p in enc.parameters()
        }
        return [
            {"name": "fusion", "params": [p for p in self.parameters() if id(p) not in backbone_ids], "lr": fusion_lr},
            {"name": "backbone", "params": [p for p in self.parameters() if id(p) in backbone_ids], "lr": backbone_lr},
        ]

    def forward(self, vi: torch.Tensor, ir: torch.Tensor, return_aux: bool = False):
        height, width = vi.shape[-2:]
        padding = (0, (-width) % 32, 0, (-height) % 32)
        vi = F.pad(vi, padding, mode="replicate")
        ir = F.pad(ir, padding, mode="replicate")
        gray = luminance(vi)

        vi_stages = self.encoder_vi((vi - self.rgb_mean) / self.rgb_std)
        ir_stages = self.encoder_ir((ir.repeat(1, 3, 1, 1) - self.rgb_mean) / self.rgb_std)

        vi_skips, ir_skips = [], []
        for proj, inter, fv, fi in zip(self.stage_projection, self.interactions, vi_stages, ir_stages):
            sv, si = inter(proj(fv), proj(fi))
            vi_skips.append(sv)
            ir_skips.append(si)

        x = self.deep_merge(torch.cat((vi_skips[-1], ir_skips[-1]), dim=1))
        for block, idx in zip(self.decoder, (2, 1, 0)):
            x = block(x, vi_skips[idx], ir_skips[idx])

        full_vi, full_ir = self.detail_full(gray), self.detail_full(ir)
        half_vi, half_ir = self.detail_half(full_vi), self.detail_half(full_ir)
        x = self.up_half(x, half_vi, half_ir)

        if return_aux:
            x, selection_weights = self.up_full(x, full_vi, full_ir, return_weights=True)
        else:
            x = self.up_full(x, full_vi, full_ir)

        fusion_residual = self.residual_head(x).float()
        fused = self.output_head(x, gray, ir, fusion_residual)

        residual_vi, residual_ir = self.head_vi(x).float(), self.head_ir(x).float()
        with torch.autocast(device_type=x.device.type, enabled=False):
            re_vi = torch.sigmoid(torch.logit(gray.float().clamp(1e-4, 1.0 - 1e-4)) + residual_vi)
            re_ir = torch.sigmoid(torch.logit(ir.float().clamp(1e-4, 1.0 - 1e-4)) + residual_ir)

        outputs = tuple(v[..., :height, :width] for v in (fused, re_vi, re_ir))
        if not return_aux:
            return outputs
        return outputs, {
            "selection_weights": selection_weights[..., :height, :width],
            "visible_source_weight": self.output_head.source_weight(x, gray, ir)[..., :height, :width],
        }

    def forward_fused(self, vi: torch.Tensor, ir: torch.Tensor) -> torch.Tensor:
        return self.forward(vi, ir)[0]


def build_signature_fusion(
    backbone_weights: str | Path | None = None,
    width: int = 32,
    descriptor_dim: int = 4,
    window_size: int = 3,
    query_chunk_size: int = 4096,
    mode: str = "full",
) -> SignatureFusion:
    """Build SignatureFusion with dual ConvNeXt-L encoders (optionally loading pretrained DINOv3 weights)."""
    backbone_vi = get_convnext_arch("convnext_large")(patch_size=None, drop_path_rate=0.0)
    if backbone_weights is not None:
        state = torch.load(str(backbone_weights), map_location="cpu", weights_only=True)
        backbone_vi.load_state_dict(state, strict=True)
    backbone_ir = copy.deepcopy(backbone_vi)
    enc_vi = ConvNeXtStages(backbone_vi, frozen=True)
    enc_ir = ConvNeXtStages(backbone_ir, frozen=True)
    return SignatureFusion(
        enc_vi,
        enc_ir,
        channels=enc_vi.channels,
        width=width,
        descriptor_dim=descriptor_dim,
        window_size=window_size,
        query_chunk_size=query_chunk_size,
        mode=mode,
    )
