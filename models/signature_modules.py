from __future__ import annotations

import math
from typing import Sequence

import torch
from torch import Tensor, nn
import torch.nn.functional as F

MODES = ("raw", "full", "first_order", "mixed_off", "multiscale")
CAL_MODES = MODES[1:]


def signature2(path: Tensor) -> tuple[Tensor, Tensor]:
    """Compute first-order and second-order iterated integrals of a piecewise-linear path [..., L, D]."""
    if path.ndim < 2 or path.shape[-2] < 1 or path.shape[-1] < 1:
        raise ValueError("path must have shape [..., L>=1, D>=1]")
    s1 = torch.zeros_like(path[..., 0, :])
    s2 = path.new_zeros((*path.shape[:-2], path.shape[-1], path.shape[-1]))
    for dx in (path[..., 1:, :] - path[..., :-1, :]).unbind(dim=-2):
        s2 = s2 + s1.unsqueeze(-1) * dx.unsqueeze(-2) + 0.5 * dx.unsqueeze(-1) * dx.unsqueeze(-2)
        s1 = s1 + dx
    return s1, s2


def signature_features(path: Tensor) -> Tensor:
    """Extract 19D SPSE descriptor: [origin z_1(p), net increment S^1, upper(A)]."""
    if path.shape[-1] < 2:
        raise ValueError("path requires descriptor channels plus scale coordinate")
    s1, s2 = signature2(path)
    rows, cols = torch.triu_indices(path.shape[-1], path.shape[-1], offset=1, device=path.device)
    area = 0.5 * (s2 - s2.transpose(-1, -2))
    return torch.cat((path[..., 0, :-1], s1, area[..., rows, cols]), dim=-1)


def cross_area(q: Tensor, k: Tensor) -> Tensor:
    """Compute cross-path mixed signed area matrix C(X_p, X_q) for synchronous paths."""
    lead = torch.broadcast_shapes(q.shape[:-2], k.shape[:-2])
    area = q.new_zeros((*lead, q.shape[-1], k.shape[-1]))
    q_prefix = torch.zeros_like(q[..., 0, :])
    k_prefix = torch.zeros_like(k[..., 0, :])
    dq = q[..., 1:, :] - q[..., :-1, :]
    dk = k[..., 1:, :] - k[..., :-1, :]
    for q_step, k_step in zip(dq.unbind(-2), dk.unbind(-2)):
        area = area + 0.5 * (
            q_prefix.unsqueeze(-1) * k_step.unsqueeze(-2)
            - q_step.unsqueeze(-1) * k_prefix.unsqueeze(-2)
        )
        q_prefix = q_prefix + q_step
        k_prefix = k_prefix + k_step
    return area


class ScalePath(nn.Module):
    """Scale Path Signature Encoding (SPSE) path constructor over concentric windows."""

    def __init__(
        self,
        channels: int,
        descriptor_dim: int = 4,
        scales: Sequence[int] = (1, 3, 5, 7),
    ) -> None:
        super().__init__()
        self.scales = tuple(scales)
        self.channels = channels
        self.descriptor_dim = descriptor_dim
        hidden = max(descriptor_dim * 2, channels // 4)
        self.descriptor = nn.Sequential(
            nn.Conv2d(channels, hidden, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden, descriptor_dim, 1),
            nn.Tanh(),
        )
        log_scales = torch.tensor(self.scales, dtype=torch.float32).log()
        time = (log_scales - log_scales[0]) / (log_scales[-1] - log_scales[0])
        self.register_buffer("time", time)

    def forward(self, x: Tensor) -> Tensor:
        z = self.descriptor(x)
        pooled = [
            F.avg_pool2d(z, s, stride=1, padding=s // 2, count_include_pad=False)
            for s in self.scales
        ]
        path = torch.stack(pooled, dim=2).permute(0, 3, 4, 2, 1)
        time = self.time.to(dtype=path.dtype).view(1, 1, 1, -1, 1).expand(*path.shape[:-1], 1)
        return torch.cat((path, time), dim=-1)


class SignatureReadout(nn.Module):
    """Neighborhood path-signature matching and linear value readout shared by SPIA and CPGU."""

    def __init__(
        self,
        channels: int,
        descriptor_dim: int = 4,
        window_size: int = 3,
        num_sources: int = 1,
        query_chunk_size: int = 4096,
        scales: Sequence[int] = (1, 3, 5, 7),
    ) -> None:
        super().__init__()
        self.channels = channels
        self.num_sources = num_sources
        self.window_size = window_size
        self.query_chunk_size = query_chunk_size
        self.scale_path = ScalePath(channels, descriptor_dim, scales)
        self.value = nn.Conv2d(channels, channels, 1)
        self.area_score = nn.Linear(descriptor_dim * descriptor_dim, 1, bias=False)
        nn.init.zeros_(self.area_score.weight)
        self.raw_temperature = nn.Parameter(torch.tensor(math.log(math.expm1(1.0))))
        self.spatial_bias = nn.Parameter(torch.zeros(window_size ** 2))
        self.source_bias = nn.Parameter(torch.zeros(num_sources))

        radius = window_size // 2
        yy, xx = torch.meshgrid(
            torch.arange(-radius, radius + 1),
            torch.arange(-radius, radius + 1),
            indexing="ij",
        )
        self.register_buffer("offsets", torch.stack((yy.flatten(), xx.flatten()), -1))

        coordinates = 2 * descriptor_dim + 1 + descriptor_dim * (descriptor_dim + 1) // 2
        self.register_buffer("feature_scale", torch.ones(coordinates))
        self.register_buffer("mixed_scale", torch.ones(descriptor_dim * descriptor_dim))
        self.register_buffer("mode_temperature", torch.ones(len(CAL_MODES)))
        self.register_buffer("calibrated", torch.tensor(False))

        mlp_dim = len(self.scale_path.scales) * descriptor_dim
        self.multiscale_mlp = nn.Sequential(
            nn.Linear(mlp_dim, mlp_dim),
            nn.GELU(),
            nn.Linear(mlp_dim, mlp_dim, bias=False),
        )
        self.mode = "full"
        self.disable_second_order = False
        self.disable_mixed = False

    @property
    def temperature(self) -> Tensor:
        return F.softplus(self.raw_temperature) + 1e-4

    def _features(self, path: Tensor, mode: str) -> Tensor:
        if mode == "multiscale":
            return self.multiscale_mlp(path[..., :-1].flatten(-2))
        features = signature_features(path) * self.feature_scale
        if mode == "first_order" or self.disable_second_order:
            d = path.shape[-1] - 1
            keep = torch.ones_like(self.feature_scale)
            keep[2 * d + 1:] = 0
            features = features * keep
        return features

    def _mixed_score(self, q_path: Tensor, key_path: Tensor, mode: str) -> Tensor:
        if mode in ("first_order", "mixed_off", "multiscale") or self.disable_mixed or self.disable_second_order:
            return q_path.new_zeros(torch.broadcast_shapes(q_path.shape[:-2], key_path.shape[:-2]))
        area = cross_area(q_path[..., :-1], key_path[..., :-1]).flatten(-2)
        return self.area_score(area * self.mixed_scale).squeeze(-1)

    def _forward_raw(self, query: Tensor, sources: Sequence[Tensor], return_weights: bool = False):
        batch, channels, height, width = query.shape
        pixels = height * width
        query_path = self.scale_path(query).flatten(1, 2)
        query_sig = signature_features(query_path)
        source_paths = [self.scale_path(s).flatten(1, 2) for s in sources]
        source_sigs = [signature_features(p) for p in source_paths]
        source_values = [self.value(s).flatten(2).transpose(1, 2) for s in sources]
        bias = (self.source_bias[:, None] + self.spatial_bias[None, :]).flatten()
        output_chunks, weight_chunks = [], []

        for start in range(0, pixels, self.query_chunk_size):
            stop = min(start + self.query_chunk_size, pixels)
            positions = torch.arange(start, stop, device=query.device)
            row = positions[:, None] // width + self.offsets[None, :, 0]
            col = positions[:, None] % width + self.offsets[None, :, 1]
            valid = (row >= 0) & (row < height) & (col >= 0) & (col < width)
            index = row.clamp(0, height - 1) * width + col.clamp(0, width - 1)
            key_path = torch.cat([p[:, index] for p in source_paths], dim=2)
            key_sig = torch.cat([s[:, index] for s in source_sigs], dim=2)
            values = torch.cat([v[:, index] for v in source_values], dim=2)
            q_path = query_path[:, start:stop, None]
            q_sig = query_sig[:, start:stop, None]
            distance = (q_sig - key_sig).square().mean(dim=-1)
            area = cross_area(q_path[..., :-1], key_path[..., :-1])
            score = -distance / self.temperature + self.area_score(area.flatten(-2)).squeeze(-1) + bias
            mask = valid.repeat(1, self.num_sources).unsqueeze(0)
            score = score.masked_fill(~mask, float("-inf"))
            softmax_dtype = torch.float32 if score.dtype in (torch.float16, torch.bfloat16) else score.dtype
            weights = F.softmax(score, dim=-1, dtype=softmax_dtype).to(values.dtype)
            output_chunks.append(torch.einsum("bqn,bqnc->bqc", weights, values))
            if return_weights:
                weight_chunks.append(weights)

        output = torch.cat(output_chunks, dim=1).transpose(1, 2).reshape(batch, channels, height, width)
        if not return_weights:
            return output
        weights = (
            torch.cat(weight_chunks, dim=1)
            .reshape(batch, height, width, self.num_sources, self.window_size ** 2)
            .permute(0, 3, 4, 1, 2)
            .contiguous()
        )
        return output, weights

    def forward(self, query: Tensor, sources: Sequence[Tensor], return_weights: bool = False):
        with torch.autocast(device_type=query.device.type, enabled=False):
            query = query.float()
            sources = [s.float() for s in sources]
            if self.mode == "raw":
                return self._forward_raw(query, sources, return_weights=return_weights)
            if self.mode not in CAL_MODES or not bool(self.calibrated):
                raise RuntimeError("Readout group standardization buffers must be calibrated before inference.")

            batch, channels, height, width = query.shape
            pixels = height * width
            mode = self.mode
            temperature = self.temperature * self.mode_temperature[CAL_MODES.index(mode)]
            q_path = self.scale_path(query).flatten(1, 2)
            q_features = self._features(q_path, mode)
            paths = [self.scale_path(s).flatten(1, 2) for s in sources]
            features = [self._features(p, mode) for p in paths]
            values = [self.value(s).flatten(2).transpose(1, 2) for s in sources]
            bias = (self.source_bias[:, None] + self.spatial_bias[None, :]).flatten()
            outputs, all_weights = [], []

            for start in range(0, pixels, self.query_chunk_size):
                stop = min(start + self.query_chunk_size, pixels)
                position = torch.arange(start, stop, device=query.device)
                row = position[:, None] // width + self.offsets[None, :, 0]
                col = position[:, None] % width + self.offsets[None, :, 1]
                valid = (row >= 0) & (row < height) & (col >= 0) & (col < width)
                index = row.clamp(0, height - 1) * width + col.clamp(0, width - 1)
                keys = torch.cat([f[:, index] for f in features], dim=2)
                key_paths = torch.cat([p[:, index] for p in paths], dim=2)
                candidate_values = torch.cat([v[:, index] for v in values], dim=2)
                distance = (q_features[:, start:stop, None] - keys).square().mean(-1)
                mixed = self._mixed_score(q_path[:, start:stop, None], key_paths, mode)
                score = (-distance + mixed) / temperature + bias
                mask = valid.repeat(1, self.num_sources).unsqueeze(0)
                score = score.masked_fill(~mask, float("-inf"))
                dtype = torch.float32 if score.dtype in (torch.float16, torch.bfloat16) else score.dtype
                weights = F.softmax(score, -1, dtype=dtype).to(candidate_values.dtype)
                outputs.append(torch.einsum("bqn,bqnc->bqc", weights, candidate_values))
                if return_weights:
                    all_weights.append(weights)

            output = torch.cat(outputs, 1).transpose(1, 2).reshape(batch, channels, height, width)
            if not return_weights:
                return output
            weights = (
                torch.cat(all_weights, 1)
                .reshape(batch, height, width, self.num_sources, self.window_size ** 2)
                .permute(0, 3, 4, 1, 2)
                .contiguous()
            )
            return output, weights


class SignatureCrossAttention(nn.Module):
    """Synchronous Path Interaction Attention (SPIA) module."""

    def __init__(
        self,
        channels: int,
        descriptor_dim: int = 4,
        window_size: int = 3,
        query_chunk_size: int = 4096,
        scales: Sequence[int] = (1, 3, 5, 7),
    ) -> None:
        super().__init__()
        self.readout = SignatureReadout(channels, descriptor_dim, window_size, 1, query_chunk_size, scales)
        self.gate_logits = nn.Parameter(torch.full((2,), math.log(0.1 / 0.9)))

    def forward(self, vi: Tensor, ir: Tensor) -> tuple[Tensor, Tensor]:
        gates = self.gate_logits.sigmoid()
        vi_read = self.readout(vi, [ir])
        ir_read = self.readout(ir, [vi])
        return vi + gates[0] * vi_read, ir + gates[1] * ir_read


class SignatureSelectionUpsample(nn.Module):
    """Cross-Source Path-Guided Upsampling (CPGU) module."""

    def __init__(
        self,
        channels: int,
        descriptor_dim: int = 4,
        window_size: int = 3,
        query_chunk_size: int = 4096,
        scales: Sequence[int] = (1, 3, 5, 7),
    ) -> None:
        super().__init__()
        self.readout = SignatureReadout(channels, descriptor_dim, window_size, 2, query_chunk_size, scales)
        self.refine = nn.Sequential(
            nn.Conv2d(2 * channels, channels, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(channels, channels, 3, padding=1),
        )

    def forward(
        self,
        coarse: Tensor,
        vi_skip: Tensor,
        ir_skip: Tensor,
        return_weights: bool = False,
    ):
        base = F.interpolate(coarse, size=vi_skip.shape[-2:], mode="bilinear", align_corners=False)
        result = self.readout(base, [vi_skip, ir_skip], return_weights=return_weights)
        if return_weights:
            aggregate, weights = result
        else:
            aggregate = result
        output = base + self.refine(torch.cat((base, aggregate), dim=1))
        return (output, weights) if return_weights else output


@torch.no_grad()
def _sample_paths(module: SignatureReadout, query: Tensor, sources: Sequence[Tensor], max_queries: int = 128):
    device = module.value.weight.device
    query = query.to(device=device, dtype=module.value.weight.dtype)
    sources = [s.to(device=device, dtype=query.dtype) for s in sources]
    batch, _, height, width = query.shape
    pixels = height * width
    selected = torch.linspace(0, batch * pixels - 1, min(max_queries, batch * pixels), device=device).round().long()
    batch_index, positions = selected // pixels, selected % pixels
    row = positions[:, None] // width + module.offsets[None, :, 0]
    col = positions[:, None] % width + module.offsets[None, :, 1]
    valid = (row >= 0) & (row < height) & (col >= 0) & (col < width)
    index = row.clamp(0, height - 1) * width + col.clamp(0, width - 1)
    query_paths = module.scale_path(query).flatten(1, 2)[batch_index, positions, None]
    source_paths = [module.scale_path(s).flatten(1, 2) for s in sources]
    key_paths = torch.cat([p[batch_index[:, None], index] for p in source_paths], dim=1)
    return {
        "query_paths": query_paths,
        "key_paths": key_paths,
        "valid": valid.repeat(1, module.num_sources),
    }


def _center(values: Tensor, valid: Tensor) -> Tensor:
    mask = valid
    while mask.ndim < values.ndim:
        mask = mask.unsqueeze(-1)
    kept = values.masked_fill(~mask, 0)
    denominator = valid.sum(1, keepdim=True)
    while denominator.ndim < values.ndim:
        denominator = denominator.unsqueeze(-1)
    mean = kept.sum(1, keepdim=True) / denominator
    return (values - mean).masked_fill(~mask, 0)


def _kl(content: Tensor, bias: Tensor, valid: Tensor, temperature: float) -> float:
    scores = content.double() / temperature + bias.double()
    logp = scores.masked_fill(~valid, float("-inf")).log_softmax(-1)
    probability = logp.exp()
    terms = (probability * (logp + valid.sum(-1, keepdim=True).double().log())).masked_fill(~valid, 0)
    return float(terms.sum(-1).mean().item())


def _match_temperature(content: Tensor, bias: Tensor, valid: Tensor, learned_temperature: float, target: float) -> float:
    low, high = -25.0, 25.0
    for _ in range(60):
        middle = (low + high) / 2
        if _kl(content, bias, valid, learned_temperature * math.exp(middle)) > target:
            low = middle
        else:
            high = middle
    return math.exp((low + high) / 2)


@torch.no_grad()
def calibrate_readouts(
    model: nn.Module,
    captures: dict[str, list],
    target_kl: float = 0.05,
    max_queries: int = 128,
    score_rms_floor: float = 1e-10,
    mixed_rms_floor: float = 1e-6,
) -> None:
    """One-off parameter-free group standardization calibration prior to optimization."""
    modules = {n: m for n, m in model.named_modules() if isinstance(m, SignatureReadout)}
    for name, module in modules.items():
        records = [_sample_paths(module, q, s, max_queries) for q, s in captures[name]]
        d = module.scale_path.descriptor_dim
        size = module.feature_scale.numel()
        _, cols = torch.triu_indices(d + 1, d + 1, 1, device=module.feature_scale.device)
        masks = {
            "origin": torch.arange(size, device=cols.device) < d,
            "level1": (torch.arange(size, device=cols.device) >= d) & (torch.arange(size, device=cols.device) < 2 * d + 1),
        }
        for label, area_mask in (("feature_feature_area", cols < d), ("time_feature_area", cols == d)):
            mask = torch.zeros(size, device=cols.device, dtype=torch.bool)
            mask[2 * d + 1:] = area_mask
            masks[label] = mask

        group_squares = {g: 0.0 for g in masks}
        mixed_squares = torch.zeros(d * d, device=cols.device, dtype=torch.float64)
        valid_count = 0
        for record in records:
            q, k, valid = record["query_paths"], record["key_paths"], record["valid"]
            diff2 = (signature_features(q) - signature_features(k)).square()
            valid_count += int(valid.sum().item())
            for label, mask in masks.items():
                score = -diff2[..., mask].sum(-1) / size
                group_squares[label] += float(_center(score.double(), valid).square().sum().item())
            area = cross_area(q[..., :-1], k[..., :-1]).flatten(-2)
            mixed_squares += _center(area.double(), valid).square().sum((0, 1))

        for label, mask in masks.items():
            rms = math.sqrt(group_squares[label] / valid_count)
            module.feature_scale[mask] = 1.0 / math.sqrt(max(rms, score_rms_floor))
        mixed_rms = (mixed_squares / valid_count).sqrt()
        module.mixed_scale.copy_(mixed_rms.clamp_min(mixed_rms_floor).reciprocal().to(module.mixed_scale))

        biases = (module.source_bias[:, None] + module.spatial_bias[None, :]).flatten()
        combined_valid = torch.cat([r["valid"] for r in records])
        for mode in CAL_MODES:
            content = []
            for record in records:
                q, k = record["query_paths"], record["key_paths"]
                diff = module._features(q, mode) - module._features(k, mode)
                content.append(-diff.square().mean(-1) + module._mixed_score(q, k, mode))
            content_t = torch.cat(content)
            temp_mult = _match_temperature(content_t, biases, combined_valid, float(module.temperature), target_kl)
            module.mode_temperature[CAL_MODES.index(mode)] = temp_mult
        module.calibrated.fill_(True)
