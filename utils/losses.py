from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def visible_luminance(img_vi: torch.Tensor) -> torch.Tensor:
    weights = img_vi.new_tensor((0.299, 0.587, 0.114)).view(1, 3, 1, 1)
    return (img_vi * weights).sum(dim=1, keepdim=True).clamp(0.0, 1.0)


def charbonnier(prediction: torch.Tensor, target: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
    return torch.sqrt((prediction - target).pow(2) + eps * eps).mean()


class MaxSobelGradientLoss(nn.Module):
    """Maximum-gradient alignment loss using horizontal and vertical Sobel operators."""

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("weight_x", torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]).view(1, 1, 3, 3))
        self.register_buffer("weight_y", torch.tensor([[1.0, 2.0, 1.0], [0.0, 0.0, 0.0], [-1.0, -2.0, -1.0]]).view(1, 1, 3, 3))

    def _gradient(self, value: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            F.conv2d(value, self.weight_x, padding=1).abs(),
            F.conv2d(value, self.weight_y, padding=1).abs(),
        )

    def forward(self, fused_img: torch.Tensor, target_vi: torch.Tensor, img_ir: torch.Tensor) -> torch.Tensor:
        vi_x, vi_y = self._gradient(target_vi)
        ir_x, ir_y = self._gradient(img_ir)
        fu_x, fu_y = self._gradient(fused_img)
        return F.l1_loss(fu_x, torch.maximum(vi_x, ir_x)) + F.l1_loss(fu_y, torch.maximum(vi_y, ir_y))


class SignatureFusionLoss(nn.Module):
    """Unweighted three-term unsupervised fusion loss (Eq. 10)."""

    def __init__(self) -> None:
        super().__init__()
        self.sobel = MaxSobelGradientLoss()

    def forward(
        self,
        outputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        img_vi: torch.Tensor,
        img_ir: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        fused, re_vi, re_ir = outputs
        target_vi = visible_luminance(img_vi)
        loss_int = 0.5 * (charbonnier(fused, target_vi) + charbonnier(fused, img_ir))
        loss_rec = charbonnier(re_vi, target_vi) + charbonnier(re_ir, img_ir)
        loss_grad = self.sobel(fused, target_vi, img_ir)
        total = loss_int + loss_rec + loss_grad
        return total, {"intensity": loss_int, "reconstruction": loss_rec, "gradient": loss_grad, "total": total}
