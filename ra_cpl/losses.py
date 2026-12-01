from __future__ import annotations

import torch
import torch.nn.functional as F


def bce_dice_loss(logits, label, pos_weight=1.0, dice_weight=1.0, eps=1.0):
    """logits (B,1,H,W); label (B,H,W) với -1 = bỏ qua."""
    logits = logits[:, 0].float()
    valid = (label >= 0).float()
    tgt = label.clamp(min=0).float()
    pw = torch.tensor(pos_weight, device=logits.device)
    bce = F.binary_cross_entropy_with_logits(logits, tgt, pos_weight=pw, reduction="none")
    bce = (bce * valid).sum() / valid.sum().clamp_min(1)
    p = torch.sigmoid(logits) * valid
    inter = (p * tgt).sum((1, 2))
    denom = p.sum((1, 2)) + (tgt * valid).sum((1, 2))
    dice = 1 - (2 * inter + eps) / (denom + eps)
    has = (valid.sum((1, 2)) > 0).float()
    dice = (dice * has).sum() / has.sum().clamp_min(1)
    return bce + dice_weight * dice, {"bce": bce.item(), "dice": dice.item()}


def variance_loss(feat: torch.Tensor, gamma: float = 1.0) -> torch.Tensor:
    """VICReg-variance: độ lệch chuẩn mỗi kênh giữa các token >= gamma (chống sụp đổ)."""
    z = feat.float().permute(0, 2, 3, 1).reshape(-1, feat.shape[1])
    std = torch.sqrt(z.var(0) + 1e-4)
    return F.relu(gamma - std).mean()
