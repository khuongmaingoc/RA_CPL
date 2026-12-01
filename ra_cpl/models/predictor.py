"""Bộ dự đoán Transformer trên lưới đặc trưng: ô bị che được thay bằng mask token,
mô hình phải suy ra biểu diễn đích (quang học) từ ngữ cảnh radar còn nhìn thấy."""
from __future__ import annotations

import math

import torch
import torch.nn as nn


def sincos_2d(h: int, w: int, dim: int, device) -> torch.Tensor:
    assert dim % 4 == 0
    y, x = torch.meshgrid(torch.arange(h, device=device, dtype=torch.float32),
                          torch.arange(w, device=device, dtype=torch.float32), indexing="ij")
    omega = 1.0 / (10000 ** (torch.arange(dim // 4, device=device, dtype=torch.float32) / (dim // 4)))
    out = []
    for p in (y, x):
        a = p.flatten()[:, None] * omega[None]
        out += [a.sin(), a.cos()]
    return torch.cat(out, 1)  # (h*w, dim)


class TransformerPredictor(nn.Module):
    def __init__(self, in_dim, out_dim, dim=256, depth=4, heads=8):
        super().__init__()
        self.dim = dim
        self.proj_in = nn.Linear(in_dim, dim)
        self.mask_token = nn.Parameter(torch.zeros(dim))
        layer = nn.TransformerEncoderLayer(dim, heads, dim * 4, dropout=0.0, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.blocks = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, out_dim)
        nn.init.normal_(self.mask_token, std=0.02)
        self.scale = 1.0 / math.sqrt(dim)

    def forward(self, feat: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        B, C, h, w = feat.shape
        tok = self.proj_in(feat.flatten(2).transpose(1, 2))           # (B, hw, dim)
        m = mask.flatten(1)[..., None]
        tok = torch.where(m, self.mask_token.to(tok.dtype).expand_as(tok), tok)
        tok = tok + sincos_2d(h, w, self.dim, feat.device).to(tok.dtype)[None]
        tok = self.head(self.norm(self.blocks(tok)))
        return tok.transpose(1, 2).reshape(B, -1, h, w)
