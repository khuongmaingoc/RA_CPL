"""Bộ mã hóa CNN nhỏ kiểu ResNet, xuất đặc trưng đa tỉ lệ (stride 1, 2, 4, 8, 16) cho U-Net.
Dùng GroupNorm (không có running stats) để an toàn với mục tiêu EMA và batch nhỏ."""
from __future__ import annotations

import torch.nn as nn


def norm(c: int) -> nn.GroupNorm:
    g = 8 if c % 8 == 0 else (4 if c % 4 == 0 else 1)
    return nn.GroupNorm(g, c)


class ResBlock(nn.Module):
    def __init__(self, cin, cout, stride=1):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(cin, cout, 3, stride, 1, bias=False), norm(cout), nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, 1, 1, bias=False), norm(cout))
        self.skip = (nn.Identity() if stride == 1 and cin == cout else
                     nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), norm(cout)))
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.body(x) + self.skip(x))


class Encoder(nn.Module):
    def __init__(self, in_ch, widths=(32, 64, 128, 256, 384), depths=(1, 2, 2, 2, 2)):
        super().__init__()
        self.widths = list(widths)
        self.stem = nn.Sequential(nn.Conv2d(in_ch, widths[0], 3, 1, 1, bias=False), norm(widths[0]),
                                  nn.ReLU(inplace=True))
        stages = []
        for i, (w, d) in enumerate(zip(widths, depths)):
            cin = widths[0] if i == 0 else widths[i - 1]
            blocks = [ResBlock(cin, w, 1 if i == 0 else 2)] + [ResBlock(w, w) for _ in range(d - 1)]
            stages.append(nn.Sequential(*blocks))
        self.stages = nn.ModuleList(stages)

    def forward(self, x):
        x = self.stem(x)
        feats = []
        for s in self.stages:
            x = s(x)
            feats.append(x)
        return feats
