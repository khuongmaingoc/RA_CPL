"""Bộ giải mã U-Net + mô hình phân đoạn chỉ dùng radar (dùng khi tinh chỉnh và vận hành)."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..data.common import S1_IN_CH
from .encoder import Encoder, norm


class UpBlock(nn.Module):
    def __init__(self, cin, cskip, cout):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(cin + cskip, cout, 3, 1, 1, bias=False), norm(cout), nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, 1, 1, bias=False), norm(cout), nn.ReLU(inplace=True))

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([x, skip], 1))


class UNetDecoder(nn.Module):
    def __init__(self, enc_widths, dropout=0.1):
        super().__init__()
        w = list(enc_widths)
        dec = w[:-1][::-1]  # ví dụ [256, 128, 64, 32]
        ups, cin = [], w[-1]
        for skip_c, out_c in zip(w[:-1][::-1], dec):
            ups.append(UpBlock(cin, skip_c, out_c))
            cin = out_c
        self.ups = nn.ModuleList(ups)
        self.drop = nn.Dropout2d(dropout)
        self.head = nn.Conv2d(cin, 1, 1)

    def forward(self, feats):
        x = feats[-1]
        for up, skip in zip(self.ups, feats[:-1][::-1]):
            x = up(x, skip)
        return self.head(self.drop(x))


class SegModel(nn.Module):
    """Radar-only: đầu vào (B,3,H,W) = VV, VH, VV-VH đã chuẩn hoá. Kênh mask = 0 khi suy luận."""

    def __init__(self, mcfg: dict):
        super().__init__()
        self.encoder = Encoder(S1_IN_CH + 1, mcfg["widths"], mcfg["depths"])
        self.decoder = UNetDecoder(mcfg["widths"], mcfg.get("decoder_dropout", 0.1))
        self.stride = 2 ** (len(mcfg["widths"]) - 1)

    def forward(self, s1):
        H, W = s1.shape[-2:]
        ph, pw = (-H) % self.stride, (-W) % self.stride
        if ph or pw:
            s1 = F.pad(s1, (0, pw, 0, ph), mode="reflect")
        x = torch.cat([s1, torch.zeros_like(s1[:, :1])], 1)
        return self.decoder(self.encoder(x))[..., :H, :W]
