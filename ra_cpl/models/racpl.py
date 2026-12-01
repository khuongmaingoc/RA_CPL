"""Mô hình tiền huấn luyện RA-CPL.

  s1_enc  : bộ mã hóa radar (online) — được giữ lại để tinh chỉnh
  s2_enc  : bộ mã hóa quang học (online), học bằng JEPA nội quang học
  s2_tgt  : EMA của s2_enc — sinh biểu diễn đích (stop-gradient)
  pred_x  : radar -> biểu diễn quang học (ô bị che + ô nhìn thấy)
  pred_o  : quang học bị che -> biểu diễn quang học (giữ nhánh đích có nghĩa)
  idx_head: dự đoán MNDWI trung bình theo ô (tín hiệu vật lý phụ trợ, không dùng nhãn)
"""
from __future__ import annotations

import copy

import torch
import torch.nn as nn

from ..data.common import S1_IN_CH, S2_IN_CH
from .encoder import Encoder
from .predictor import TransformerPredictor


class RACPL(nn.Module):
    def __init__(self, mcfg: dict):
        super().__init__()
        w, d = mcfg["widths"], mcfg["depths"]
        self.feat_idx = mcfg.get("feat_level", -1) % len(w)
        self.patch = 2 ** self.feat_idx
        C = w[self.feat_idx]
        self.C = C
        p = mcfg.get("predictor", {})
        self.s1_enc = Encoder(S1_IN_CH + 1, w, d)
        self.s2_enc = Encoder(S2_IN_CH + 1, w, d)
        self.s2_tgt = copy.deepcopy(self.s2_enc)
        for prm in self.s2_tgt.parameters():
            prm.requires_grad_(False)
        self.pred_x = TransformerPredictor(C, C, **p)
        self.pred_o = TransformerPredictor(C, C, **p)
        self.idx_head = nn.Conv2d(C, 1, 1)

    @torch.no_grad()
    def ema_update(self, m: float) -> None:
        for pt, po in zip(self.s2_tgt.parameters(), self.s2_enc.parameters()):
            pt.mul_(m).add_(po.detach(), alpha=1 - m)

    def train(self, mode: bool = True):
        super().train(mode)
        self.s2_tgt.eval()
        return self
