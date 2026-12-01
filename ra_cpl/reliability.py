r"""Trọng số độ tin cậy của cặp radar–quang học (đóng góp chính của RA-CPL).

Với pixel x của cặp i (Δt_i = |t_S2 - t_S1| ngày, q_i(x) = độ trong của quang học):

    w_q(x)  = q(x)^α                                   (chất lượng: mây, bóng mây, nodata)
    w_t(x)  = exp(-Δt/τ_g) · [1 - b(x)·(1 - exp(-Δt/τ_b))]
              b(x) = gradient hình thái của bản đồ nước mềm từ MNDWI (vùng biên nước/đất,
              nơi mặt nước dễ thay đổi nhất khi lũ lên/rút)
    w(x)    = w_q(x) · w_t(x) · v_S2(x)

Trọng số ô (token) = trung bình w(x) trong ô p×p. Các chế độ để so sánh/ablation:
    uniform        : w = v_S2 (học ngang nhau từ mọi cặp, chỉ bỏ nodata)
    quality        : chỉ w_q
    temporal       : chỉ w_t
    full           : w_q · w_t                         <- RA-CPL
    hard           : lọc cứng cả cặp (cloud_frac > ngưỡng hoặc Δt > ngưỡng -> bỏ)
    adaptive       : chỉ dựa mất mát (small-loss, kiểu học với tương ứng nhiễu), không dùng vật lý
    full_adaptive  : full · adaptive
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .data.common import mndwi

MODES = ("uniform", "quality", "temporal", "full", "hard", "adaptive", "full_adaptive")


class ReliabilityWeighter:
    def __init__(self, mode="full", alpha=1.0, q_min=0.0, tau_global_days=10.0, tau_boundary_days=2.0,
                 boundary_radius=4, hard_cloud_frac=0.2, hard_dt_days=3.0, adaptive_beta=2.0,
                 adaptive_warmup_epochs=10, normalize="weight"):
        if mode not in MODES:
            raise ValueError(f"mode phải thuộc {MODES}")
        self.mode, self.alpha, self.q_min = mode, alpha, q_min
        self.tau_g, self.tau_b, self.r = tau_global_days, tau_boundary_days, boundary_radius
        self.hard_cloud, self.hard_dt = hard_cloud_frac, hard_dt_days
        self.beta, self.adaptive_warmup, self.normalize = adaptive_beta, adaptive_warmup_epochs, normalize

    use_quality = property(lambda s: s.mode in ("quality", "full", "full_adaptive"))
    use_temporal = property(lambda s: s.mode in ("temporal", "full", "full_adaptive"))
    use_adaptive = property(lambda s: s.mode in ("adaptive", "full_adaptive"))

    def boundary(self, refl: torch.Tensor) -> torch.Tensor:
        s = torch.sigmoid(mndwi(refl) / 0.1)[:, None]
        k = 2 * self.r + 1
        mx = F.max_pool2d(s, k, 1, self.r)
        mn = -F.max_pool2d(-s, k, 1, self.r)
        return (mx - mn).clamp(0, 1)[:, 0]

    @torch.no_grad()
    def pixel_weights(self, q, dt, refl, s2_valid):
        """q, s2_valid: (B,H,W); dt: (B,); refl: (B,6,H,W) -> w (B,H,W) và thành phần để ghi log."""
        v = s2_valid.float()
        w = v.clone()
        parts = {}
        if self.mode == "hard":
            clear = ((q > 0.5).float() * v).sum((1, 2)) / v.sum((1, 2)).clamp_min(1)
            gate = ((1 - clear) <= self.hard_cloud) & (dt <= self.hard_dt)
            parts["gate"] = gate.float().mean()
            return w * gate[:, None, None].float(), parts
        if self.use_quality:
            qq = q.clamp(0, 1)
            if self.q_min > 0:
                qq = torch.where(qq < self.q_min, torch.zeros_like(qq), qq)
            wq = qq.pow(self.alpha)
            parts["w_q"] = (wq * v).sum() / v.sum().clamp_min(1)
            w = w * wq
        if self.use_temporal:
            d = dt.abs()[:, None, None]
            wt = torch.exp(-d / self.tau_g).expand_as(w)
            if self.tau_b and self.tau_b > 0:
                b = self.boundary(refl)
                wt = wt * (1 - b * (1 - torch.exp(-d / self.tau_b)))
            parts["w_t"] = (wt * v).sum() / v.sum().clamp_min(1)
            w = w * wt
        return w, parts

    def token_weights(self, w_pix: torch.Tensor, patch: int) -> torch.Tensor:
        return F.avg_pool2d(w_pix[:, None], patch)[:, 0]

    @torch.no_grad()
    def adaptive(self, loss_tok: torch.Tensor, role: torch.Tensor, epoch: int) -> torch.Tensor:
        if not self.use_adaptive or epoch < self.adaptive_warmup:
            return torch.ones_like(loss_tok)
        med = loss_tok[role > 0].median().clamp_min(1e-6)
        wa = torch.exp(-loss_tok / (self.beta * med))
        return wa / wa[role > 0].mean().clamp_min(1e-6)

    def reduce(self, loss_tok, w_tok, role):
        num = (loss_tok * w_tok * role).sum()
        if self.normalize == "count":
            return num / role.sum().clamp_min(1)
        return num / (w_tok * role).sum().clamp_min(1e-6)
