"""Làm hỏng cặp radar–quang học có kiểm soát (thí nghiệm bằng chứng cho đóng góp chính).

corrupted (bit mask): 1 = chèn mây/bóng mây, 2 = thay đổi mặt nước (lệch thời gian).
"""
from __future__ import annotations

import numpy as np

from .common import mndwi, morph, smooth_noise

CLOUD_SPEC = np.array([0.45, 0.45, 0.46, 0.50, 0.38, 0.28], np.float32)
WATER_SPEC = np.array([0.07, 0.06, 0.045, 0.03, 0.02, 0.012], np.float32)


def inject_clouds(refl, rng, cover=(0.2, 0.7), opacity=(0.6, 1.0)):
    _, H, W = refl.shape
    field = smooth_noise(rng, H, W, int(rng.choice([16, 32, 64])))
    cov = rng.uniform(*cover)
    thr = np.quantile(field, 1 - cov)
    c = np.clip((field - thr) / 0.5, 0, 1) * rng.uniform(*opacity)
    bright = rng.uniform(0.8, 1.3)
    out = refl * (1 - c) + c * (CLOUD_SPEC[:, None, None] * bright)
    # bóng mây: dịch mặt nạ mây và làm tối vùng không có mây
    dy, dx = rng.integers(-H // 8, H // 8 + 1), rng.integers(-W // 8, W // 8 + 1)
    sh = np.roll(np.roll(c, dy, 0), dx, 1) * (1 - c)
    out = out * (1 - 0.6 * sh)
    return out.astype(np.float32)


def temporal_change(refl, rng, radius=(4, 16)):
    """Mô phỏng mặt nước đã thay đổi giữa thời điểm chụp S1 và S2 (lũ lan rộng hoặc rút)."""
    _, H, W = refl.shape
    water = mndwi(refl) > 0.1
    r = int(rng.integers(radius[0], radius[1] + 1))
    if water.mean() < 0.01:  # không có nước: tạo một vùng nước mới xuất hiện
        f = smooth_noise(rng, H, W, 32)
        new = f > np.quantile(f, 1 - rng.uniform(0.1, 0.3))
    elif rng.random() < 0.5:
        new = morph(water, r, "dilate")
    else:
        new = morph(water, r, "erode")
    out = refl.copy()
    to_water = new & ~water
    to_land = water & ~new
    land = ~water
    land_spec = np.median(refl[:, land], axis=1) if land.any() else np.array(
        [0.06, 0.08, 0.07, 0.30, 0.22, 0.12], np.float32)
    w_spec = np.median(refl[:, water], axis=1) if water.sum() > 50 else WATER_SPEC
    out[:, to_water] = w_spec[:, None] * rng.uniform(0.9, 1.1, (1, int(to_water.sum())))
    out[:, to_land] = land_spec[:, None] * rng.uniform(0.85, 1.15, (1, int(to_land.sum())))
    return out.astype(np.float32)


class PairCorruption:
    def __init__(self, cloud_rate=0.0, cloud_cover=(0.2, 0.7), cloud_opacity=(0.6, 1.0),
                 mismatch_rate=0.0, mismatch_dt=(5.0, 15.0), mismatch_radius=(4, 16),
                 report_dt=True, seed=0):
        self.cloud_rate, self.cloud_cover, self.cloud_opacity = cloud_rate, tuple(cloud_cover), tuple(cloud_opacity)
        self.mismatch_rate, self.mismatch_dt = mismatch_rate, tuple(mismatch_dt)
        self.mismatch_radius, self.report_dt, self.seed = tuple(mismatch_radius), report_dt, seed

    def rng_for(self, idx: int) -> np.random.Generator:
        # cố định theo mẫu: một cặp "xấu" luôn xấu qua mọi epoch, như dữ liệu thật
        return np.random.default_rng(self.seed * 1_000_003 + idx)

    def __call__(self, refl, dt_days, rng):
        flag = 0
        if rng.random() < self.mismatch_rate:
            refl = temporal_change(refl, rng, self.mismatch_radius)
            new_dt = rng.uniform(*self.mismatch_dt)
            if self.report_dt:
                dt_days = new_dt
            flag |= 2
        if rng.random() < self.cloud_rate:
            refl = inject_clouds(refl, rng, self.cloud_cover, self.cloud_opacity)
            flag |= 1
        return refl, dt_days, flag
