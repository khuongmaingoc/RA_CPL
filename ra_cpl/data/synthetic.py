"""Dữ liệu tổng hợp radar–quang học để kiểm thử quy trình (KHÔNG dùng để báo cáo kết quả).

Mô phỏng: nước có tán xạ ngược thấp + nhiễu lốm đốm; quang học có MNDWI cao ở nước;
mây/bóng mây ngẫu nhiên; Δt lớn làm mặt nước quang học lệch so với nhãn radar;
các "sự kiện" kiểm tra có độ lệch radar khác (mô phỏng chuyển miền sang sự kiện lũ mới).
"""
from __future__ import annotations

import numpy as np
from torch.utils.data import Dataset

from .common import make_rng, make_sample, morph, smooth_noise, subset_indices
from .corruption import WATER_SPEC, inject_clouds

LAND_SPEC = np.array([0.06, 0.085, 0.075, 0.30, 0.22, 0.12], np.float32)


class SyntheticFlood(Dataset):
    def __init__(self, split="train", n=512, size=256, n_events=8, test_events=(6, 7), cloud_prob=0.4,
                 max_dt_days=12.0, mode="seg", crop=None, train=False, label_fraction=1.0, seed=0,
                 quality_source="heuristic", corruption=None):
        test_events = tuple(test_events)
        pool = list(test_events) if split == "test" else [e for e in range(n_events) if e not in test_events]
        self.split_seed = {"train": 0, "valid": 1, "test": 2}.get(split, 3)
        self.events = [pool[i % len(pool)] for i in range(n)]
        self.idx = subset_indices([str(e) for e in self.events], label_fraction, seed, True)
        self.size, self.cloud_prob, self.max_dt = size, cloud_prob, max_dt_days
        self.mode, self.crop, self.train = mode, crop, train
        self.quality_source, self.corruption = quality_source, corruption

    def __len__(self):
        return len(self.idx)

    def _generate(self, j):
        rng = np.random.default_rng(1_000_003 * self.split_seed + j)
        ev = self.events[j]
        erng = np.random.default_rng(777 + ev)
        vv_land, vh_land = erng.uniform(-11, -7), erng.uniform(-18, -14)
        vv_water, vh_water = erng.uniform(-22, -16), erng.uniform(-28, -22)
        looks = erng.uniform(3, 6)
        S = self.size
        f = smooth_noise(rng, S, S, int(rng.choice([16, 32, 64])))
        water = f > np.quantile(f, 1 - rng.uniform(0.05, 0.5))
        tex = smooth_noise(rng, S, S, 8)

        def to_db(mean_db, m):
            lin = 10 ** ((mean_db + 1.5 * tex) / 10) * rng.gamma(looks, 1 / looks, (S, S))
            return np.where(m, lin, 0)

        vv = to_db(vv_land, ~water) + to_db(vv_water, water)
        vh = to_db(vh_land, ~water) + to_db(vh_water, water)
        s1 = 10 * np.log10(np.stack([vv, vh]).clip(1e-6)).astype(np.float32)

        dt = float(min(self.max_dt, rng.exponential(2.5)))
        w_opt = water
        if dt > 3:
            r = int(dt / 2)
            w_opt = morph(water, r, "dilate" if rng.random() < 0.5 else "erode")
        refl = LAND_SPEC[:, None, None] * (1 + 0.15 * tex[None])
        refl[:, w_opt] = WATER_SPEC[:, None] * (1 + 0.05 * tex[None, w_opt])
        refl = refl.astype(np.float32)
        if rng.random() < self.cloud_prob:
            refl = inject_clouds(refl, rng)
        return s1, refl, water.astype(np.int64), dt, ev

    def __getitem__(self, i):
        j = self.idx[i]
        s1, refl, label, dt, ev = self._generate(j)
        corr_rng = self.corruption.rng_for(j) if self.corruption is not None else None
        return make_sample(
            s1, refl, label if self.mode == "seg" else None, None, dt,
            {"event": f"ev{ev}", "chip": f"syn{self.split_seed}_{j}"}, mode=self.mode, crop=self.crop,
            train=self.train, rng=make_rng(self.train, j), corruption=self.corruption, corr_rng=corr_rng,
            quality_source=self.quality_source)
