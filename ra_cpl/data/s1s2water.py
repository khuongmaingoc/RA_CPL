"""S1S2-Water (Zenodo 11278238) sau khi cắt ô bằng scripts/prepare_s1s2water.py.

Mỗi ô là một file .npz:
  s1      (2,H,W) float16  VV, VH dB
  s2      (6,H,W) uint16   B2,B3,B4,B8,B11,B12 x 10000
  label   (H,W)   int8     {-1,0,1}
  quality (H,W)   uint8    0..255 (tuỳ chọn: từ mặt nạ mây/valid của bộ dữ liệu)
index.csv: path, scene, split, dt_days, water_frac, valid_frac
"""
from __future__ import annotations

import csv
import os

import numpy as np
from torch.utils.data import Dataset

from .common import make_rng, make_sample, subset_indices


class S1S2WaterTiles(Dataset):
    def __init__(self, index_csv, splits=("train",), mode="seg", crop=None, train=False,
                 label_fraction=1.0, seed=0, quality_source="heuristic", corruption=None):
        base = os.path.dirname(os.path.abspath(index_csv))
        with open(index_csv, encoding="utf-8") as f:
            rows = [r for r in csv.DictReader(f) if r.get("split", "train") in splits]
        keep = subset_indices([r["scene"] for r in rows], label_fraction, seed, True)
        self.rows = [rows[i] for i in keep]
        for r in self.rows:
            if not os.path.isabs(r["path"]):
                r["path"] = os.path.join(base, r["path"])
        self.mode, self.crop, self.train = mode, crop, train
        self.quality_source, self.corruption = quality_source, corruption

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        z = np.load(r["path"])
        s1 = z["s1"].astype(np.float32)
        refl = z["s2"].astype(np.float32) / 10000.0 if self.mode == "pretrain" else None
        label = z["label"].astype(np.int64) if "label" in z else None
        q = z["quality"].astype(np.float32) / 255.0 if "quality" in z else None
        corr_rng = self.corruption.rng_for(i) if self.corruption is not None else None
        return make_sample(
            s1, refl, label if self.mode == "seg" else None, q, float(r.get("dt_days") or 0.0),
            {"event": r["scene"], "chip": os.path.basename(r["path"])}, mode=self.mode, crop=self.crop,
            train=self.train, rng=make_rng(self.train, i), corruption=self.corruption, corr_rng=corr_rng,
            quality_source=self.quality_source)
