"""Sen1Floods11 (hand-labeled, v1.1) — https://github.com/cloudtostreet/Sen1Floods11

Cấu trúc mặc định (gsutil -m rsync -r gs://sen1floods11 data/sen1floods11):
  v1.1/data/flood_events/HandLabeled/S1Hand/{chip}_S1Hand.tif      2 băng VV, VH (dB)
  v1.1/data/flood_events/HandLabeled/S2Hand/{chip}_S2Hand.tif      13 băng L1C (B1..B12)
  v1.1/data/flood_events/HandLabeled/LabelHand/{chip}_LabelHand.tif  {-1, 0, 1}
  v1.1/splits/flood_handlabeled/flood_{train,valid,test,bolivia}_data.csv

Lưu ý phạm vi nhãn: 1 = MẶT NƯỚC tại thời điểm lũ (gồm cả sông/hồ thường xuyên),
không phải "nước ngập mới". JRCWaterHand có thể dùng để tách nước thường xuyên khi phân tích phụ.
"""
from __future__ import annotations

import csv
import glob
import json
import os
import warnings
from datetime import datetime

import numpy as np
from torch.utils.data import Dataset

from .common import make_rng, make_sample, subset_indices

# Thứ tự 13 băng S2Hand: B1,B2,B3,B4,B5,B6,B7,B8,B8A,B9,B10,B11,B12 -> lấy B2,B3,B4,B8,B11,B12
S2HAND_BANDS_1BASED = (2, 3, 4, 8, 12, 13)


def _event_of(chip: str) -> str:
    return chip.split("_")[0]


def _norm_name(s: str) -> str:
    return s.lower().replace("-", "").replace("_", "").replace(" ", "")


def _parse_date(v):
    try:
        return datetime.fromisoformat(str(v)[:10].replace("/", "-"))  # metadata dùng "2018/02/15"
    except Exception:
        return None


def load_dt_table(dt_csv: str | None, root: str) -> dict[str, float]:
    """Trả về {chip hoặc event chuẩn hoá: |Δt| ngày}."""
    table: dict[str, float] = {}
    if dt_csv:
        with open(dt_csv, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                key = row.get("chip") or row.get("event")
                table[_norm_name(key)] = abs(float(row["dt_days"]))
        return table
    # Thử tự đọc metadata geojson (tên khoá có thể khác giữa các phiên bản -> dò linh hoạt)
    for path in glob.glob(os.path.join(root, "**", "*etadata*.geojson"), recursive=True):
        try:
            with open(path, encoding="utf-8") as f:
                gj = json.load(f)
            for feat in gj.get("features", []):
                p = {k.lower(): v for k, v in feat.get("properties", {}).items()}
                k1 = next((k for k in p if "s1" in k and "date" in k), None)
                k2 = next((k for k in p if "s2" in k and "date" in k), None)
                ke = next((k for k in ("location", "event", "country", "name") if k in p), None)
                if not (k1 and k2 and ke):
                    continue
                d1, d2 = _parse_date(p[k1]), _parse_date(p[k2])
                if d1 and d2:
                    table[_norm_name(str(p[ke]))] = abs((d2 - d1).days)
        except Exception as e:  # noqa: BLE001
            warnings.warn(f"Không đọc được metadata {path}: {e}")
    return table


class Sen1Floods11(Dataset):
    def __init__(self, root, split, mode="seg", crop=None, train=False, label_fraction=1.0,
                 stratify_by_event=True, seed=0, data_dir=None, splits_dir=None, dt_csv=None,
                 default_dt_days=1.0, quality_source="heuristic", corruption=None):
        self.root = root
        self.data_dir = data_dir or os.path.join(root, "v1.1", "data", "flood_events", "HandLabeled")
        splits_dir = splits_dir or os.path.join(root, "v1.1", "splits", "flood_handlabeled")
        csv_path = os.path.join(splits_dir, f"flood_{split}_data.csv")
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"Không thấy file chia tập: {csv_path}")
        chips = []
        with open(csv_path, encoding="utf-8") as f:
            for row in csv.reader(f):
                if row and row[0].strip().endswith(".tif"):
                    chips.append(os.path.basename(row[0].strip()).replace("_S1Hand.tif", ""))
        events = [_event_of(c) for c in chips]
        keep = subset_indices(events, label_fraction, seed, stratify_by_event)
        self.chips = [chips[i] for i in keep]
        self.mode, self.crop, self.train = mode, crop, train
        self.quality_source, self.corruption = quality_source, corruption
        self.default_dt = default_dt_days
        self.dt_table = load_dt_table(dt_csv, root) if mode == "pretrain" else {}
        if mode == "pretrain" and not self.dt_table:
            warnings.warn("Sen1Floods11: không có thông tin Δt -> dùng default_dt_days cho mọi cặp. "
                          "Hãy cung cấp data.sen1floods11.dt_csv để dùng trọng số thời gian đúng nghĩa.")

    def __len__(self):
        return len(self.chips)

    def _dt(self, chip):
        return self.dt_table.get(_norm_name(chip), self.dt_table.get(_norm_name(_event_of(chip)), self.default_dt))

    def _read(self, chip):
        import rasterio  # import muộn: chỉ cần khi dùng dữ liệu thật

        with rasterio.open(os.path.join(self.data_dir, "S1Hand", f"{chip}_S1Hand.tif")) as src:
            s1 = src.read([1, 2]).astype(np.float32)
        with rasterio.open(os.path.join(self.data_dir, "LabelHand", f"{chip}_LabelHand.tif")) as src:
            label = src.read(1).astype(np.int64)
        refl = None
        if self.mode == "pretrain":
            with rasterio.open(os.path.join(self.data_dir, "S2Hand", f"{chip}_S2Hand.tif")) as src:
                refl = src.read(list(S2HAND_BANDS_1BASED)).astype(np.float32)
            if np.nanmax(refl) > 2.0:
                refl /= 10000.0
        return s1, refl, label

    def __getitem__(self, i):
        chip = self.chips[i]
        s1, refl, label = self._read(chip)
        corr_rng = self.corruption.rng_for(i) if self.corruption is not None else None
        return make_sample(
            s1, refl, label if self.mode == "seg" else None, None, self._dt(chip) if refl is not None else 0.0,
            {"event": _event_of(chip), "chip": chip}, mode=self.mode, crop=self.crop, train=self.train,
            rng=make_rng(self.train, i), corruption=self.corruption, corr_rng=corr_rng,
            quality_source=self.quality_source)
