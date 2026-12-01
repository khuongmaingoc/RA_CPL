"""Cắt S1S2-Water (Zenodo 11278238, ~165 GB) thành 10.000–20.000 ô 256x256 dạng .npz.

Có thể chỉ tải một phần các cảnh (theo khu vực) rồi chạy script này. Mỗi cảnh nằm trong một thư mục;
tên file được dò bằng mẫu glob (MẶC ĐỊNH chỉ là phỏng đoán — kiểm tra lại tên file thật trong bản tải
về và chỉnh --s1-glob/--s2-glob/--mask-glob/--valid-glob nếu khác).

python scripts/prepare_s1s2water.py --root data/s1s2water --out data/s1s2water_tiles --max-tiles 15000 \
    --val-frac 0.1 --test-frac 0.1

Chia train/valid/test THEO CẢNH (không theo ô) để tránh rò rỉ không gian.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import re
import sys
from datetime import datetime

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import ra_cpl  # noqa: E402,F401  (cấu hình console UTF-8)


def find_one(folder, pattern):
    hits = sorted(glob.glob(os.path.join(folder, pattern)))
    return hits[0] if hits else None


def find_dates(folder):
    """Tìm ngày chụp S1/S2 từ JSON (STAC/metadata) hoặc từ tên file (YYYYMMDD)."""
    d = {}
    for jp in glob.glob(os.path.join(folder, "*.json")):
        try:
            with open(jp, encoding="utf-8") as f:
                j = json.load(f)
        except Exception:  # noqa: BLE001
            continue
        props = j.get("properties", j)
        dt = props.get("datetime") or props.get("date") or props.get("acquisition_date")
        key = "s1" if "s1" in os.path.basename(jp).lower() else ("s2" if "s2" in os.path.basename(jp).lower() else None)
        for k, v in props.items():  # các khoá dạng s1_date / s2_datetime
            kl = k.lower()
            if "date" in kl and ("s1" in kl or "s2" in kl):
                d["s1" if "s1" in kl else "s2"] = str(v)[:10]
        if key and dt:
            d.setdefault(key, str(dt)[:10])
    for f in os.listdir(folder):
        m = re.search(r"(20\d{6})", f)
        if m:
            for key in ("s1", "s2"):
                if key in f.lower():
                    d.setdefault(key, f"{m.group(1)[:4]}-{m.group(1)[4:6]}-{m.group(1)[6:]}")
    try:
        return abs((datetime.fromisoformat(d["s2"]) - datetime.fromisoformat(d["s1"])).days)
    except Exception:  # noqa: BLE001
        return None


def read_to_grid(path, ref, bands=None):
    import rasterio
    from rasterio.vrt import WarpedVRT
    with rasterio.open(path) as src:
        if (src.crs == ref.crs and src.transform == ref.transform and src.width == ref.width
                and src.height == ref.height):
            return src.read(bands).astype(np.float32)
        with WarpedVRT(src, crs=ref.crs, transform=ref.transform, width=ref.width, height=ref.height) as v:
            return v.read(bands).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--s1-glob", default="*s1*img*.tif")
    ap.add_argument("--s2-glob", default="*s2*img*.tif")
    ap.add_argument("--mask-glob", default="*s2*msk*.tif", help="mặt nạ nước (nhãn)")
    ap.add_argument("--valid-glob", default="*s2*valid*.tif", help="mặt nạ pixel hợp lệ/không mây (nếu có)")
    ap.add_argument("--s2-bands", default="1,2,3,4,5,6", help="chỉ số băng B2,B3,B4,B8,B11,B12 trong file S2")
    ap.add_argument("--s1-bands", default="1,2", help="chỉ số băng VV,VH trong file S1")
    ap.add_argument("--s1-scale", choices=["auto", "db", "linear"], default="auto")
    ap.add_argument("--water-values", default="1", help="giá trị nhãn là nước, ví dụ '1' hoặc '1,2'")
    ap.add_argument("--tile", type=int, default=256)
    ap.add_argument("--max-tiles", type=int, default=15000)
    ap.add_argument("--max-per-scene", type=int, default=400)
    ap.add_argument("--min-valid", type=float, default=0.8)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--test-frac", type=float, default=0.1)
    ap.add_argument("--scene-regex", default=None, help="chỉ lấy cảnh có tên khớp (lọc theo khu vực)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    import rasterio
    os.makedirs(os.path.join(args.out, "tiles"), exist_ok=True)
    rng = np.random.default_rng(args.seed)
    scenes = sorted({os.path.dirname(p) for p in glob.glob(os.path.join(args.root, "**", args.s1_glob),
                                                          recursive=True)})
    if args.scene_regex:
        scenes = [s for s in scenes if re.search(args.scene_regex, s)]
    if not scenes:
        sys.exit(f"Không tìm thấy cảnh nào với mẫu {args.s1_glob} trong {args.root}")
    order = rng.permutation(len(scenes))
    n_val, n_test = int(round(args.val_frac * len(scenes))), int(round(args.test_frac * len(scenes)))
    split_of = {}
    for r, i in enumerate(order):
        split_of[scenes[i]] = "valid" if r < n_val else ("test" if r < n_val + n_test else "train")
    water_vals = [int(v) for v in args.water_values.split(",")]
    s1b = [int(b) for b in args.s1_bands.split(",")]
    s2b = [int(b) for b in args.s2_bands.split(",")]
    per_scene = min(args.max_per_scene, max(1, args.max_tiles // len(scenes) + 1))

    rows, T = [], args.tile
    for si, folder in enumerate(scenes):
        f1, f2 = find_one(folder, args.s1_glob), find_one(folder, args.s2_glob)
        fm, fv = find_one(folder, args.mask_glob), find_one(folder, args.valid_glob)
        if not (f1 and f2):
            print(f"  bỏ qua {folder}: thiếu S1 hoặc S2")
            continue
        scene = os.path.basename(folder)
        with rasterio.open(f2) as ref:
            s2 = ref.read(s2b).astype(np.float32)
            s1 = read_to_grid(f1, ref, s1b)
            lab = read_to_grid(fm, ref, 1) if fm else None
            val = read_to_grid(fv, ref, 1) if fv else None
        if s2.max() > 2:
            s2 /= 10000.0
        med = np.nanmedian(s1[np.isfinite(s1) & (s1 != 0)]) if np.isfinite(s1).any() else -10
        if args.s1_scale == "linear" or (args.s1_scale == "auto" and 0 < med < 1.5):
            s1 = np.where(s1 > 0, 10 * np.log10(np.clip(s1, 1e-6, None)), np.nan)
        s1[s1 == 0] = np.nan
        label = np.full(s2.shape[1:], -1, np.int8)
        if lab is not None:
            label = np.where(np.isin(lab, water_vals), 1, 0).astype(np.int8)
            label[~np.isfinite(lab)] = -1
        quality = None
        if val is not None:  # quy ước: val > 0 là hợp lệ/không mây
            quality = (val > 0).astype(np.uint8) * 255
            label[val <= 0] = -1
        dt = find_dates(folder)
        H, W = label.shape
        cands = [(y, x) for y in range(0, H - T + 1, T) for x in range(0, W - T + 1, T)]
        rng.shuffle(cands)
        kept = 0
        for y, x in cands:
            if kept >= per_scene or len(rows) >= args.max_tiles:
                break
            sl = (slice(y, y + T), slice(x, x + T))
            v = np.isfinite(s1[:, sl[0], sl[1]]).all(0) & (s2[:, sl[0], sl[1]].sum(0) > 0)
            if v.mean() < args.min_valid:
                continue
            name = f"{scene}_{y}_{x}.npz"
            d = {"s1": s1[:, sl[0], sl[1]].astype(np.float16),
                 "s2": (np.nan_to_num(s2[:, sl[0], sl[1]]).clip(0, 6.5) * 10000).astype(np.uint16),
                 "label": label[sl]}
            if quality is not None:
                d["quality"] = quality[sl]
            np.savez_compressed(os.path.join(args.out, "tiles", name), **d)
            lt = label[sl]
            rows.append({"path": f"tiles/{name}", "scene": scene, "split": split_of[folder],
                         "dt_days": "" if dt is None else dt,
                         "water_frac": f"{(lt == 1).sum() / max(1, (lt >= 0).sum()):.4f}",
                         "valid_frac": f"{v.mean():.4f}"})
            kept += 1
        print(f"[{si + 1}/{len(scenes)}] {scene} ({split_of[folder]}): {kept} ô, Δt={dt}")
        if len(rows) >= args.max_tiles:
            break
    with open(os.path.join(args.out, "index.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Xong: {len(rows)} ô -> {os.path.join(args.out, 'index.csv')}")


if __name__ == "__main__":
    main()
