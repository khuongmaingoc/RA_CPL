"""Cắt S1S2-Water (đã tải bằng scripts/download_s1s2water.py) thành ô 256x256 dạng .npz.

Định dạng thật của mỗi cảnh {id}/ (đã kiểm tra trên Zenodo 11278238 v1.0.1):
  sentinel12_s1_{id}_img.tif    2 băng VV, VH. README gốc ghi "int16, dB x 100" nhưng file thật (v1.0.1)
                                là uint16, lưới 29 m, nước tối hơn đất ~76 DN -> dB ≈ DN/10 - 40 (suy ra
                                thực nghiệm, xem --s1-encoding). 0 = không có dữ liệu.
  sentinel12_s2_{id}_img.tif    6 băng uint16 = B2,B3,B4,B8,B11,B12 x 10000, lưới 10 m
  sentinel12_s{1,2}_{id}_msk.tif    mặt nạ nước 0/1 theo ngày chụp S1 / S2
  sentinel12_s{1,2}_{id}_valid.tif  pixel hợp lệ 0/1
  sentinel12_{id}_meta.json     STAC: properties.split (train/val/test), date_s1, date_s2, landcover

Mặc định (--grid s1) mọi lớp đưa về lưới S1 gốc 29 m: S2 lấy trung bình, s2_valid lấy min (chỉ hợp lệ
khi mọi pixel 10 m hợp lệ), s2_msk lấy mode. --grid s2: nội suy S1 song tuyến lên 10 m (không thêm
thông tin radar). Nhãn huấn luyện radar = s1_msk.
Mỗi ô ghi thêm label_s2 và tỉ lệ bất đồng s1_msk ≠ s2_msk: thước đo THẬT của việc cặp không khớp
(dùng để kiểm chứng trọng số độ tin cậy).

python scripts/prepare_s1s2water.py --root data/s1s2water --out data/s1s2water_tiles --max-tiles 15000
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import sys
from datetime import datetime

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import ra_cpl  # noqa: E402,F401  (console UTF-8)

SPLIT_MAP = {"train": "train", "val": "valid", "valid": "valid", "test": "test"}


def scene_files(folder):
    sid = os.path.basename(os.path.normpath(folder))
    f = {k: os.path.join(folder, f"sentinel12_{k.split('_')[0]}_{sid}_{k.split('_')[1]}.tif")
         for k in ("s1_img", "s2_img", "s1_msk", "s2_msk", "s1_valid", "s2_valid")}
    f["meta"] = os.path.join(folder, f"sentinel12_{sid}_meta.json")
    return sid, f


def read_meta(path):
    if not os.path.exists(path):
        return {}, None
    with open(path, encoding="utf-8") as fh:
        p = json.load(fh).get("properties", {})
    try:
        dt = abs((datetime.strptime(p["date_s2"], "%Y%m%d") - datetime.strptime(p["date_s1"], "%Y%m%d")).days)
    except Exception:  # noqa: BLE001
        dt = None
    return p, dt


def s1_affine(src, enc):
    """Trả về (a, b) để dB = a*DN + b."""
    if enc != "auto":
        a, b = (float(x) for x in enc.split(","))
        return a, b
    if src.dtypes[0].startswith("int"):  # int16 dB×100 (đúng như README gốc)
        return 0.01, 0.0
    return 0.1, -40.0  # uint16 của bản phát hành v1.0.1 (suy ra thực nghiệm)


def tile_frac(a, T):
    H, W = (a.shape[0] // T) * T, (a.shape[1] // T) * T
    return a[:H, :W].reshape(H // T, T, W // T, T).mean((1, 3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--scenes", nargs="*", default=None, help="chỉ xử lý các mã cảnh này")
    ap.add_argument("--tile", type=int, default=256)
    ap.add_argument("--max-tiles", type=int, default=15000)
    ap.add_argument("--max-per-scene", type=int, default=None, help="mặc định = max-tiles / số cảnh")
    ap.add_argument("--min-valid", type=float, default=0.9)
    ap.add_argument("--water-tile-frac", type=float, default=0.5,
                    help="tỉ lệ ô có nước (>=1%% pixel nước) trong mỗi cảnh, tránh toàn ô khô")
    ap.add_argument("--grid", choices=["s1", "s2"], default="s1", help="lưới tham chiếu khi cắt ô")
    ap.add_argument("--s1-encoding", default="auto",
                    help="auto | 'a,b' với dB = a*DN + b (ví dụ 0.1,-40 cho uint16; 0.01,0 cho int16 dB×100)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    import rasterio
    from rasterio.enums import Resampling
    from rasterio.vrt import WarpedVRT
    from rasterio.windows import Window

    T = args.tile
    rng = np.random.default_rng(args.seed)
    folders = sorted(os.path.dirname(p) for p in glob.glob(os.path.join(args.root, "*", "sentinel12_s2_*_img.tif")))
    if args.scenes:
        folders = [f for f in folders if os.path.basename(f) in set(args.scenes)]
    ready = []
    for fo in folders:
        sid, f = scene_files(fo)
        miss = [k for k in ("s1_img", "s2_img", "s1_msk", "s1_valid", "s2_valid") if not os.path.exists(f[k])]
        if miss:
            print(f"  bỏ qua cảnh {sid}: thiếu {miss} (tải chưa xong?)")
        else:
            ready.append((sid, f))
    if not ready:
        sys.exit(f"Không có cảnh hoàn chỉnh trong {args.root}. Hãy tải trước: "
                 f"python scripts/download_s1s2water.py --out {args.root}")
    per_scene = args.max_per_scene or int(np.ceil(args.max_tiles / len(ready)))
    os.makedirs(os.path.join(args.out, "tiles"), exist_ok=True)
    print(f"{len(ready)} cảnh, tối đa {per_scene} ô/cảnh, tổng tối đa {args.max_tiles} ô")

    rows = []
    for si, (sid, f) in enumerate(ready):
        props, dt = read_meta(f["meta"])
        split = SPLIT_MAP.get(str(props.get("split", "train")).lower(), "train")
        ref = f["s1_img"] if args.grid == "s1" else f["s2_img"]
        with rasterio.open(ref) as r:
            grid = dict(crs=r.crs, transform=r.transform, width=r.width, height=r.height)
        with rasterio.open(f["s1_img"]) as r:
            a_s1, b_s1 = s1_affine(r, args.s1_encoding)
        up = args.grid == "s2"  # S1 -> 10 m: song tuyến; S2 -> 29 m: trung bình

        def vrt(path, resampling, **kw):
            src = rasterio.open(path)
            return src, WarpedVRT(src, resampling=resampling, **grid, **kw)

        def on_grid(path, resampling):
            src, v = vrt(path, resampling)
            with src, v:
                return v.read(1)

        s1v = on_grid(f["s1_valid"], Resampling.nearest if up else Resampling.min) > 0
        s2v = on_grid(f["s2_valid"], Resampling.nearest if up else Resampling.min) > 0
        m1 = on_grid(f["s1_msk"], Resampling.nearest if not up else Resampling.mode) > 0
        m2 = on_grid(f["s2_msk"], Resampling.mode) > 0 if os.path.exists(f["s2_msk"]) else None
        vfrac = tile_frac((s1v & s2v).astype(np.float32), T)
        wfrac = tile_frac(m1.astype(np.float32), T)
        ok = np.argwhere(vfrac >= args.min_valid)
        wet = [tuple(x) for x in ok if wfrac[tuple(x)] >= 0.01]
        dry = [tuple(x) for x in ok if wfrac[tuple(x)] < 0.01]
        rng.shuffle(wet)
        rng.shuffle(dry)
        n_wet = min(len(wet), int(round(args.water_tile_frac * per_scene)))
        pick = wet[:n_wet] + dry[:per_scene - n_wet]
        if len(pick) < per_scene:
            pick += wet[n_wet:n_wet + per_scene - len(pick)]
        pick = pick[:max(0, args.max_tiles - len(rows))]

        s1src, s1vrt = vrt(f["s1_img"], Resampling.bilinear if up else Resampling.nearest, src_nodata=0, nodata=0)
        s2src, s2vrt = vrt(f["s2_img"], Resampling.nearest if up else Resampling.average, src_nodata=0, nodata=0)
        db_stats = {0: [], 1: []}
        with s1src, s1vrt, s2src, s2vrt:
            for (ty, tx) in pick:
                y, x = ty * T, tx * T
                win = Window(x, y, T, T)
                raw = s1vrt.read(window=win).astype(np.float32)
                v1 = s1v[y:y + T, x:x + T] & (raw != 0).all(0)
                s1 = raw * a_s1 + b_s1
                s1[:, ~v1] = np.nan
                s2a = s2vrt.read(window=win)
                v2 = s2v[y:y + T, x:x + T]
                lab = m1[y:y + T, x:x + T].astype(np.int8)
                lab[~v1] = -1
                for c in (0, 1):
                    if (lab == c).any():
                        db_stats[c].append(np.median(s1[0][lab == c]))
                d = {"s1": s1.astype(np.float16), "s2": np.where(v2[None], s2a, 0).astype(np.uint16),
                     "label": lab, "quality": (v2 * 255).astype(np.uint8)}
                dis = ""
                if m2 is not None:
                    l2 = m2[y:y + T, x:x + T].astype(np.int8)
                    l2[~v2] = -1
                    d["label_s2"] = l2
                    both = v1 & v2
                    dis = f"{(m1[y:y + T, x:x + T] != m2[y:y + T, x:x + T])[both].mean():.4f}" if both.any() else ""
                name = f"{sid}_{y}_{x}.npz"
                np.savez_compressed(os.path.join(args.out, "tiles", name), **d)
                rows.append({"path": f"tiles/{name}", "scene": sid, "split": split,
                             "dt_days": "" if dt is None else dt,
                             "water_frac": f"{(lab == 1).sum() / max(1, (lab >= 0).sum()):.4f}",
                             "valid_frac": f"{(v1 & v2).mean():.4f}", "s1s2_disagree": dis,
                             "landcover": props.get("landcover", "")})
        med = {c: (f"{np.median(v):.1f}" if v else "-") for c, v in db_stats.items()}
        print(f"    VV trung vị (dB): đất {med[0]}, nước {med[1]}  (kỳ vọng ~ -8..-14 / -18..-25)")
        print(f"[{si + 1}/{len(ready)}] cảnh {sid} ({split}, Δt={dt}): {len(pick)} ô "
              f"({min(n_wet, len(pick))} có nước) | tổng {len(rows)}")
        if len(rows) >= args.max_tiles:
            break
    with open(os.path.join(args.out, "index.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    from collections import Counter
    print(f"Xong: {len(rows)} ô {dict(Counter(r['split'] for r in rows))} -> {os.path.join(args.out, 'index.csv')}")


if __name__ == "__main__":
    main()
