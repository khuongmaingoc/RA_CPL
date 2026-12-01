"""Vận hành: CHỈ dùng ảnh radar VV/VH -> sản phẩm cho WebAtlas.

Đầu ra trong --out-dir:
  {name}_water_prob.tif   float32 0..1 (nodata = -1), có overviews (dùng được làm COG)
  {name}_water_mask.tif   uint8 {0,1}, 255 = nodata
  {name}_admin_stats.csv / .geojson   diện tích nước theo đơn vị hành chính (km²)
  {name}_water.geojson    (tuỳ chọn --vectorize) đa giác mặt nước EPSG:4326
  {name}_summary.json

python scripts/infer.py --checkpoint runs/ft_full_f1.0_s0/best.pt --s1 data/vn/S1_20241010_VV_VH_db.tif \
    --admin data/vn/gadm41_VNM_2.json --admin-name NAME_2 --admin-id GID_2 --out-dir out/yagi --vectorize

Lưu ý phạm vi: "water" = mặt nước tại thời điểm chụp. Các cột flood_* chỉ là ƯỚC LƯỢNG khi trừ nước
thường xuyên (JRC) hoặc nước trước lũ; chưa được kiểm định bằng nhãn biến động độc lập.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ra_cpl import geo  # noqa: E402
from ra_cpl.models import SegModel  # noqa: E402
from ra_cpl.utils import get_device, save_json  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--s1", required=True, help="GeoTIFF Sentinel-1 sigma0 2 băng (VV, VH)")
    ap.add_argument("--s1-scale", choices=["auto", "db", "linear"], default="auto")
    ap.add_argument("--bands", default="1,2", help="chỉ số băng VV,VH (1-based)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--name", default=None)
    ap.add_argument("--threshold", type=float, default=None)
    ap.add_argument("--tile", type=int, default=512)
    ap.add_argument("--overlap", type=int, default=64)
    ap.add_argument("--admin", default=None, help="ranh giới hành chính (gpkg/shp/geojson)")
    ap.add_argument("--admin-name", default="NAME_2")
    ap.add_argument("--admin-id", default=None)
    ap.add_argument("--permanent-water", default=None, help="JRC GSW occurrence (%%) để ước lượng nước ngập")
    ap.add_argument("--permanent-thr", type=float, default=50.0)
    ap.add_argument("--pre-event-s1", default=None, help="ảnh S1 trước lũ (cùng xử lý) để ước lượng nước mới")
    ap.add_argument("--vectorize", action="store_true")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    name = args.name or os.path.splitext(os.path.basename(args.s1))[0]
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    device = get_device(args.device)
    model = SegModel(ck["cfg"]["model"]).to(device)
    model.load_state_dict(ck["model"])
    thr = args.threshold if args.threshold is not None else ck.get("threshold", 0.5)
    bands = tuple(int(b) for b in args.bands.split(","))

    s1, profile = geo.read_s1(args.s1, args.s1_scale, bands)
    print(f"[infer] {args.s1}: {profile['width']}x{profile['height']} CRS={profile['crs']}")
    prob = geo.sliding_window_predict(model, s1, device, args.tile, args.overlap)
    valid = np.isfinite(prob)
    mask = (prob >= thr) & valid

    p = os.path.join(args.out_dir, name)
    geo.write_tif(f"{p}_water_prob.tif", np.where(valid, prob, -1), profile, "float32", -1)
    geo.write_tif(f"{p}_water_mask.tif", np.where(valid, mask, 255), profile, "uint8", 255)

    layers = {"water_km2": mask.astype(np.float32), "water_expected_km2": np.nan_to_num(prob)}
    if args.permanent_water:
        occ = geo.read_aligned(args.permanent_water, profile, resampling="nearest")
        perm = occ >= args.permanent_thr
        layers["flood_excl_permanent_km2"] = (mask & ~perm).astype(np.float32)
        layers["permanent_water_km2"] = (perm & valid).astype(np.float32)
    if args.pre_event_s1:
        pre, pprof = geo.read_s1(args.pre_event_s1, args.s1_scale, bands)
        if (pprof["width"], pprof["height"]) != (profile["width"], profile["height"]):
            raise ValueError("Ảnh trước lũ phải cùng lưới với ảnh sự kiện (hãy cùng xử lý/cắt bằng SNAP/GDAL).")
        pre_mask = geo.sliding_window_predict(model, pre, device, args.tile, args.overlap) >= thr
        layers["new_water_vs_pre_km2"] = (mask & ~pre_mask).astype(np.float32)
        geo.write_tif(f"{p}_new_water_vs_pre.tif", np.where(valid, mask & ~pre_mask, 255), profile, "uint8", 255)

    area = geo.pixel_area_km2(profile["transform"], profile["crs"], profile["height"])
    summary = {"scene": args.s1, "threshold": thr, "checkpoint": args.checkpoint,
               "valid_km2": float((area * valid).sum()),
               **{k: float((area * v * valid).sum()) for k, v in layers.items()}}
    if args.admin:
        gdf = geo.zonal_area(args.admin, args.admin_name, profile, layers, valid, args.admin_id)
        gdf.drop(columns="geometry").to_csv(f"{p}_admin_stats.csv", index=False, encoding="utf-8-sig")
        gdf.to_file(f"{p}_admin_stats.geojson", driver="GeoJSON")
        print(f"[infer] thống kê {len(gdf)} đơn vị hành chính -> {p}_admin_stats.csv")
    if args.vectorize:
        v = geo.vectorize(mask, profile)
        if v is not None:
            v.to_file(f"{p}_water.geojson", driver="GeoJSON")
    save_json(summary, f"{p}_summary.json")
    print(f"[infer] diện tích mặt nước = {summary['water_km2']:.2f} km² (vùng có dữ liệu {summary['valid_km2']:.1f} km²)")


if __name__ == "__main__":
    main()
