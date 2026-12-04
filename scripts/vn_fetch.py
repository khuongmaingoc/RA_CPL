"""Bước 2 (Việt Nam): tải ảnh S1/S2 đã xử lý sẵn, cắt theo vùng sự kiện, qua Sentinel Hub Process API (CDSE).

Cần OAuth client CDSE trong biến môi trường (KHÔNG ghi vào mã):
  PowerShell:  $env:CDSE_CLIENT_ID="..."; $env:CDSE_CLIENT_SECRET="..."

Đầu ra trong {root}/{event}/ (cùng lưới UTM 10 m, đã khớp toạ độ):
  s1/{s1_id}.tif           float32 2 băng VV, VH σ⁰ dB (NaN = không có dữ liệu)
  s2/S2_{date}.tif         uint16  băng DN×10000 + SCL ở băng cuối (0 = không dữ liệu), mô tả băng ghi trong file
  aux/jrc_occurrence.tif   uint8   tần suất có nước 1984–2021 (%), 255 = không dữ liệu (JRC GSW v1.4)
  aux/worldcover.tif       uint8   ESA WorldCover 2021 (để tách kết quả theo lúa, đô thị, rừng, ...)
  fetched.csv              danh sách ảnh đã tải

Mặc định chọn ảnh để vừa hạn mức 10.000 PU/tháng: MỌI ảnh S1 trong lũ, mỗi quỹ đạo dùng trong lũ thêm
--pre-per-orbit ảnh trước lũ (cùng quỹ đạo, gần đợt lũ nhất), và ảnh S2 của các cặp có |Δt| ≤ --s2-max-dt.

python scripts/vn_fetch.py --root data/vn --dry-run          # chỉ in danh sách và ước tính PU
python scripts/vn_fetch.py --root data/vn --budget-pu 8000
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ra_cpl import cdse  # noqa: E402
from ra_cpl.cdse import parse_time  # noqa: E402


def write(path, arr, g, dtype, nodata, descriptions=None):
    import rasterio
    prof = cdse.grid_profile(g, arr.shape[0], dtype, nodata)
    tmp = path + ".part"
    with rasterio.open(tmp, "w", **prof) as dst:
        dst.write(arr.astype(dtype))
        if descriptions:
            for i, d in enumerate(descriptions, 1):
                dst.set_band_description(i, d)
    os.replace(tmp, path)


def select(rows, args):
    flood = [r for r in rows if r["role"] == "flood"]
    if args.flood == "paired":
        flood = [r for r in flood if r["dt_days"] and abs(float(r["dt_days"])) <= args.s2_max_dt]
    orbits = {(r["orbit_dir"], r["rel_orbit"]) for r in flood}
    pre_by_orbit = defaultdict(list)
    for r in rows:
        if r["role"] == "pre" and (r["orbit_dir"], r["rel_orbit"]) in orbits:
            pre_by_orbit[(r["orbit_dir"], r["rel_orbit"])].append(r)
    pre = []
    for lst in pre_by_orbit.values():
        # gần đợt lũ nhất, ưu tiên ảnh có S2 gần (để đo báo động giả có tham chiếu)
        has_ref = [r for r in lst if r["dt_days"] and abs(float(r["dt_days"])) <= args.s2_max_dt]
        if args.pre_per_orbit > 0:
            pre += sorted(has_ref or lst, key=lambda r: r["s1_time"])[-args.pre_per_orbit:]
    s1 = sorted(pre + flood, key=lambda r: r["s1_time"])
    s2 = sorted({r["s2_date"] for r in s1 if r["dt_days"] and abs(float(r["dt_days"])) <= args.s2_max_dt})
    return s1, s2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/vn")
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--flood", choices=["all", "paired"], default="all",
                    help="all: mọi ảnh S1 trong lũ; paired: chỉ ảnh có S2 trong ±s2-max-dt")
    ap.add_argument("--pre-per-orbit", type=int, default=1)
    ap.add_argument("--s2-max-dt", type=float, default=3.0)
    ap.add_argument("--s2-bands", choices=["ref", "full"], default="ref",
                    help="ref: B03,B04,B08,B11 (đủ cho MNDWI); full: B02,B03,B04,B08,B11,B12")
    ap.add_argument("--no-aux", action="store_true", help="không lấy JRC / WorldCover")
    ap.add_argument("--budget-pu", type=float, default=9000.0)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    bands = cdse.S2_REF_BANDS if args.s2_bands == "ref" else cdse.S2_BANDS
    events = sorted(d for d in os.listdir(args.root) if os.path.exists(os.path.join(args.root, d, "pairs.csv")))
    if args.only:
        events = [e for e in events if e in args.only]
    if not events:
        sys.exit(f"Không thấy pairs.csv trong {args.root}. Chạy trước: python scripts/vn_search_pairs.py --out {args.root}")

    plan, total = [], 0.0
    for ev in events:
        d = os.path.join(args.root, ev)
        with open(os.path.join(d, "event.json"), encoding="utf-8") as f:
            meta = json.load(f)
        with open(os.path.join(d, "pairs.csv"), encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        g = meta["grid"]
        s1, s2 = select(rows, args)
        pu1, pu2 = cdse.estimate_pu(g, 2, s1_ortho=True), cdse.estimate_pu(g, len(bands) + 1)
        todo1 = [r for r in s1 if not os.path.exists(os.path.join(d, "s1", r["s1_id"] + ".tif"))]
        todo2 = [x for x in s2 if not os.path.exists(os.path.join(d, "s2", f"S2_{x}.tif"))]
        cost = len(todo1) * pu1 + len(todo2) * pu2
        total += cost
        print(f"{ev}: lưới EPSG:{g['epsg']} {g['width']}x{g['height']} px | S1 {len(s1)} ảnh "
              f"({sum(r['role'] == 'pre' for r in s1)} trước lũ), S2 {len(s2)} ngày | "
              f"còn phải tải {len(todo1)} S1 + {len(todo2)} S2 ≈ {cost:.0f} PU "
              f"(S1 {pu1:.0f} PU/ảnh, S2 {pu2:.0f} PU/ảnh)")
        for r in s1:
            print(f"    {r['role']:<5} {r['s1_id']:<26} S2={r['s2_date'] or '-'} Δt={r['dt_days'] or '-'}")
        plan.append((ev, d, g, meta, s1, s2, pu1, pu2))
    print(f"Tổng ước tính: {total:.0f} PU (hạn mức miễn phí 10.000 PU/tháng; --budget-pu {args.budget_pu:g})")
    if args.dry_run:
        return
    if total > args.budget_pu:
        sys.exit("Vượt --budget-pu. Giảm phạm vi (--only, --flood paired, --pre-per-orbit 0) hoặc tăng ngân sách.")

    sh = cdse.SentinelHub()
    for ev, d, g, meta, s1, s2, pu1, pu2 in plan:
        print(f"\n=== {ev}")
        for sub in ("s1", "s2", "aux"):
            os.makedirs(os.path.join(d, sub), exist_ok=True)
        log = []
        for r in s1:
            path = os.path.join(d, "s1", r["s1_id"] + ".tif")
            if not os.path.exists(path):
                print(f"  S1 {r['s1_id']} ...")
                u16 = cdse.fetch_grid(sh, g, cdse.s1_data(parse_time(r["s1_time"]), parse_time(r["s1_end"]),
                                                          r["orbit_dir"]), cdse.EVAL_S1, 2, np.uint16)
                db = cdse.decode_s1(u16)
                write(path, db, g, "float32", float("nan"), ["VV_dB", "VH_dB"])
                vf = np.isfinite(db[0]).mean()
                print(f"     phủ {vf:.0%} vùng, VV trung vị {np.nanmedian(db[0]) if vf else float('nan'):.1f} dB")
            log.append({"kind": "s1", "id": r["s1_id"], "role": r["role"], "path": os.path.relpath(path, d)})
        for day in s2:
            path = os.path.join(d, "s2", f"S2_{day}.tif")
            if not os.path.exists(path):
                print(f"  S2 {day} ...")
                arr = cdse.fetch_grid(sh, g, cdse.s2_data(day), cdse.eval_s2(bands), len(bands) + 1, np.uint16)
                write(path, arr, g, "uint16", 0, list(bands) + ["SCL"])
                scl = arr[-1]
                clear = np.isin(scl, cdse.SCL_CLEAR).mean()
                print(f"     phủ {(scl > 0).mean():.0%} vùng, quang mây (SCL) {clear:.0%}")
            log.append({"kind": "s2", "id": f"S2_{day}", "role": "", "path": os.path.relpath(path, d)})
        if not args.no_aux:
            urls = cdse.ancillary_urls(meta["bbox"])
            for name, nod, fill in (("jrc_occurrence", 255, 255), ("worldcover", 0, 0)):
                path = os.path.join(d, "aux", f"{name}.tif")
                if not os.path.exists(path):
                    print(f"  {name} <- {len(urls[name])} ô COG từ xa")
                    arr = cdse.warp_to_grid(urls[name], g, nod, fill)
                    write(path, arr[None], g, "uint8", fill, [name])
        with open(os.path.join(d, "fetched.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["kind", "id", "role", "path"])
            w.writeheader()
            w.writerows(log)
    print("\nXong. Tiếp theo: python scripts/vn_zeroshot.py --root", args.root, "--model full=runs/.../best.pt")


if __name__ == "__main__":
    main()
