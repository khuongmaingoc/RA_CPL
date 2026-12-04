"""Bước 1 (Việt Nam): tìm ảnh S1 GRD IW và S2 L2A trên CDSE, rồi ghép cặp S1–S2 trước và trong lũ.

Không cần tài khoản (dùng OData catalogue). Kết quả cho mỗi sự kiện, trong {out}/{event}/:
  pairs.csv     mỗi lần chụp S1 (pre/flood) + ảnh S2 gần nhất: Δt (ngày, có dấu = S2 − S1), mây của tile
  s2_dates.csv  mọi ngày có S2 trong khoảng tìm kiếm (để chọn lại thủ công nếu muốn)
  event.json    bbox, khung thời gian, lưới UTM 10 m

python scripts/vn_search_pairs.py --events configs/vietnam_events.yaml --out data/vn
python scripts/vn_search_pairs.py --only qb_2020_10 --max-dt 10 --max-cloud 95
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
from datetime import datetime, timedelta, timezone

import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ra_cpl import cdse  # noqa: E402
from ra_cpl.utils import save_json  # noqa: E402


def _d(s):
    return datetime.fromisoformat(s).replace(tzinfo=timezone.utc)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--events", default="configs/vietnam_events.yaml")
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--out", default="data/vn")
    ap.add_argument("--max-dt", type=float, default=10.0, help="|Δt| tối đa (ngày) khi ghép S2 cho mỗi ảnh S1")
    ap.add_argument("--max-cloud", type=float, default=95.0, help="mây tối đa của tile S2 (%%, mức tile)")
    args = ap.parse_args()

    with open(args.events, encoding="utf-8") as f:
        events = yaml.safe_load(f)["events"]
    for key, ev in events.items():
        if args.only and key not in args.only:
            continue
        print(f"\n=== {key}: {ev['name']}")
        out = os.path.join(args.out, key)
        os.makedirs(out, exist_ok=True)
        bbox = ev["bbox"]
        s1 = []
        for role in ("pre", "flood"):
            a, b = _d(ev[role][0]), _d(ev[role][1]) + timedelta(days=1)
            prods = cdse.odata_search("SENTINEL-1", bbox, a, b, name_contains=("_IW_GRDH_",))
            for g in cdse.group_s1(prods):
                g["role"] = role
                s1.append(g)
        lo = _d(min(ev["pre"][0], ev["flood"][0])) - timedelta(days=args.max_dt)
        hi = _d(max(ev["pre"][1], ev["flood"][1])) + timedelta(days=args.max_dt + 1)
        s2 = cdse.group_s2(cdse.odata_search("SENTINEL-2", bbox, lo, hi, name_contains=("MSIL2A",),
                                             max_cloud=args.max_cloud))
        print(f"  S1: {len(s1)} lần chụp | S2 L2A: {len(s2)} ngày (mây tile ≤ {args.max_cloud}%)")

        rows = []
        for g in s1:
            best = None
            for d in s2:
                dt = (d["time"] - g["start"]).total_seconds() / 86400
                if abs(dt) <= args.max_dt and (best is None or abs(dt) < abs(best[1])
                                               or (abs(dt) == abs(best[1]) and d["cloud_mean"] < best[0]["cloud_mean"])):
                    best = (d, dt)
            rows.append({
                "event": key, "role": g["role"], "s1_id": g["id"], "s1_time": g["start"].isoformat(),
                "s1_end": g["end"].isoformat(), "platform": g["platform"], "orbit_dir": g["orbit_dir"],
                "rel_orbit": g["rel_orbit"], "n_slices": len(g["products"]),
                "s2_date": best[0]["date"] if best else "", "dt_days": f"{best[1]:.2f}" if best else "",
                "s2_cloud_tile": f"{best[0]['cloud_mean']:.1f}" if best else "",
                "s2_tiles": " ".join(sorted(set(best[0]["tiles"]))) if best else ""})
        # Ảnh trước lũ cùng quỹ đạo tương đối với ảnh trong lũ: tốt nhất cho phát hiện biến động
        pre_orbits = {(r["orbit_dir"], r["rel_orbit"]) for r in rows if r["role"] == "pre"}
        for r in rows:
            r["pre_same_orbit"] = int(r["role"] == "flood" and (r["orbit_dir"], r["rel_orbit"]) in pre_orbits)

        with open(os.path.join(out, "pairs.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["event"])
            w.writeheader()
            w.writerows(rows)
        with open(os.path.join(out, "s2_dates.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["date", "time", "cloud_tile_mean", "tiles"])
            for d in s2:
                w.writerow([d["date"], d["time"].isoformat(), f"{d['cloud_mean']:.1f}", " ".join(sorted(set(d["tiles"])))])
        save_json({"key": key, **ev, "grid": cdse.make_grid(bbox)}, os.path.join(out, "event.json"))

        for r in rows:
            s2txt = f"S2 {r['s2_date']} Δt={float(r['dt_days']):+5.1f} ngày, mây tile {r['s2_cloud_tile']}%" \
                if r["s2_date"] else f"không có S2 trong ±{args.max_dt:g} ngày"
            print(f"  {r['role']:<5} {r['s1_id']:<26} {r['platform']} {r['orbit_dir'] or '':<10} "
                  f"quỹ đạo {r['rel_orbit']:<4}| {s2txt}")
        print(f"  -> {os.path.join(out, 'pairs.csv')}")


if __name__ == "__main__":
    main()
