"""Bước 3 (Việt Nam): đánh giá ZERO-SHOT, tức mô hình chỉ huấn luyện bằng dữ liệu toàn cầu và chưa từng thấy ảnh
Việt Nam. Suy luận chỉ dùng radar (VV/VH). S2 chỉ dùng để tạo tham chiếu đánh giá, không bao giờ là đầu vào.

Hai nhóm chỉ số:
A. CÓ THAM CHIẾU QUANG HỌC (chỉ ở pixel S2 quang mây theo SCL):
   - tham chiếu nước = MNDWI(B03, B11) > --mndwi-thr. Đây là nhãn yếu, không phải nhãn tay.
   - chỉ số chính tính trên vùng KHÔNG phải nước thường xuyên (JRC < --perm-thr, bỏ biển / thiếu dữ liệu JRC),
     để biển và sông lớn (rất dễ) không làm IoU đẹp giả tạo
   - recall_new_water: recall trên pixel tham chiếu là nước nhưng JRC < 50%, tức nước ngập trên đồng ruộng
   - tách theo lớp ESA WorldCover (đất canh tác/lúa, xây dựng, cây gỗ, ...) và theo |Δt| giữa S1 và S2
   - cặp có |Δt| > --max-dt được báo riêng: nước lũ rút nhanh nên tham chiếu không còn đáng tin
B. KHÔNG CẦN NHÃN (mọi cảnh, đo độ ổn định của bộ mã hoá radar):
   - perm_recall: tỉ lệ pixel nước thường xuyên (JRC ≥ 90%) được dự đoán là nước, nên gần 1 ở mọi cảnh
   - stable_land_water: tỉ lệ dự đoán nước trên đất ổn định (WorldCover xây dựng/cây gỗ, JRC = 0) ở ảnh TRƯỚC lũ
     (cận trên của báo động giả)
   - uncertain_frac: tỉ lệ pixel có 0,2 < p < 0,8; water_km2; new_water_km2 (so với ảnh trước lũ cùng quỹ đạo)

python scripts/vn_zeroshot.py --root data/vn --out out/vn_zeroshot --otsu \
    --model scratch=runs/main/ft_scratch_f1.0_s0/best.pt uniform=runs/main/ft_uniform_f1.0_s0/best.pt \
            full=runs/main/ft_full_f1.0_s0/best.pt --save-maps
Kiểm định bootstrap giữa hai phương pháp (theo ô 256×256):
python scripts/compare_runs.py --a out/vn_zeroshot/chips_uniform.csv --b out/vn_zeroshot/chips_full.csv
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
from ra_cpl import geo  # noqa: E402
from ra_cpl.cdse import SCL_CLEAR, WC_CLASSES  # noqa: E402
from ra_cpl.engine import numpy_otsu  # noqa: E402
from ra_cpl.metrics import _scores  # noqa: E402
from ra_cpl.utils import save_json  # noqa: E402

DT_BINS = [(0, 1), (1, 3), (3, 10), (10, 1e9)]


def counts(pred, ref, m):
    p, r = pred[m], ref[m]
    return np.array([(p & r).sum(), (p & ~r).sum(), (~p & r).sum(), (~p & ~r).sum()], np.int64)


def sc(c):
    s = _scores(*[int(x) for x in c])
    return {k: s[k] for k in ("iou_water", "f1", "precision", "recall", "kappa")}


def read_tif(path):
    import rasterio
    with rasterio.open(path) as src:
        return src.read(), src.profile.copy(), list(src.descriptions)


class Methods:
    def __init__(self, specs, otsu, device, tile, overlap):
        import torch
        from ra_cpl.models import SegModel
        from ra_cpl.utils import get_device
        self.device = get_device(device)
        self.models = {}
        for spec in specs:
            name, path = spec.split("=", 1)
            ck = torch.load(path, map_location="cpu", weights_only=False)
            m = SegModel(ck["cfg"]["model"]).to(self.device)
            m.load_state_dict(ck["model"])
            m.eval()
            self.models[name] = (m, float(ck.get("threshold", 0.5)))
        self.otsu, self.tile, self.overlap = otsu, tile, overlap
        self.names = list(self.models) + (["otsu_vv"] if otsu else [])

    def predict(self, name, s1):
        """Trả về (xác suất hoặc None, mặt nạ nước bool)."""
        if name == "otsu_vv":
            vv = s1[0]
            fin = np.isfinite(vv)
            thr = numpy_otsu(vv[fin].clip(-35, 5)) if fin.any() else -15.0
            return None, (vv < thr) & fin
        m, thr = self.models[name]
        prob = geo.sliding_window_predict(m, s1, self.device, self.tile, self.overlap)
        return prob, np.nan_to_num(prob, nan=0.0) >= thr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/vn")
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--model", nargs="*", default=[], help="tên=đường_dẫn/best.pt (nhiều mô hình)")
    ap.add_argument("--otsu", action="store_true", help="thêm baseline ngưỡng Otsu trên VV")
    ap.add_argument("--out", default="out/vn_zeroshot")
    ap.add_argument("--max-dt", type=float, default=3.0, help="|Δt| tối đa (ngày) để cặp được tính vào chỉ số chính")
    ap.add_argument("--min-clear", type=float, default=0.05, help="tỉ lệ pixel quang mây tối thiểu của cảnh")
    ap.add_argument("--mndwi-thr", type=float, default=0.0)
    ap.add_argument("--perm-thr", type=float, default=90.0)
    ap.add_argument("--chip", type=int, default=256)
    ap.add_argument("--save-maps", action="store_true")
    ap.add_argument("--tile", type=int, default=512)
    ap.add_argument("--overlap", type=int, default=64)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    if not args.model and not args.otsu:
        sys.exit("Cần ít nhất một --model tên=checkpoint hoặc --otsu")

    M = Methods(args.model, args.otsu, args.device, args.tile, args.overlap)
    os.makedirs(args.out, exist_ok=True)
    events = sorted(d for d in os.listdir(args.root) if os.path.isdir(os.path.join(args.root, d, "s1")))
    if args.only:
        events = [e for e in events if e in args.only]
    if not events:
        sys.exit(f"Không có ảnh trong {args.root}/*/s1. Chạy trước scripts/vn_fetch.py")

    scene_rows, strata_rows = [], []
    chips = defaultdict(list)
    pooled = defaultdict(lambda: np.zeros(4, np.int64))  # (method, event|ALL, zone) -> counts, chỉ cặp chính
    dt_pooled = defaultdict(lambda: np.zeros(4, np.int64))  # (method, dt_bin) -> counts vùng non_perm

    for ev in events:
        d = os.path.join(args.root, ev)
        with open(os.path.join(d, "pairs.csv"), encoding="utf-8") as f:
            pairs = {r["s1_id"]: r for r in csv.DictReader(f)}
        aux = {}
        for name in ("jrc_occurrence", "worldcover"):
            p = os.path.join(d, "aux", f"{name}.tif")
            if os.path.exists(p):
                aux[name] = read_tif(p)[0][0]
        jrc = aux.get("jrc_occurrence")
        wc = aux.get("worldcover")
        if jrc is not None:
            jrc_ok = jrc != 255
            perm = jrc_ok & (jrc >= args.perm_thr)
            not_perm = jrc_ok & (jrc < args.perm_thr)
            low_occ = jrc_ok & (jrc < 50)
        else:
            print(f"  [{ev}] thiếu aux/jrc_occurrence.tif -> không tách nước thường xuyên")
        scenes = sorted((r for r in pairs.values() if os.path.exists(os.path.join(d, "s1", r["s1_id"] + ".tif"))),
                        key=lambda r: (r["role"] != "pre", r["s1_time"]))
        pre_masks = {}  # (method, orbit) -> mask trước lũ
        print(f"\n=== {ev}: {len(scenes)} cảnh S1")
        for r in scenes:
            s1, prof, _ = read_tif(os.path.join(d, "s1", r["s1_id"] + ".tif"))
            s1 = s1.astype(np.float32)
            valid = np.isfinite(s1).all(0)
            px_km2 = abs(prof["transform"].a * prof["transform"].e) / 1e6
            orbit = (r["orbit_dir"], r["rel_orbit"])
            dt = float(r["dt_days"]) if r["dt_days"] else None
            ref = clear = None
            s2p = os.path.join(d, "s2", f"S2_{r['s2_date']}.tif") if r["s2_date"] else None
            if s2p and os.path.exists(s2p):
                s2, _, desc = read_tif(s2p)
                ix = {n: i for i, n in enumerate(desc)}
                g, sw = s2[ix["B03"]].astype(np.float32), s2[ix["B11"]].astype(np.float32)
                scl = s2[ix["SCL"]]
                clear = np.isin(scl, SCL_CLEAR) & (g > 0) & valid
                ref = (g - sw) / np.maximum(g + sw, 1.0) > args.mndwi_thr
            clear_frac = float(clear.sum() / max(1, valid.sum())) if clear is not None else 0.0
            has_ref = clear is not None and clear_frac >= args.min_clear
            primary = has_ref and dt is not None and abs(dt) <= args.max_dt

            for meth in M.names:
                prob, pred = M.predict(meth, s1)
                pred &= valid
                row = {"event": ev, "scene": r["s1_id"], "role": r["role"], "method": meth,
                       "orbit": f"{r['orbit_dir']}{r['rel_orbit']}", "s2_date": r["s2_date"],
                       "dt_days": r["dt_days"], "clear_frac": f"{clear_frac:.3f}", "primary": int(primary),
                       "water_km2": f"{pred.sum() * px_km2:.2f}", "valid_km2": f"{valid.sum() * px_km2:.1f}"}
                if prob is not None:
                    pv = prob[valid]
                    row["uncertain_frac"] = f"{((pv > 0.2) & (pv < 0.8)).mean():.4f}"
                if jrc is not None:
                    pm = perm & valid
                    row["perm_recall"] = f"{pred[pm].mean():.4f}" if pm.any() else ""
                if jrc is not None and wc is not None:
                    st = valid & (jrc == 0) & np.isin(wc, (10, 50))
                    row["stable_land_water"] = f"{pred[st].mean():.4f}" if st.any() else ""
                if r["role"] == "pre":
                    pre_masks.setdefault((meth, orbit), pred)
                elif (meth, orbit) in pre_masks:
                    row["new_water_km2"] = f"{(pred & ~pre_masks[(meth, orbit)]).sum() * px_km2:.2f}"

                if has_ref:
                    zones = {"all": clear}
                    if jrc is not None:
                        zones["non_perm"] = clear & not_perm
                    for z, zm in zones.items():
                        c = counts(pred, ref, zm)
                        for k, v in sc(c).items():
                            row[f"{z}_{k}"] = f"{v:.4f}"
                        row[f"{z}_n"] = int(zm.sum())
                        if primary:
                            pooled[(meth, ev, z)] += c
                            pooled[(meth, "ALL", z)] += c
                    if jrc is not None:
                        nw = clear & ref & low_occ
                        row["recall_new_water"] = f"{pred[nw].mean():.4f}" if nw.any() else ""
                        if primary:
                            pooled[(meth, ev, "new_water_hits")] += [int((pred & nw).sum()), 0, int((~pred & nw).sum()), 0]
                            pooled[(meth, "ALL", "new_water_hits")] += [int((pred & nw).sum()), 0, int((~pred & nw).sum()), 0]
                        zb = clear & not_perm
                        for lo, hi in DT_BINS:
                            if dt is not None and lo <= abs(dt) < hi:
                                dt_pooled[(meth, f"{lo}-{hi if hi < 1e8 else 'inf'}")] += counts(pred, ref, zb)
                    if wc is not None:
                        for code, cname in WC_CLASSES.items():
                            zm = clear & (wc == code)
                            if jrc is not None and code != 80:
                                zm &= not_perm
                            if zm.sum() < 100:
                                continue
                            c = counts(pred, ref, zm)
                            s = sc(c)
                            strata_rows.append({"event": ev, "scene": r["s1_id"], "method": meth, "primary": int(primary),
                                                "stratum": cname, "n": int(zm.sum()), "ref_water_frac": f"{ref[zm].mean():.4f}",
                                                **{k: f"{v:.4f}" for k, v in s.items()},
                                                "tp": c[0], "fp": c[1], "fn": c[2], "tn": c[3]})
                            if primary:
                                pooled[(meth, ev, f"wc_{cname}")] += c
                                pooled[(meth, "ALL", f"wc_{cname}")] += c
                    if primary and jrc is not None:
                        T = args.chip
                        zb = clear & not_perm
                        for y in range(0, zb.shape[0] - T + 1, T):
                            for x in range(0, zb.shape[1] - T + 1, T):
                                zm = zb[y:y + T, x:x + T]
                                if zm.sum() < 0.2 * T * T:
                                    continue
                                c = counts(pred[y:y + T, x:x + T], ref[y:y + T, x:x + T], zm)
                                chips[meth].append({"chip": f"{ev}/{r['s1_id']}/{y}_{x}", "event": ev,
                                                    "tp": c[0], "fp": c[1], "fn": c[2], "tn": c[3]})
                if args.save_maps:
                    md = os.path.join(args.out, "maps", ev)
                    os.makedirs(md, exist_ok=True)
                    if prob is not None:
                        geo.write_tif(os.path.join(md, f"{r['s1_id']}_{meth}_prob.tif"),
                                      np.where(valid, prob, -1), prof, "float32", -1)
                    geo.write_tif(os.path.join(md, f"{r['s1_id']}_{meth}_mask.tif"),
                                  np.where(valid, pred, 255), prof, "uint8", 255)
                scene_rows.append(row)
                msg = f"IoU(không thường xuyên)={row.get('non_perm_iou_water', row.get('all_iou_water', '-'))}" \
                    if has_ref else "không có tham chiếu S2"
                print(f"  {r['role']:<5} {r['s1_id']:<26} {meth:<10} Δt={r['dt_days'] or '-':>6} "
                      f"quang={clear_frac:.0%} | {msg} | nước {row['water_km2']} km² "
                      f"| perm_recall={row.get('perm_recall', '-')}")
            if args.save_maps and has_ref:
                md = os.path.join(args.out, "maps", ev)
                geo.write_tif(os.path.join(md, f"{r['s1_id']}_ref_s2.tif"),
                              np.where(clear, ref, 255), prof, "uint8", 255)

    # ------------------------------------------------------------------ ghi kết quả
    def dump(name, rows):
        if not rows:
            return
        keys = []
        for rr in rows:
            keys += [k for k in rr if k not in keys]
        with open(os.path.join(args.out, name), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)

    dump("scenes.csv", scene_rows)
    dump("strata.csv", strata_rows)
    for meth, rows in chips.items():
        dump(f"chips_{meth}.csv", rows)

    summary = {"settings": vars(args), "pooled_primary": {}, "dt_bins_non_perm": {}, "label_free": {}}
    for (meth, ev, z), c in sorted(pooled.items()):
        if z == "new_water_hits":
            summary["pooled_primary"].setdefault(meth, {}).setdefault(ev, {})["recall_new_water"] = \
                float(c[0] / max(1, c[0] + c[2]))
        else:
            summary["pooled_primary"].setdefault(meth, {}).setdefault(ev, {})[z] = {**sc(c), "n": int(c.sum())}
    for (meth, b), c in sorted(dt_pooled.items()):
        summary["dt_bins_non_perm"].setdefault(meth, {})[b] = {**sc(c), "n": int(c.sum())}
    for meth in M.names:
        rs = [r for r in scene_rows if r["method"] == meth]
        lf = {}
        for k in ("perm_recall", "uncertain_frac"):
            v = [float(r[k]) for r in rs if r.get(k)]
            lf[k] = float(np.mean(v)) if v else None
        v = [float(r["stable_land_water"]) for r in rs if r.get("stable_land_water") and r["role"] == "pre"]
        lf["stable_land_water_pre"] = float(np.mean(v)) if v else None
        summary["label_free"][meth] = lf
    save_json(summary, os.path.join(args.out, "summary.json"))

    lines = [f"# Đánh giá zero-shot tại Việt Nam\n",
             f"Tham chiếu: MNDWI(S2 L2A) > {args.mndwi_thr} trên pixel quang mây (SCL); cặp chính |Δt| ≤ {args.max_dt} ngày, "
             f"quang mây ≥ {args.min_clear:.0%}. Vùng chính = không phải nước thường xuyên (JRC < {args.perm_thr}%).\n",
             "## IoU nước (cộng dồn các cặp chính)\n",
             "| Phương pháp | Sự kiện | IoU (không thường xuyên) | F1 | Recall nước mới | IoU (toàn bộ) | IoU đất canh tác | IoU xây dựng | n pixel |",
             "|---|---|---|---|---|---|---|---|---|"]
    for meth, evs in summary["pooled_primary"].items():
        for ev, z in evs.items():
            g = lambda k, m="iou_water": f"{z[k][m]:.3f}" if k in z else "-"  # noqa: E731
            rn = f"{z['recall_new_water']:.3f}" if "recall_new_water" in z else "-"
            lines.append(f"| {meth} | {ev} | {g('non_perm')} | {g('non_perm', 'f1')} | {rn} | {g('all')} | "
                         f"{g('wc_dat_canh_tac')} | {g('wc_xay_dung')} | {z.get('non_perm', z.get('all', {})).get('n', 0)} |")
    lines += ["\n## IoU theo |Δt| giữa S1 và S2 tham chiếu (vùng không thường xuyên, mọi cặp có tham chiếu)\n",
              "| Phương pháp | " + " | ".join(f"{lo}–{hi if hi < 1e8 else '∞'} ngày" for lo, hi in DT_BINS) + " |",
              "|---|" + "---|" * len(DT_BINS)]
    for meth, bins in summary["dt_bins_non_perm"].items():
        cells = []
        for lo, hi in DT_BINS:
            b = bins.get(f"{lo}-{hi if hi < 1e8 else 'inf'}")
            cells.append(f"{b['iou_water']:.3f} (n={b['n']:,})" if b else "-")
        lines.append(f"| {meth} | " + " | ".join(cells) + " |")
    lines += ["\n## Chỉ số không cần nhãn (trung bình theo cảnh)\n",
              "| Phương pháp | perm_recall ↑ | đất ổn định bị gán nước (trước lũ) ↓ | tỉ lệ pixel bất định ↓ |", "|---|---|---|---|"]
    for meth, lf in summary["label_free"].items():
        f = lambda v: "-" if v is None else f"{v:.3f}"  # noqa: E731
        lines.append(f"| {meth} | {f(lf['perm_recall'])} | {f(lf['stable_land_water_pre'])} | {f(lf['uncertain_frac'])} |")
    with open(os.path.join(args.out, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))
    print(f"\n-> {args.out}/scenes.csv, strata.csv, chips_*.csv, summary.json, summary.md")


if __name__ == "__main__":
    main()
