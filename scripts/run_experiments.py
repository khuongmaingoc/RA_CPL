"""Chạy toàn bộ lưới thí nghiệm và tổng hợp bảng kết quả (trung bình ± độ lệch chuẩn qua các seed).

Phương pháp so sánh:
  scratch        : U-Net radar huấn luyện từ đầu (không tiền huấn luyện)
  uniform        : dự đoán liên phương thức, học ngang nhau từ mọi cặp
  hard           : lọc cứng cặp xấu (ngưỡng mây/Δt)
  adaptive       : trọng số theo mất mát (không dùng thông tin vật lý)
  quality        : chỉ trọng số chất lượng
  temporal       : chỉ trọng số thời gian
  full (RA-CPL)  : chất lượng × thời gian
  full_adaptive  : RA-CPL + small-loss

python scripts/run_experiments.py --config configs/default.yaml --root runs/main
python scripts/run_experiments.py --config configs/synthetic_smoke.yaml --root runs/smoke --modes uniform full --fractions 0.25 1.0 --seeds 0
python scripts/run_experiments.py --summarize-only --root runs/main
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def run(cmd):
    print(">>", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def summarize(root):
    table = defaultdict(list)
    splits = set()
    for mp in glob.glob(os.path.join(root, "ft_*", "metrics.json")):
        name = os.path.basename(os.path.dirname(mp))      # ft_{method}_f{frac}_s{seed}
        method, frac = name[3:].rsplit("_f", 1)[0], name.rsplit("_f", 1)[1].split("_s")[0]
        with open(mp, encoding="utf-8") as f:
            m = json.load(f)
        for sp, v in m.items():
            if isinstance(v, dict) and "iou_water" in v:
                splits.add(sp)
                table[(method, float(frac), sp)].append((v["iou_water"], v["f1"], v["ece"]))
    if not table:
        print("Chưa có kết quả.")
        return
    lines = ["| Phương pháp | % nhãn | " + " | ".join(f"IoU {s}" for s in sorted(splits)) + " |",
             "|---|---|" + "---|" * len(splits)]
    keys = sorted({(k[0], k[1]) for k in table})
    for method, frac in keys:
        cells = []
        for sp in sorted(splits):
            vals = np.array([x[0] for x in table.get((method, frac, sp), [])])
            cells.append(f"{vals.mean():.4f} ± {vals.std():.4f} (n={len(vals)})" if len(vals) else "-")
        lines.append(f"| {method} | {int(frac * 100)}% | " + " | ".join(cells) + " |")
    md = "\n".join(lines)
    print(md)
    with open(os.path.join(root, "results.md"), "w", encoding="utf-8") as f:
        f.write(md + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--root", default="runs/main")
    ap.add_argument("--modes", nargs="+", default=["uniform", "hard", "adaptive", "quality", "temporal", "full",
                                                   "full_adaptive"])
    ap.add_argument("--fractions", nargs="+", type=float, default=[0.1, 0.25, 1.0])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--no-scratch", action="store_true")
    ap.add_argument("--extra", nargs="*", default=[], help="ghi đè cấu hình chung, ví dụ pretrain.epochs=50")
    ap.add_argument("--summarize-only", action="store_true")
    args = ap.parse_args()
    if args.summarize_only:
        return summarize(args.root)
    os.makedirs(args.root, exist_ok=True)
    py = sys.executable
    methods = ([] if args.no_scratch else ["scratch"]) + args.modes
    for method in methods:
        enc = None
        if method != "scratch":
            pdir = os.path.join(args.root, f"pretrain_{method}")
            enc = os.path.join(pdir, "racpl_full.pt")
            if not os.path.exists(enc):
                run([py, os.path.join(HERE, "pretrain.py"), "--config", args.config, "--out", pdir,
                     "--dump-pair-stats", "--set", f"pretrain.reliability.mode={method}", *args.extra])
        for frac in args.fractions:
            for seed in args.seeds:
                out = os.path.join(args.root, f"ft_{method}_f{frac}_s{seed}")
                if os.path.exists(os.path.join(out, "metrics.json")):
                    continue
                cmd = [py, os.path.join(HERE, "finetune.py"), "--config", args.config, "--out", out,
                       "--seed", str(seed), "--set", f"finetune.label_fraction={frac}", *args.extra]
                if enc:
                    cmd += ["--pretrained", enc]
                run(cmd)
    summarize(args.root)


if __name__ == "__main__":
    main()
