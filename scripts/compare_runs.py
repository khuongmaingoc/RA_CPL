"""Kiểm định bootstrap ghép cặp theo ô ảnh: IoU tổng hợp của B so với A (cùng tập kiểm tra).

python scripts/compare_runs.py --a runs/ft_uniform_f0.1_s0/chips_bolivia.csv --b runs/ft_full_f0.1_s0/chips_bolivia.csv
Có thể truyền nhiều file cho mỗi bên (nhiều seed) -> ghép theo chip, cộng dồn TP/FP/FN.
"""
from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict

import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def load(paths):
    acc = defaultdict(lambda: np.zeros(3))
    for p in paths:
        with open(p, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                acc[r["chip"]] += [float(r["tp"]), float(r["fp"]), float(r["fn"])]
    return acc


def iou(m):
    tp, fp, fn = m.sum(0)
    return tp / max(1, tp + fp + fn)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", nargs="+", required=True)
    ap.add_argument("--b", nargs="+", required=True)
    ap.add_argument("--n", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    A, B = load(args.a), load(args.b)
    chips = sorted(set(A) & set(B))
    a = np.stack([A[c] for c in chips]); b = np.stack([B[c] for c in chips])
    d0 = iou(b) - iou(a)
    rng = np.random.default_rng(args.seed)
    diffs = np.empty(args.n)
    for i in range(args.n):
        idx = rng.integers(0, len(chips), len(chips))
        diffs[i] = iou(b[idx]) - iou(a[idx])
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    p = (np.sum(diffs <= 0) + 1) / (args.n + 1)
    print(f"{len(chips)} ô chung | IoU A={iou(a):.4f} B={iou(b):.4f} | ΔIoU={d0:+.4f} "
          f"CI95=[{lo:+.4f}, {hi:+.4f}] | p(Δ<=0)={p:.4f}")


if __name__ == "__main__":
    main()
