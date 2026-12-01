"""Baseline cổ điển không học: ngưỡng Otsu trên VH (dB) theo từng ô ảnh, hoặc ngưỡng cố định.

python scripts/baseline_otsu.py --config configs/default.yaml --splits test bolivia
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ra_cpl.config import load_config  # noqa: E402
from ra_cpl.data import build_dataset  # noqa: E402
from ra_cpl.data.common import S1_MEAN, S1_STD  # noqa: E402
from ra_cpl.engine import numpy_otsu  # noqa: E402
from ra_cpl.metrics import SegMetrics  # noqa: E402
from ra_cpl.utils import save_json  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--splits", nargs="+", default=["test", "bolivia"])
    ap.add_argument("--band", choices=["vv", "vh"], default="vh")
    ap.add_argument("--fixed-db", type=float, default=None, help="ngưỡng cố định (dB) thay cho Otsu")
    ap.add_argument("--out", default="runs/baseline_otsu")
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    os.makedirs(args.out, exist_ok=True)
    b = 0 if args.band == "vv" else 1
    results = {}
    for sp in args.splits:
        ds = build_dataset(cfg, cfg["finetune"]["dataset"], sp, mode="seg", train=False)
        met = SegMetrics()
        for i in range(len(ds)):
            s = ds[i]
            db = s["s1"][b].numpy() * S1_STD[b] + S1_MEAN[b]
            v = s["s1_valid"].numpy()
            t = args.fixed_db if args.fixed_db is not None else (numpy_otsu(db[v]) if v.any() else -20.0)
            prob = torch.from_numpy((db < t).astype(np.float32))[None]
            met.update(prob, s["label"][None], [s["event"]], [s["chip"]])
        results[sp] = met.compute()
        print(f"[otsu:{sp}] IoU {results[sp]['iou_water']:.4f} F1 {results[sp]['f1']:.4f}")
    save_json(results, os.path.join(args.out, "metrics.json"))


if __name__ == "__main__":
    main()
