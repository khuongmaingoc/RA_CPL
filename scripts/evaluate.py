"""Đánh giá một checkpoint tinh chỉnh trên tập/bộ dữ liệu bất kỳ (ví dụ chuyển chéo Sen1Floods11 -> S1S2-Water).

python scripts/evaluate.py --checkpoint runs/ft_x/best.pt --dataset sen1floods11 --split bolivia
python scripts/evaluate.py --checkpoint runs/ft_x/best.pt --dataset s1s2water --split test --tune-threshold-on valid
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ra_cpl.data import build_dataset  # noqa: E402
from ra_cpl.engine import evaluate_seg  # noqa: E402
from ra_cpl.models import SegModel  # noqa: E402
from ra_cpl.utils import get_device, save_json  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--dataset", default=None)
    ap.add_argument("--split", default="test")
    ap.add_argument("--tune-threshold-on", default=None, help="chọn ngưỡng tối ưu IoU trên split này")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    device = get_device(cfg.get("device", "auto"))
    model = SegModel(cfg["model"]).to(device)
    model.load_state_dict(ck["model"])
    name = args.dataset or cfg["finetune"]["dataset"]
    thr = ck.get("threshold", 0.5)
    if args.tune_threshold_on:
        ds = build_dataset(cfg, name, args.tune_threshold_on, mode="seg", train=False)
        best = (-1, thr)
        for t in np.arange(0.2, 0.81, 0.05):
            r = evaluate_seg(model, DataLoader(ds, batch_size=4), device, float(t))
            best = max(best, (r["iou_water"], float(t)))
        thr = best[1]
        print(f"ngưỡng tối ưu trên {args.tune_threshold_on}: {thr:.2f} (IoU {best[0]:.4f})")
    ds = build_dataset(cfg, name, args.split, mode="seg", train=False)
    res = evaluate_seg(model, DataLoader(ds, batch_size=4), device, thr)
    res["threshold"] = thr
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items() if k != "per_event_iou"})
    out = args.out or os.path.join(os.path.dirname(args.checkpoint), f"eval_{name}_{args.split}.json")
    save_json(res, out)


if __name__ == "__main__":
    main()
