"""Chỉ số phân đoạn nước: IoU, F1, Precision, Recall, OA, Kappa + hiệu chỉnh xác suất (ECE, Brier).
Lưu TP/FP/FN/TN theo từng ô ảnh để kiểm định bootstrap ghép cặp (scripts/compare_runs.py)."""
from __future__ import annotations

from collections import defaultdict

import numpy as np
import torch


def _scores(tp, fp, fn, tn):
    n = tp + fp + fn + tn
    iou = tp / max(1, tp + fp + fn)
    iou_bg = tn / max(1, tn + fp + fn)
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-12, prec + rec)
    oa = (tp + tn) / max(1, n)
    pe = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / max(1, n) ** 2
    kappa = (oa - pe) / max(1e-12, 1 - pe)
    return {"iou_water": iou, "iou_nonwater": iou_bg, "miou": (iou + iou_bg) / 2, "f1": f1,
            "precision": prec, "recall": rec, "oa": oa, "kappa": kappa}


class SegMetrics:
    def __init__(self, threshold=0.5, n_bins=15):
        self.thr, self.n_bins = threshold, n_bins
        self.tot = np.zeros(4, np.int64)
        self.events = defaultdict(lambda: np.zeros(4, np.int64))
        self.chips = []
        self.bin_cnt = np.zeros(n_bins)
        self.bin_conf = np.zeros(n_bins)
        self.bin_acc = np.zeros(n_bins)
        self.brier, self.n = 0.0, 0

    @torch.no_grad()
    def update(self, prob: torch.Tensor, label: torch.Tensor, events, chips):
        prob, label = prob.float().cpu(), label.cpu()
        for b in range(prob.shape[0]):
            v = label[b] >= 0
            p, y = prob[b][v], label[b][v].bool()
            pred = p >= self.thr
            tp = int((pred & y).sum()); fp = int((pred & ~y).sum())
            fn = int((~pred & y).sum()); tn = int((~pred & ~y).sum())
            c = np.array([tp, fp, fn, tn])
            self.tot += c
            self.events[events[b]] += c
            self.chips.append({"chip": chips[b], "event": events[b], "tp": tp, "fp": fp, "fn": fn, "tn": tn})
            if p.numel():
                yf = y.float()
                self.brier += float(((p - yf) ** 2).sum()); self.n += p.numel()
                conf = torch.maximum(p, 1 - p)
                acc = (pred == y).float()
                idx = torch.clamp(((conf - 0.5) * 2 * self.n_bins).long(), 0, self.n_bins - 1).numpy()
                np.add.at(self.bin_cnt, idx, 1)
                np.add.at(self.bin_conf, idx, conf.numpy())
                np.add.at(self.bin_acc, idx, acc.numpy())

    def compute(self) -> dict:
        out = _scores(*self.tot.tolist())
        nz = self.bin_cnt > 0
        out["ece"] = float((np.abs(self.bin_acc[nz] - self.bin_conf[nz])).sum() / max(1, self.bin_cnt.sum()))
        out["brier"] = self.brier / max(1, self.n)
        ious = [_scores(*c.tolist())["iou_water"] for c in self.events.values() if c[0] + c[2] > 0]
        out["mean_event_iou"] = float(np.mean(ious)) if ious else float("nan")
        out["per_event_iou"] = {e: _scores(*c.tolist())["iou_water"] for e, c in sorted(self.events.items())}
        out["n_chips"] = len(self.chips)
        return out
