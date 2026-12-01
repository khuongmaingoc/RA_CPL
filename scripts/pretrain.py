"""Bước 1+2: tiền huấn luyện dự đoán liên phương thức có trọng số độ tin cậy (không dùng nhãn nước).

python scripts/pretrain.py --config configs/default.yaml --out runs/pretrain_full
python scripts/pretrain.py --config configs/default.yaml --set pretrain.reliability.mode=uniform --out runs/pretrain_uniform
"""
from __future__ import annotations

import argparse
import csv
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ra_cpl.config import load_config, save_config  # noqa: E402
from ra_cpl.data import build_pretrain_dataset  # noqa: E402
from ra_cpl.engine import pretrain_step  # noqa: E402
from ra_cpl.models import RACPL  # noqa: E402
from ra_cpl.reliability import ReliabilityWeighter  # noqa: E402
from ra_cpl.utils import CSVLogger, Timer, cosine_schedule, get_device, param_groups, seed_everything  # noqa: E402


@torch.no_grad()
def dump_pair_stats(model, ds, weighter, pc, device, path, bs):
    """Mỗi cặp: mất mát liên phương thức (không trọng số), trọng số, độ quang, Δt, cờ làm hỏng.
    Dùng để chứng minh: cặp không phù hợp -> mất mát cao, và RA-CPL gán trọng số thấp cho chúng."""
    model.eval()
    g = torch.Generator().manual_seed(0)
    dl = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=0)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["chip", "event", "corrupted", "dt", "clear_frac", "loss_unweighted", "weight"])
        for batch in dl:
            _, st = pretrain_step(model, batch, weighter, pc, 10**9, device, g, per_sample=True)
            ps = st["per_sample"]
            for i in range(len(batch["chip"])):
                w.writerow([batch["chip"][i], batch["event"][i], int(batch["corrupted"][i]), f"{ps['dt'][i]:.3f}",
                            f"{ps['clear_frac'][i]:.4f}", f"{ps['loss'][i]:.5f}", f"{ps['weight'][i]:.4f}"])
    model.train()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--out", required=True)
    ap.add_argument("--dump-pair-stats", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config, args.set)
    os.makedirs(args.out, exist_ok=True)
    save_config(cfg, os.path.join(args.out, "config.yaml"))
    seed_everything(cfg["seed"])
    device = get_device(cfg.get("device", "auto"))
    pc = cfg["pretrain"]

    ds = build_pretrain_dataset(cfg)
    nw = pc.get("num_workers", 4)
    dl = DataLoader(ds, batch_size=pc["batch_size"], shuffle=True, num_workers=nw, drop_last=True,
                    pin_memory=device.type == "cuda", persistent_workers=nw > 0)
    model = RACPL(cfg["model"]).to(device)
    weighter = ReliabilityWeighter(**pc["reliability"])
    trainable = torch.nn.ModuleList([model.s1_enc, model.s2_enc, model.pred_x, model.pred_o, model.idx_head])
    opt = torch.optim.AdamW(param_groups(trainable, pc["weight_decay"], pc["lr"]), betas=(0.9, 0.95))
    steps_per_epoch = len(dl)
    total = pc.get("max_steps") or pc["epochs"] * steps_per_epoch
    warm = pc["warmup_epochs"] * steps_per_epoch
    amp = pc.get("amp", True) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    m0, m1 = pc["ema"]
    log = CSVLogger(os.path.join(args.out, "train_log.csv"))
    print(f"[pretrain] {len(ds)} cặp | {steps_per_epoch} bước/epoch | tổng {total} bước | "
          f"chế độ trọng số = {weighter.mode} | thiết bị = {device}")

    step, timer = 0, Timer()
    model.train()
    epoch = 0
    while step < total:
        for batch in dl:
            if step >= total:
                break
            lr = cosine_schedule(step, total, warm, pc["lr"], pc["lr"] * 0.01)
            for gp in opt.param_groups:
                gp["lr"] = lr
            with torch.autocast(device.type, enabled=amp):
                loss, st = pretrain_step(model, batch, weighter, pc, epoch, device)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(trainable.parameters(), pc.get("grad_clip", 3.0))
            scaler.step(opt)
            scaler.update()
            # động lượng EMA tăng dần m0 -> m1 theo cosine
            model.ema_update(m1 - (m1 - m0) * 0.5 * (1 + np.cos(np.pi * step / total)))
            if step % pc.get("log_every", 20) == 0:
                row = {"step": step, "epoch": epoch, "lr": lr, **{k: v for k, v in st.items()}}
                log.log(row)
                extra = " ".join(f"{k}={v:.4f}" for k, v in st.items() if isinstance(v, float))
                print(f"  step {step:6d} ep {epoch:3d} lr {lr:.2e} {extra} ({timer.lap():.1f}s)")
            step += 1
        epoch += 1
        torch.save({"s1_encoder": model.s1_enc.state_dict(), "cfg": cfg, "step": step},
                   os.path.join(args.out, "s1_encoder.pt"))

    torch.save({"model": model.state_dict(), "s1_encoder": model.s1_enc.state_dict(), "cfg": cfg, "step": step},
               os.path.join(args.out, "racpl_full.pt"))
    print(f"[pretrain] đã lưu {os.path.join(args.out, 's1_encoder.pt')}")
    if args.dump_pair_stats:
        p = os.path.join(args.out, "pair_stats.csv")
        dump_pair_stats(model, ds, weighter, pc, device, p, pc["batch_size"])
        print(f"[pretrain] thống kê từng cặp: {p}")


if __name__ == "__main__":
    main()
