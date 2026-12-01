"""Bước 3: tinh chỉnh U-Net chỉ dùng radar với 10% / 25% / 100% nhãn, BCE + Dice.

python scripts/finetune.py --config configs/default.yaml --pretrained runs/pretrain_full/s1_encoder.pt \
       --set finetune.label_fraction=0.1 --seed 0 --out runs/ft_full_f0.1_s0
(Không có --pretrained = huấn luyện từ đầu, baseline.)
"""
from __future__ import annotations

import argparse
import csv
import os
import sys

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ra_cpl.config import load_config, save_config  # noqa: E402
from ra_cpl.data import build_dataset  # noqa: E402
from ra_cpl.engine import evaluate_seg, infinite  # noqa: E402
from ra_cpl.losses import bce_dice_loss  # noqa: E402
from ra_cpl.models import SegModel  # noqa: E402
from ra_cpl.utils import CSVLogger, cosine_schedule, get_device, save_json, seed_everything  # noqa: E402


def write_chip_csv(met, path):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["chip", "event", "tp", "fp", "fn", "tn"])
        w.writeheader()
        w.writerows(met.chips)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--pretrained", default=None, help="s1_encoder.pt từ pretrain.py")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    cfg = load_config(args.config, args.set)
    fc = cfg["finetune"]
    os.makedirs(args.out, exist_ok=True)
    cfg["_run"] = {"pretrained": args.pretrained, "seed": args.seed}
    save_config(cfg, os.path.join(args.out, "config.yaml"))
    seed_everything(cfg["seed"] + args.seed)
    device = get_device(cfg.get("device", "auto"))
    name = fc["dataset"]

    train_ds = build_dataset(cfg, name, fc["train_split"], mode="seg", train=True, crop=fc["crop"],
                             label_fraction=fc["label_fraction"], seed=args.seed,
                             stratify=fc.get("stratify_by_event", True))
    val_ds = build_dataset(cfg, name, fc["val_split"], mode="seg", train=False)
    nw = fc.get("num_workers", 4)
    train_dl = DataLoader(train_ds, batch_size=fc["batch_size"], shuffle=True, num_workers=nw, drop_last=len(
        train_ds) > fc["batch_size"], pin_memory=device.type == "cuda", persistent_workers=nw > 0)
    val_dl = DataLoader(val_ds, batch_size=4, shuffle=False, num_workers=nw)
    print(f"[finetune] {name}: {len(train_ds)} ô có nhãn (tỉ lệ {fc['label_fraction']}) | val {len(val_ds)} | "
          f"pretrained={args.pretrained}")

    model = SegModel(cfg["model"]).to(device)
    if args.pretrained:
        sd = torch.load(args.pretrained, map_location="cpu", weights_only=False)["s1_encoder"]
        model.encoder.load_state_dict(sd, strict=True)
        print("[finetune] đã nạp bộ mã hóa radar tiền huấn luyện")
    enc_mult = fc["encoder_lr_mult"] if args.pretrained else 1.0
    groups = [{"params": model.encoder.parameters(), "base_lr": fc["lr"] * enc_mult, "name": "enc"},
              {"params": model.decoder.parameters(), "base_lr": fc["lr"], "name": "dec"}]
    opt = torch.optim.AdamW(groups, lr=fc["lr"], weight_decay=fc["weight_decay"])
    amp = fc.get("amp", True) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    log = CSVLogger(os.path.join(args.out, "train_log.csv"))
    best, best_step = -1.0, -1
    ckpt = os.path.join(args.out, "best.pt")
    it = infinite(train_dl)
    model.train()
    for step in range(fc["max_steps"]):
        for g in opt.param_groups:
            g["lr"] = cosine_schedule(step, fc["max_steps"], fc["warmup_steps"], g["base_lr"])
            if g["name"] == "enc" and step < fc.get("freeze_encoder_steps", 0):
                g["lr"] = 0.0
        batch = next(it)
        with torch.autocast(device.type, enabled=amp):
            logits = model(batch["s1"].to(device))
        loss, parts = bce_dice_loss(logits, batch["label"].to(device), fc["bce_pos_weight"], fc["dice_weight"])
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        if (step + 1) % fc["eval_every"] == 0 or step + 1 == fc["max_steps"]:
            res = evaluate_seg(model, val_dl, device, fc["threshold"], amp)
            log.log({"step": step + 1, "loss": loss.item(), **parts, "val_iou": res["iou_water"],
                     "val_f1": res["f1"]})
            print(f"  step {step + 1:5d} loss {loss.item():.4f} val IoU {res['iou_water']:.4f} F1 {res['f1']:.4f}")
            if res["iou_water"] > best:
                best, best_step = res["iou_water"], step + 1
                torch.save({"model": model.state_dict(), "cfg": cfg, "threshold": fc["threshold"],
                            "step": best_step}, ckpt)

    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=False)["model"])
    results = {"val_best_iou": best, "best_step": best_step, "n_train": len(train_ds),
               "label_fraction": fc["label_fraction"], "seed": args.seed, "pretrained": args.pretrained}
    for sp in fc["test_splits"]:
        ds = build_dataset(cfg, name, sp, mode="seg", train=False)
        res, met = evaluate_seg(model, DataLoader(ds, batch_size=4, num_workers=nw), device, fc["threshold"], amp,
                                return_metrics=True)
        results[sp] = res
        write_chip_csv(met, os.path.join(args.out, f"chips_{sp}.csv"))
        print(f"[test:{sp}] IoU {res['iou_water']:.4f} F1 {res['f1']:.4f} mIoU {res['miou']:.4f} "
              f"ECE {res['ece']:.4f}")
    save_json(results, os.path.join(args.out, "metrics.json"))


if __name__ == "__main__":
    main()
