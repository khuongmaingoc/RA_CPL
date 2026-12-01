"""Bước lặp tiền huấn luyện RA-CPL và vòng đánh giá phân đoạn."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .losses import variance_loss
from .metrics import SegMetrics
from .data.common import mndwi


def block_mask(B, h, w, ratio, block=(1, 4), device="cpu", generator=None) -> torch.Tensor:
    """Che theo khối chữ nhật cho tới khi đạt tỉ lệ ratio (bool, True = bị che)."""
    m = torch.zeros(B, h, w, dtype=torch.bool)
    target = int(round(ratio * h * w))
    lo, hi = block
    for b in range(B):
        tries = 0
        while int(m[b].sum()) < target and tries < 1000:
            bh = int(torch.randint(lo, hi + 1, (1,), generator=generator))
            bw = int(torch.randint(lo, hi + 1, (1,), generator=generator))
            y = int(torch.randint(0, max(1, h - bh + 1), (1,), generator=generator))
            x = int(torch.randint(0, max(1, w - bw + 1), (1,), generator=generator))
            m[b, y:y + bh, x:x + bw] = True
            tries += 1
    return m.to(device)


def _up(mask_tok, p):
    return mask_tok.repeat_interleave(p, 1).repeat_interleave(p, 2)


def _ln(t):
    return F.layer_norm(t.permute(0, 2, 3, 1), (t.shape[1],)).permute(0, 3, 1, 2)


def pretrain_step(model, batch, weighter, pc, epoch, device, generator=None, per_sample=False):
    s1 = batch["s1"].to(device, non_blocking=True)
    s2 = batch["s2"].to(device, non_blocking=True)
    refl = batch["s2_refl"].to(device, non_blocking=True)
    q = batch["quality"].to(device, non_blocking=True)
    v2 = batch["s2_valid"].to(device, non_blocking=True)
    dt = batch["dt"].to(device, non_blocking=True)
    B, _, H, W = s1.shape
    p, k = model.patch, model.feat_idx
    h, w = H // p, W // p
    mratio, mblock = pc.get("mask_ratio", 0.5), tuple(pc.get("mask_block", (1, 4)))

    # --- 1) Dự đoán liên phương thức: radar (bị che) -> biểu diễn quang học
    mt = block_mask(B, h, w, mratio, mblock, device, generator)
    mp = _up(mt, p)[:, None]
    s1_in = torch.cat([s1 * (~mp), mp.float()], 1)
    px = model.pred_x(model.s1_enc(s1_in)[k], mt)
    with torch.no_grad():
        tgt = _ln(model.s2_tgt(torch.cat([s2, torch.zeros_like(s2[:, :1])], 1))[k]).float()
    l_tok = (px.float() - tgt).pow(2).mean(1)                          # (B,h,w)

    # --- 2) Trọng số độ tin cậy chất lượng–thời gian
    w_pix, parts = weighter.pixel_weights(q, dt, refl, v2)
    w_tok = weighter.token_weights(w_pix, p)
    role = torch.where(mt, torch.ones_like(l_tok), torch.full_like(l_tok, pc.get("visible_weight", 0.5)))
    w_tok = w_tok * weighter.adaptive(l_tok.detach(), role, epoch)
    l_cross = weighter.reduce(l_tok, w_tok, role)
    loss = l_cross
    stats = {"l_cross": l_cross.item(), "w_mean": float(w_tok.mean())}
    stats.update({k_: float(v) for k_, v in parts.items()})

    # --- phụ trợ vật lý: MNDWI trung bình của ô (tính trên pixel quang học tin cậy)
    if pc.get("lambda_idx", 0) > 0:
        qv = q * v2
        mn = mndwi(refl)
        t_idx = F.avg_pool2d((mn * qv)[:, None], p)[:, 0] / F.avg_pool2d(qv[:, None], p)[:, 0].clamp_min(1e-3)
        p_idx = model.idx_head(px)[:, 0].float()
        l_idx = weighter.reduce((p_idx - t_idx).pow(2), w_tok, role)
        loss = loss + pc["lambda_idx"] * l_idx
        stats["l_idx"] = l_idx.item()

    # --- JEPA nội quang học: giữ cho biểu diễn đích có nghĩa, chống sụp đổ
    if pc.get("lambda_intra", 0) > 0:
        mo = block_mask(B, h, w, mratio, mblock, device, generator)
        mop = _up(mo, p)[:, None]
        fo = model.s2_enc(torch.cat([s2 * (~mop), mop.float()], 1))[k]
        po = model.pred_o(fo, mo)
        lo_tok = (po.float() - tgt).pow(2).mean(1)
        role_o = torch.where(mo, torch.ones_like(lo_tok), torch.full_like(lo_tok, 0.0))
        vt = weighter.token_weights(v2.float(), p)
        l_intra = (lo_tok * role_o * vt).sum() / (role_o * vt).sum().clamp_min(1e-6)
        loss = loss + pc["lambda_intra"] * l_intra
        stats["l_intra"] = l_intra.item()
        if pc.get("lambda_var", 0) > 0:
            l_var = variance_loss(fo)
            loss = loss + pc["lambda_var"] * l_var
            stats["l_var"] = l_var.item()
    stats["tgt_std"] = float(tgt.std(dim=(0, 2, 3)).mean())
    stats["loss"] = loss.item()

    if per_sample:  # dùng cho chẩn đoán: mất mát không trọng số theo từng cặp
        ps = (l_tok * role).sum((1, 2)) / role.sum((1, 2))
        pw = (w_tok * role).sum((1, 2)) / role.sum((1, 2))
        clear = (q * v2).sum((1, 2)) / v2.float().sum((1, 2)).clamp_min(1)
        stats["per_sample"] = {"loss": ps.detach().cpu().numpy(), "weight": pw.detach().cpu().numpy(),
                               "clear_frac": clear.cpu().numpy(), "dt": dt.cpu().numpy()}
    return loss, stats


@torch.no_grad()
def evaluate_seg(model, loader, device, threshold=0.5, amp=False, return_metrics=False):
    model.eval()
    met = SegMetrics(threshold)
    for batch in loader:
        s1 = batch["s1"].to(device)
        with torch.autocast(device.type, enabled=amp and device.type == "cuda"):
            prob = torch.sigmoid(model(s1).float())[:, 0]
        met.update(prob, batch["label"], batch["event"], batch["chip"])
    model.train()
    res = met.compute()
    return (res, met) if return_metrics else res


def infinite(loader):
    while True:
        for b in loader:
            yield b


def numpy_otsu(x: np.ndarray, bins: int = 256) -> float:
    hist, edges = np.histogram(x, bins=bins)
    hist = hist.astype(np.float64)
    centers = (edges[:-1] + edges[1:]) / 2
    w0 = np.cumsum(hist); w1 = w0[-1] - w0
    m0 = np.cumsum(hist * centers) / np.maximum(w0, 1)
    m1 = ((hist * centers).sum() - np.cumsum(hist * centers)) / np.maximum(w1, 1)
    var = w0 * w1 * (m0 - m1) ** 2
    return float(centers[np.argmax(var)])
