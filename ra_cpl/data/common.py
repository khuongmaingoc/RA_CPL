"""Tiền xử lý dùng chung: chuẩn hoá S1/S2, chỉ số nước, ước lượng chất lượng quang học, tăng cường.

Quy ước mảng thô:
  s1_db : (2, H, W) float32, VV, VH theo dB (có thể có NaN)
  refl  : (6, H, W) float32, phản xạ 0..1 của B2, B3, B4, B8, B11, B12
  label : (H, W)  {0: không nước, 1: nước, -1: không xác định}
  qmask : (H, W)  0..1, chất lượng quang học từ nguồn ngoài (nếu có)
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

S2_BANDS = ("B2", "B3", "B4", "B8", "B11", "B12")
IB, IG, IR, INIR, ISW1, ISW2 = range(6)

# Đầu vào radar: VV, VH, VV-VH (dB). Thống kê xấp xỉ cho Sentinel-1 GRD sigma0.
S1_MEAN = np.array([-10.0, -17.0, 7.0], np.float32)
S1_STD = np.array([4.0, 4.5, 3.5], np.float32)
S2_MEAN = np.array([0.095, 0.095, 0.090, 0.230, 0.190, 0.130], np.float32)
S2_STD = np.array([0.050, 0.050, 0.060, 0.100, 0.090, 0.080], np.float32)
S1_IN_CH = 3
S2_IN_CH = 6


def _sig(x):
    return 1.0 / (1.0 + np.exp(-x))


# ---------------------------------------------------------------- chuẩn hoá
def s1_to_input(s1_db: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    valid = np.isfinite(s1_db).all(0)
    s1 = np.nan_to_num(s1_db.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0).clip(-50, 20)
    x = np.stack([s1[0], s1[1], s1[0] - s1[1]])
    x = (x - S1_MEAN[:, None, None]) / S1_STD[:, None, None]
    x[:, ~valid] = 0.0
    return x.astype(np.float32), valid


def s2_valid_mask(refl: np.ndarray) -> np.ndarray:
    return np.isfinite(refl).all(0) & (np.nan_to_num(refl).sum(0) > 0)


def s2_to_input(refl: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    valid = s2_valid_mask(refl)
    r = np.nan_to_num(refl.astype(np.float32)).clip(0, 1.5)
    x = (r - S2_MEAN[:, None, None]) / S2_STD[:, None, None]
    x[:, ~valid] = 0.0
    return x.astype(np.float32), valid


def mndwi(refl):
    """MNDWI = (Green - SWIR1) / (Green + SWIR1). Hoạt động cho numpy và torch (kênh ở trục -3)."""
    g, s = refl[..., IG, :, :], refl[..., ISW1, :, :]
    return (g - s) / (g + s + 1e-6)


def heuristic_quality(refl: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Ước lượng mềm độ tin cậy quang học q ∈ [0, 1] (1 = trời quang).

    Chỉ là phương án dự phòng khi không có mặt nạ mây (SCL, s2cloudless, QA60...).
    - Mây dày: sáng ở dải khả kiến và SWIR (tuyết sáng khả kiến nhưng SWIR thấp).
    - Mây mỏng/sương: kênh lam cao.
    - Bóng mây: tối ở NIR/SWIR nhưng KHÔNG có dấu hiệu phổ của nước (MNDWI thấp).
    """
    r = np.nan_to_num(refl).clip(0, 1.5)
    vis = (r[IB] + r[IG] + r[IR]) / 3.0
    cloud = _sig((vis - 0.22) / 0.03) * _sig((r[ISW1] - 0.12) / 0.03)
    thin = _sig((r[IB] - 0.18) / 0.03)
    cloud = np.maximum(cloud, 0.7 * thin)
    dark = _sig((0.12 - r[INIR]) / 0.02) * _sig((0.10 - r[ISW1]) / 0.02)
    waterlike = _sig((mndwi(r) - 0.10) / 0.05)
    shadow = 0.8 * dark * (1.0 - waterlike)
    q = (1.0 - cloud) * (1.0 - shadow)
    return (q * valid).astype(np.float32)


# ------------------------------------------------------- hình thái học & nhiễu
def morph(mask: np.ndarray, radius: int, op: str) -> np.ndarray:
    """Giãn/co nhị phân bằng max-pool (không cần scipy)."""
    if radius <= 0:
        return mask.copy()
    t = torch.from_numpy(mask.astype(np.float32))[None, None]
    k = 2 * radius + 1
    if op == "dilate":
        out = F.max_pool2d(t, k, 1, radius)
    else:
        out = -F.max_pool2d(-t, k, 1, radius)
    return out[0, 0].numpy() > 0.5


def smooth_noise(rng: np.random.Generator, h: int, w: int, scale: int) -> np.ndarray:
    """Trường nhiễu trơn, chuẩn hoá ~N(0,1)."""
    lh, lw = max(2, h // scale + 2), max(2, w // scale + 2)
    low = torch.from_numpy(rng.standard_normal((1, 1, lh, lw)).astype(np.float32))
    up = F.interpolate(low, size=(h, w), mode="bicubic", align_corners=False)[0, 0].numpy()
    return (up - up.mean()) / (up.std() + 1e-6)


# --------------------------------------------------------------- tăng cường
def augment(arrs: dict, crop: int | None, train: bool, rng: np.random.Generator) -> dict:
    """Cắt + lật + xoay đồng bộ cho mọi mảng (C,H,W) hoặc (H,W)."""
    any_arr = next(iter(arrs.values()))
    H, W = any_arr.shape[-2:]
    if crop is not None and (H > crop or W > crop):
        c = min(crop, H, W)
        if train:
            y, x = rng.integers(0, H - c + 1), rng.integers(0, W - c + 1)
        else:
            y, x = (H - c) // 2, (W - c) // 2
        arrs = {k: v[..., y:y + c, x:x + c] for k, v in arrs.items()}
    if train:
        k = int(rng.integers(0, 4))
        fh, fv = rng.random() < 0.5, rng.random() < 0.5
        out = {}
        for n, v in arrs.items():
            if fh:
                v = v[..., :, ::-1]
            if fv:
                v = v[..., ::-1, :]
            v = np.rot90(v, k, axes=(-2, -1))
            out[n] = np.ascontiguousarray(v)
        return out
    return {k: np.ascontiguousarray(v) for k, v in arrs.items()}


def make_rng(train: bool, idx: int) -> np.random.Generator:
    if train:  # khác nhau giữa các epoch / worker (torch đã seed từng worker)
        return np.random.default_rng(int(torch.randint(0, 2**31 - 1, (1,)).item()))
    return np.random.default_rng(idx)


# ------------------------------------------------------------ đóng gói mẫu
def make_sample(
    s1_db: np.ndarray,
    refl: np.ndarray | None = None,
    label: np.ndarray | None = None,
    qmask: np.ndarray | None = None,
    dt_days: float = 0.0,
    meta: dict | None = None,
    *,
    mode: str = "seg",
    crop: int | None = None,
    train: bool = False,
    rng: np.random.Generator | None = None,
    corruption=None,
    corr_rng: np.random.Generator | None = None,
    quality_source: str = "heuristic",
) -> dict:
    """mode='pretrain': trả S1 + S2 + chất lượng + Δt (không cần nhãn).
    mode='seg': trả S1 + nhãn (dùng cho tinh chỉnh/đánh giá, không có quang học)."""
    rng = rng or np.random.default_rng(0)
    meta = meta or {}
    arrs = {"s1": s1_db}
    if mode == "pretrain":
        if refl is None:
            raise ValueError("Tiền huấn luyện cần ảnh quang học ghép cặp.")
        arrs["s2"] = refl
        if qmask is not None:
            arrs["q"] = qmask
    if label is not None:
        arrs["label"] = label
    arrs = augment(arrs, crop, train, rng)

    x1, v1 = s1_to_input(arrs["s1"])
    out = {"s1": torch.from_numpy(x1), "s1_valid": torch.from_numpy(v1)}

    if mode == "pretrain":
        r = arrs["s2"].astype(np.float32)
        corrupted = 0
        if corruption is not None:
            r, dt_days, corrupted = corruption(r, dt_days, corr_rng or rng)
        x2, v2 = s2_to_input(r)
        q_ext = arrs.get("q")
        if quality_source == "none":
            q = v2.astype(np.float32)
        elif quality_source == "mask" and q_ext is not None:
            q = q_ext.astype(np.float32) * v2
        elif quality_source == "mask_and_heuristic" and q_ext is not None:
            q = np.minimum(q_ext.astype(np.float32), heuristic_quality(r, v2))
        else:
            q = heuristic_quality(r, v2)
        out.update(
            s2=torch.from_numpy(x2),
            s2_valid=torch.from_numpy(v2),
            s2_refl=torch.from_numpy(np.nan_to_num(r).clip(0, 1.5).astype(np.float32)),
            quality=torch.from_numpy(q.clip(0, 1).astype(np.float32)),
            dt=torch.tensor(float(abs(dt_days)), dtype=torch.float32),
            corrupted=torch.tensor(int(corrupted)),
        )

    lab = arrs.get("label")
    if lab is None:
        lab = np.full(v1.shape, -1, np.int64)
    lab = lab.astype(np.int64)
    lab[(lab != 0) & (lab != 1)] = -1
    lab[~v1] = -1
    out["label"] = torch.from_numpy(lab)
    out["event"] = str(meta.get("event", ""))
    out["chip"] = str(meta.get("chip", ""))
    return out


def subset_indices(events: list[str], fraction: float, seed: int, stratify: bool) -> list[int]:
    """Chọn tập con nhãn cố định theo seed; phân tầng theo sự kiện lũ để mọi sự kiện đều có mặt."""
    n = len(events)
    if fraction >= 1.0:
        return list(range(n))
    rng = np.random.default_rng(seed)
    if not stratify:
        k = max(1, int(round(fraction * n)))
        return sorted(rng.choice(n, k, replace=False).tolist())
    chosen = []
    for ev in sorted(set(events)):
        idx = [i for i, e in enumerate(events) if e == ev]
        k = max(1, int(round(fraction * len(idx))))
        chosen += rng.choice(idx, k, replace=False).tolist()
    return sorted(chosen)
