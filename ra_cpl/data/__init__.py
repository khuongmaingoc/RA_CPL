from __future__ import annotations

from torch.utils.data import ConcatDataset

from .corruption import PairCorruption


def build_corruption(pc: dict):
    c = pc.get("corruption")
    return PairCorruption(**c) if c else None


def build_dataset(cfg: dict, name: str, split, *, mode: str, train: bool, crop=None,
                  label_fraction: float = 1.0, seed: int = 0, stratify: bool = True, corruption=None):
    d = cfg["data"]
    qs = d.get("quality_source", "heuristic")
    if name == "sen1floods11":
        from .sen1floods11 import Sen1Floods11
        c = d["sen1floods11"]
        return Sen1Floods11(c["root"], split, mode=mode, crop=crop, train=train, label_fraction=label_fraction,
                            stratify_by_event=stratify, seed=seed, data_dir=c.get("data_dir"),
                            splits_dir=c.get("splits_dir"), dt_csv=c.get("dt_csv"),
                            default_dt_days=c.get("default_dt_days", 1.0), quality_source=qs,
                            corruption=corruption)
    if name == "s1s2water":
        from .s1s2water import S1S2WaterTiles
        splits = split if isinstance(split, (list, tuple)) else [split]
        return S1S2WaterTiles(d["s1s2water"]["index_csv"], splits=splits, mode=mode, crop=crop, train=train,
                              label_fraction=label_fraction, seed=seed, quality_source=qs, corruption=corruption)
    if name == "synthetic":
        from .synthetic import SyntheticFlood
        s = d["synthetic"]
        n = {"train": s["n_train"], "valid": s["n_valid"]}.get(split, s["n_test"])
        return SyntheticFlood(split, n=n, size=s["size"], n_events=s["n_events"], test_events=s["test_events"],
                              cloud_prob=s["cloud_prob"], max_dt_days=s["max_dt_days"], mode=mode, crop=crop,
                              train=train, label_fraction=label_fraction, seed=seed, quality_source=qs,
                              corruption=corruption)
    raise ValueError(f"Bộ dữ liệu không hỗ trợ: {name}")


def build_pretrain_dataset(cfg: dict):
    pc = cfg["pretrain"]
    corruption = build_corruption(pc)
    parts = []
    for src in pc["sources"]:
        name = src["type"]
        splits = src.get("splits", ["train"])
        if name == "s1s2water":
            parts.append(build_dataset(cfg, name, splits, mode="pretrain", train=True, crop=pc["crop"],
                                       corruption=corruption))
        else:
            for sp in splits:
                if sp in ("test", "bolivia"):
                    raise ValueError("Không dùng tập test/bolivia khi tiền huấn luyện (rò rỉ miền kiểm tra).")
                parts.append(build_dataset(cfg, name, sp, mode="pretrain", train=True, crop=pc["crop"],
                                           corruption=corruption))
    return ConcatDataset(parts) if len(parts) > 1 else parts[0]
