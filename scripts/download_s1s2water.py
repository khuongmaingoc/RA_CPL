"""Tải CHỌN LỌC S1S2-Water (Zenodo 11278238) theo cảnh, không cần tải nguyên 6 file zip (~165 GB).

Zenodo hỗ trợ HTTP Range, nên script đọc mục lục bên trong từng zip từ xa và chỉ giải nén những
file của các cảnh được chọn (~1,8–3,4 GB/cảnh: S1 29 m uint16, S2 10 m 6 băng uint16).

  # 1) Liệt kê 65 cảnh (split, lũ/không lũ, lớp phủ, ngày S1/S2, Δt, dung lượng) -> scenes.csv
  python scripts/download_s1s2water.py --out data/s1s2water --list
  # 2) Tải ~16 cảnh đa dạng (ưu tiên đủ train/val/test, trải đều lớp phủ, lấy hết cảnh lũ)
  python scripts/download_s1s2water.py --out data/s1s2water --max-scenes 16
  # hoặc chỉ định cảnh cụ thể / giới hạn dung lượng
  python scripts/download_s1s2water.py --out data/s1s2water --scenes 71 73 75 --budget-gb 40
Chạy lại lệnh sẽ bỏ qua file đã tải đủ.
"""
from __future__ import annotations

import argparse
import csv
import http.client
import io
import json
import os
import shutil
import sys
import time
import urllib.error
import urllib.request
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import ra_cpl  # noqa: E402,F401  (console UTF-8)

RECORD = "https://zenodo.org/api/records/11278238"
KEEP = ("s1_img", "s2_img", "s1_msk", "s2_msk", "s1_valid", "s2_valid", "meta")  # bỏ DEM (tuỳ chọn --with-dem)


def _urlopen(req, timeout=120, retries=6):
    for k in range(retries):
        try:
            return urllib.request.urlopen(req, timeout=timeout)
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 504) and k < retries - 1:
                time.sleep(min(60, 5 * 2 ** k))  # Zenodo giới hạn tần suất -> chờ rồi thử lại
                continue
            raise
        except (urllib.error.URLError, TimeoutError):
            if k == retries - 1:
                raise
            time.sleep(5 * (k + 1))


class HTTPRangeFile(io.RawIOBase):
    """File chỉ đọc, có thể seek, trên một URL hỗ trợ HTTP Range (để zipfile đọc từ xa)."""

    def __init__(self, url, size, block=8 << 20):
        super().__init__()
        self.url, self.size, self.pos, self.block = url, size, 0, block
        self.buf_start, self.buf = 0, b""

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else (self.pos + off if whence == 1 else self.size + off)
        return self.pos

    def _fetch(self, start, n):
        end = min(self.size, start + n) - 1
        # Thử lại TỪNG KHỐI khi kết nối đứt giữa chừng (Zenodo hay cắt kết nối chậm),
        # thay vì tải lại cả file 1-2 GB.
        for k in range(8):
            req = urllib.request.Request(self.url, headers={"Range": f"bytes={start}-{end}"})
            try:
                with _urlopen(req) as r:
                    if r.status != 206:
                        raise IOError("Máy chủ không hỗ trợ HTTP Range")
                    data = r.read()
                if len(data) == end - start + 1:
                    return data
            except (http.client.HTTPException, ConnectionError, TimeoutError, urllib.error.URLError, OSError):
                if k == 7:
                    raise
            time.sleep(min(60, 5 * (k + 1)))
        raise IOError(f"không đọc đủ khối {start}-{end}")

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        n = min(n, self.size - self.pos)
        if n <= 0:
            return b""
        if not (self.buf_start <= self.pos and self.pos + n <= self.buf_start + len(self.buf)):
            # đọc nhỏ (mục lục, header) dùng khối 64 KB; đọc dữ liệu lớn dùng khối lớn
            blk = self.block if n >= (1 << 20) else max(n, 1 << 16)
            self.buf_start, self.buf = self.pos, self._fetch(self.pos, blk)
        o = self.pos - self.buf_start
        out = self.buf[o:o + n]
        self.pos += len(out)
        return out

    def readinto(self, b):
        data = self.read(len(b))
        b[:len(data)] = data
        return len(data)


def open_zips():
    with _urlopen(RECORD, timeout=60) as r:
        rec = json.load(r)
    zips = {}
    for f in rec["files"]:
        if f["key"].endswith(".zip"):
            zips[f["key"]] = (f["links"]["self"], f["size"])
    return zips


def _kind(member):
    b = os.path.basename(member)
    if b.endswith("_meta.json"):
        return "meta"
    for k in ("s1_img", "s2_img", "s1_msk", "s2_msk", "s1_valid", "s2_valid"):
        a, t = k.split("_")
        if f"_{a}_" in b and b.endswith(f"_{t}.tif"):
            return k
    return "dem" if "copdem" in b else None


def build_index(zips):
    """Đọc mục lục + meta.json của mọi cảnh (chỉ vài MB tải về)."""
    scenes = defaultdict(lambda: {"members": {}})
    for part, (url, size) in sorted(zips.items()):
        zf = zipfile.ZipFile(HTTPRangeFile(url, size))
        for info in zf.infolist():
            if info.is_dir():
                continue
            sid = info.filename.split("/")[0]
            sc = scenes[sid]
            sc["part"] = part
            sc["members"][info.filename] = info.file_size
            if info.filename.endswith("_meta.json"):
                sc["meta"] = json.loads(zf.read(info.filename))
        print(f"  {part}: {len({m.split('/')[0] for m in [i.filename for i in zf.infolist()]})} cảnh")
    rows = []
    for sid, sc in scenes.items():
        p = sc.get("meta", {}).get("properties", {})
        d1, d2 = p.get("date_s1"), p.get("date_s2")
        try:
            dt = abs((datetime.strptime(d2, "%Y%m%d") - datetime.strptime(d1, "%Y%m%d")).days)
        except Exception:  # noqa: BLE001
            dt = ""
        gb = sum(s for m, s in sc["members"].items() if _kind(m) in KEEP) / 1e9
        rows.append({"scene": sid, "part": sc["part"], "split": p.get("split", ""), "flood": p.get("flood", ""),
                     "landcover": p.get("landcover", ""), "date_s1": d1, "date_s2": d2, "dt_days": dt,
                     "size_gb": f"{gb:.2f}"})
    rows.sort(key=lambda r: int(r["scene"]) if r["scene"].isdigit() else r["scene"])
    return rows, scenes


def choose(rows, max_scenes, budget_gb, splits):
    """Chọn cảnh đa dạng: giữ tỉ lệ split, lấy cảnh lũ trước, xoay vòng theo lớp phủ."""
    pool = [r for r in rows if not splits or r["split"] in splits]
    by_split = defaultdict(list)
    for r in pool:
        by_split[r["split"]].append(r)
    quota = {s: max(1, round(max_scenes * len(v) / len(pool))) for s, v in by_split.items()}
    chosen = []
    for s, lst in by_split.items():
        groups = defaultdict(list)
        # trong mỗi lớp phủ: cảnh lũ trước, rồi Δt lớn trước (để trọng số thời gian có biến thiên)
        for r in sorted(lst, key=lambda r: (str(r["flood"]).lower() != "true",
                                            -(r["dt_days"] if r["dt_days"] != "" else 0), r["scene"])):
            groups[r["landcover"]].append(r)
        order = []
        while any(groups.values()):
            for g in sorted(groups):
                if groups[g]:
                    order.append(groups[g].pop(0))
        chosen += order[:quota[s]]
    out, tot = [], 0.0
    for r in chosen:
        if budget_gb and tot + float(r["size_gb"]) > budget_gb:
            continue
        out.append(r)
        tot += float(r["size_gb"])
    return out


def extract(url, size, member, dst, expected):
    if os.path.exists(dst) and os.path.getsize(dst) == expected:
        return 0
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    tmp = dst + ".part"
    for k in range(3):
        try:
            zf = zipfile.ZipFile(HTTPRangeFile(url, size))
            with zf.open(member) as src, open(tmp, "wb") as f:
                shutil.copyfileobj(src, f, 8 << 20)
            if os.path.getsize(tmp) != expected:
                raise IOError("sai dung lượng")
            os.replace(tmp, dst)
            return expected
        except Exception as e:  # noqa: BLE001
            if k == 2:
                raise RuntimeError(f"{member}: {e}") from e
            time.sleep(10 * (k + 1))
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/s1s2water")
    ap.add_argument("--list", action="store_true", help="chỉ liệt kê cảnh, ghi scenes.csv")
    ap.add_argument("--scenes", nargs="*", default=None, help="mã cảnh cụ thể")
    ap.add_argument("--max-scenes", type=int, default=16)
    ap.add_argument("--budget-gb", type=float, default=None)
    ap.add_argument("--splits", nargs="*", default=None, help="ví dụ: train val test")
    ap.add_argument("--with-dem", action="store_true")
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    print("Đọc mục lục 6 file zip trên Zenodo ...")
    zips = open_zips()
    rows, scenes = build_index(zips)
    with open(os.path.join(args.out, "scenes.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} cảnh -> {os.path.join(args.out, 'scenes.csv')}")
    if args.list:
        for r in rows:
            print(f"  {r['scene']:>4} {r['split']:<6} lũ={str(r['flood']):<5} Δt={str(r['dt_days']):<3} "
                  f"{r['size_gb']:>5} GB  {r['landcover'][:60]}")
        return

    sel = [r for r in rows if r["scene"] in set(args.scenes)] if args.scenes else choose(
        rows, args.max_scenes, args.budget_gb, args.splits)
    keep = KEEP + (("dem",) if args.with_dem else ())
    jobs = []
    for r in sel:
        url, size = zips[r["part"]]
        for m, s in scenes[r["scene"]]["members"].items():
            if _kind(m) in keep:
                jobs.append((url, size, m, os.path.join(args.out, *m.split("/")), s))
    total = sum(j[4] for j in jobs)
    print(f"Tải {len(sel)} cảnh ({', '.join(r['scene'] + ':' + r['split'] for r in sel)}) "
          f"= {total / 1e9:.1f} GB (sau giải nén)")
    done, failed, t0 = 0, [], time.time()
    with ThreadPoolExecutor(args.workers) as ex:
        futs = {ex.submit(extract, *j): j[2] for j in sorted(jobs, key=lambda j: j[4])}
        for f in as_completed(futs):
            try:
                n = f.result()
                done += n
                if n:
                    el = time.time() - t0
                    print(f"  ✓ {futs[f]} ({n / 1e6:.0f} MB) | tổng {done / 1e9:.2f} GB | {done / 1e6 / el:.1f} MB/s")
            except Exception as e:  # noqa: BLE001
                failed.append(str(e))
                print(f"  ✗ {e}")
    if failed:
        print(f"{len(failed)} file lỗi — chạy lại lệnh để tiếp tục.")
        sys.exit(1)
    print("Xong. Tiếp theo: python scripts/prepare_s1s2water.py --root", args.out)


if __name__ == "__main__":
    main()
