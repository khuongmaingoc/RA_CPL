"""Tải Sen1Floods11 v1.1 từ bucket công khai gs://sen1floods11 qua HTTPS (không cần gsutil/gcloud).

Mặc định chỉ tải phần RA-CPL cần (~1,75 GB):
  v1.1/Sen1Floods11_Metadata.geojson         ngày chụp S1/S2 theo sự kiện (-> Δt)
  v1.1/splits/flood_handlabeled/             train / valid / test / bolivia
  v1.1/data/flood_events/HandLabeled/{S1Hand, S2Hand, LabelHand, JRCWaterHand}

python scripts/download_sen1floods11.py --out data/sen1floods11
python scripts/download_sen1floods11.py --out data/sen1floods11 --extra S1OtsuLabelHand   # thêm nhãn Otsu
Chạy lại lệnh sẽ bỏ qua các file đã tải đủ dung lượng (tiếp tục khi bị ngắt).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import ra_cpl  # noqa: E402,F401  (console UTF-8)

BUCKET = "sen1floods11"
API = f"https://storage.googleapis.com/storage/v1/b/{BUCKET}/o"
DL = f"https://storage.googleapis.com/{BUCKET}/"
HAND = "v1.1/data/flood_events/HandLabeled/"


def list_objects(prefix):
    items, tok = [], None
    while True:
        q = {"prefix": prefix, "fields": "items(name,size),nextPageToken", "maxResults": "1000"}
        if tok:
            q["pageToken"] = tok
        with urllib.request.urlopen(f"{API}?{urllib.parse.urlencode(q)}", timeout=60) as r:
            d = json.load(r)
        items += [(x["name"], int(x["size"])) for x in d.get("items", []) if not x["name"].endswith("/")]
        tok = d.get("nextPageToken")
        if not tok:
            return items


def fetch(name, size, out, retries=4):
    dst = os.path.join(out, *name.split("/"))
    if os.path.exists(dst) and os.path.getsize(dst) == size:
        return 0
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    tmp = dst + ".part"
    for k in range(retries):
        try:
            with urllib.request.urlopen(DL + urllib.parse.quote(name), timeout=120) as r, open(tmp, "wb") as f:
                while chunk := r.read(1 << 20):
                    f.write(chunk)
            if os.path.getsize(tmp) != size:
                raise IOError(f"sai dung lượng {os.path.getsize(tmp)} != {size}")
            os.replace(tmp, dst)
            return size
        except Exception as e:  # noqa: BLE001
            if k == retries - 1:
                raise RuntimeError(f"{name}: {e}") from e
            time.sleep(2 * (k + 1))
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/sen1floods11")
    ap.add_argument("--layers", nargs="+", default=["S1Hand", "S2Hand", "LabelHand", "JRCWaterHand"])
    ap.add_argument("--extra", nargs="*", default=[], help="thêm thư mục con của HandLabeled hoặc tiền tố bucket")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    prefixes = ["v1.1/Sen1Floods11_Metadata.geojson", "v1.1/splits/flood_handlabeled/"]
    prefixes += [f"{HAND}{l}/" for l in args.layers]
    prefixes += [p if p.startswith("v1.1/") else f"{HAND}{p}/" for p in args.extra]
    objs = []
    for p in prefixes:
        it = list_objects(p)
        print(f"  {p}: {len(it)} file, {sum(s for _, s in it) / 1e9:.3f} GB")
        objs += it
    total = sum(s for _, s in objs)
    print(f"Tổng {len(objs)} file, {total / 1e9:.2f} GB -> {os.path.abspath(args.out)}")

    done, failed, t0 = 0, [], time.time()
    with ThreadPoolExecutor(args.workers) as ex:
        futs = {ex.submit(fetch, n, s, args.out): n for n, s in objs}
        for i, f in enumerate(as_completed(futs), 1):
            try:
                done += f.result()
            except Exception as e:  # noqa: BLE001
                failed.append(str(e))
            if i % 50 == 0 or i == len(objs):
                mb = done / 1e6
                print(f"  {i}/{len(objs)} file | tải mới {mb:.0f} MB | {mb / max(1e-6, time.time() - t0):.1f} MB/s")
    if failed:
        print(f"{len(failed)} file lỗi (chạy lại lệnh để thử tiếp):")
        print("\n".join(failed[:20]))
        sys.exit(1)
    print("Xong. Đặt data.sen1floods11.root =", os.path.abspath(args.out))


if __name__ == "__main__":
    main()
