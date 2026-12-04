"""Truy cập Copernicus Data Space Ecosystem (CDSE) cho thử nghiệm tại Việt Nam.

- Tìm ảnh: OData catalogue (KHÔNG cần tài khoản).
- Lấy ảnh đã xử lý sẵn cắt theo vùng: Sentinel Hub Process API của CDSE (cần OAuth client).
  Tạo client tại https://shapps.dataspace.copernicus.eu/dashboard -> User settings -> OAuth clients,
  rồi đặt biến môi trường CDSE_CLIENT_ID và CDSE_CLIENT_SECRET (KHÔNG ghi vào mã hay cấu hình).

S1 được xử lý giống GEE `COPERNICUS/S1_GRD` (cách Sen1Floods11 được tạo): σ⁰ ellipsoid, nắn chỉnh địa hình
(orthorectify, DEM Copernicus 30 m), không lọc speckle, đổi sang dB. Khác biệt còn lại: GEE có thêm bước
loại nhiễu biên GRD; Sentinel Hub chỉ ghi là có giảm nhiễu nhiệt.

Hạn mức miễn phí (CDSE, người dùng thường): 10.000 PU/tháng, 300 PU/phút. Để tiết kiệm, S1 được trả về
dạng UINT16 mã hoá dB (hệ số định dạng ×1 thay vì ×2 của FLOAT32) rồi giải mã lại thành float32 khi ghi.
"""
from __future__ import annotations

import json
import math
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone

import numpy as np

ODATA = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products"
TOKEN_URL = "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token"
PROCESS_URL = "https://sh.dataspace.copernicus.eu/api/v1/process"
MAX_PX = 2500  # kích thước tối đa mỗi chiều của một yêu cầu Process API

S1_DB_OFFSET, S1_DB_SCALE = 50.0, 100.0  # uint16 = round((dB + 50) * 100); 0 = không có dữ liệu
S2_BANDS = ["B02", "B03", "B04", "B08", "B11", "B12"]
# SCL: 0 không dữ liệu, 1 bão hoà, 2 vùng tối, 3 bóng mây, 4 thực vật, 5 đất trống, 6 nước,
#      7 chưa phân loại, 8 mây vừa, 9 mây dày, 10 mây ti, 11 tuyết
SCL_CLEAR = (2, 4, 5, 6, 7)


# ----------------------------------------------------------------------------- HTTP
def _request(url, data=None, headers=None, timeout=300, retries=6):
    for k in range(retries):
        req = urllib.request.Request(url, data=data, headers=headers or {})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            body = e.read()[:2000].decode("utf-8", "replace")
            if e.code in (429, 500, 502, 503, 504) and k < retries - 1:
                time.sleep(min(90, 5 * 2 ** k))
                continue
            raise RuntimeError(f"HTTP {e.code} {url}: {body}") from e
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if k == retries - 1:
                raise
            time.sleep(5 * (k + 1))


# ----------------------------------------------------------------------------- tìm ảnh (OData)
def _iso(t: datetime) -> str:
    return t.strftime("%Y-%m-%dT%H:%M:%S.000Z")


def parse_time(s: str) -> datetime:
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


def odata_search(collection, bbox, start: datetime, end: datetime, name_contains=(), max_cloud=None):
    w, s, e, n = bbox
    poly = f"POLYGON(({w} {s},{e} {s},{e} {n},{w} {n},{w} {s}))"
    flt = [f"Collection/Name eq '{collection}'",
           f"OData.CSC.Intersects(area=geography'SRID=4326;{poly}')",
           f"ContentDate/Start gt {_iso(start)}", f"ContentDate/Start lt {_iso(end)}"]
    flt += [f"contains(Name,'{c}')" for c in name_contains]
    if max_cloud is not None:
        flt.append("Attributes/OData.CSC.DoubleAttribute/any(att:att/Name eq 'cloudCover' and "
                   f"att/OData.CSC.DoubleAttribute/Value le {float(max_cloud)})")
    url = ODATA + "?" + urllib.parse.urlencode({"$filter": " and ".join(flt), "$orderby": "ContentDate/Start",
                                                "$top": "200", "$expand": "Attributes"})
    out = []
    while url:
        d = json.loads(_request(url, timeout=120))
        for p in d.get("value", []):
            if "_COG" in p["Name"]:  # bản sao định dạng COG của cùng sản phẩm
                continue
            a = {x["Name"]: x.get("Value") for x in p.get("Attributes", [])}
            out.append({"name": p["Name"], "start": parse_time(p["ContentDate"]["Start"]),
                        "end": parse_time(p["ContentDate"]["End"]), "attrs": a})
        url = d.get("@odata.nextLink")
    return out


def group_s1(products):
    """Gộp các lát (slice) cùng một lần bay qua vùng thành một lần chụp."""
    acq = {}
    for p in products:
        a = p["attrs"]
        key = (p["start"].date(), p["name"][:3], a.get("orbitDirection"), a.get("relativeOrbitNumber"))
        g = acq.setdefault(key, {"date": p["start"].date().isoformat(), "platform": p["name"][:3],
                                 "orbit_dir": a.get("orbitDirection"), "rel_orbit": a.get("relativeOrbitNumber"),
                                 "start": p["start"], "end": p["end"], "products": []})
        g["start"], g["end"] = min(g["start"], p["start"]), max(g["end"], p["end"])
        g["products"].append(p["name"])
    for g in acq.values():
        g["id"] = f"S1_{g['start']:%Y%m%dT%H%M}_{(g['orbit_dir'] or 'X')[0]}{g['rel_orbit']}"
    return sorted(acq.values(), key=lambda g: g["start"])


def group_s2(products):
    days = {}
    for p in products:
        d = days.setdefault(p["start"].date(), {"date": p["start"].date().isoformat(), "time": p["start"],
                                                "tiles": [], "clouds": []})
        d["tiles"].append(p["name"].split("_")[5] if p["name"].count("_") >= 5 else p["name"])
        d["clouds"].append(float(p["attrs"].get("cloudCover") or 100))
    for d in days.values():
        d["cloud_mean"] = float(np.mean(d["clouds"]))
    return sorted(days.values(), key=lambda d: d["time"])


# ----------------------------------------------------------------------------- lưới UTM
def utm_epsg(lon, lat):
    return (32600 if lat >= 0 else 32700) + int((lon + 180) // 6) + 1


def make_grid(bbox, res=10.0):
    from rasterio.transform import from_origin
    from rasterio.warp import transform_bounds
    lon_c, lat_c = (bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2
    epsg = utm_epsg(lon_c, lat_c)
    x0, y0, x1, y1 = transform_bounds("EPSG:4326", f"EPSG:{epsg}", *bbox, densify_pts=21)
    x0, y0 = math.floor(x0 / res) * res, math.floor(y0 / res) * res
    x1, y1 = math.ceil(x1 / res) * res, math.ceil(y1 / res) * res
    W, H = int(round((x1 - x0) / res)), int(round((y1 - y0) / res))
    return {"epsg": epsg, "res": res, "x0": x0, "y1": y1, "width": W, "height": H,
            "transform": list(from_origin(x0, y1, res, res))[:6]}


def grid_profile(g, count, dtype, nodata):
    from rasterio.transform import Affine
    return {"driver": "GTiff", "crs": f"EPSG:{g['epsg']}", "transform": Affine(*g["transform"]),
            "width": g["width"], "height": g["height"], "count": count, "dtype": dtype, "nodata": nodata,
            "compress": "deflate", "tiled": True, "blockxsize": 256, "blockysize": 256, "BIGTIFF": "IF_SAFER"}


def chunks(g, max_px=MAX_PX):
    for r0 in range(0, g["height"], max_px):
        for c0 in range(0, g["width"], max_px):
            yield r0, c0, min(max_px, g["height"] - r0), min(max_px, g["width"] - c0)


def estimate_pu(g, n_bands, float32=False, s1_ortho=False):
    """Ước lượng Processing Unit theo quy tắc của Sentinel Hub (dataMask không tính)."""
    tot = 0.0
    for _, _, h, w in chunks(g):
        pu = max(0.01, h * w / 512 ** 2) * (n_bands / 3) * (2 if float32 else 1) * (2 if s1_ortho else 1)
        tot += max(0.005, pu)
    return tot


# ----------------------------------------------------------------------------- Process API
class SentinelHub:
    def __init__(self, client_id=None, client_secret=None):
        self.cid = client_id or os.environ.get("CDSE_CLIENT_ID")
        self.secret = client_secret or os.environ.get("CDSE_CLIENT_SECRET")
        if not (self.cid and self.secret):
            raise SystemExit("Thiếu CDSE_CLIENT_ID / CDSE_CLIENT_SECRET. Tạo OAuth client tại "
                             "https://shapps.dataspace.copernicus.eu/dashboard (User settings -> OAuth clients) "
                             "rồi đặt biến môi trường (PowerShell: $env:CDSE_CLIENT_ID='...').")
        self._tok, self._exp = None, 0.0

    def token(self):
        if self._tok is None or time.time() > self._exp - 60:
            body = urllib.parse.urlencode({"grant_type": "client_credentials", "client_id": self.cid,
                                           "client_secret": self.secret}).encode()
            d = json.loads(_request(TOKEN_URL, data=body,
                                    headers={"Content-Type": "application/x-www-form-urlencoded"}, timeout=60))
            self._tok, self._exp = d["access_token"], time.time() + float(d.get("expires_in", 600))
        return self._tok

    def process(self, payload) -> bytes:
        return _request(PROCESS_URL, data=json.dumps(payload).encode(),
                        headers={"Authorization": f"Bearer {self.token()}", "Content-Type": "application/json",
                                 "Accept": "image/tiff"})


EVAL_S1 = f"""//VERSION=3
function setup() {{
  return {{input: [{{bands: ["VV", "VH", "dataMask"]}}], output: {{bands: 2, sampleType: "UINT16"}}}};
}}
function enc(x) {{
  if (!(x > 0)) return 0;
  var v = Math.round((10 * Math.log(x) / Math.LN10 + {S1_DB_OFFSET}) * {S1_DB_SCALE});
  return Math.max(1, Math.min(65535, v));
}}
function evaluatePixel(s) {{
  if (s.dataMask == 0) return [0, 0];
  return [enc(s.VV), enc(s.VH)];
}}"""

S2_REF_BANDS = ["B03", "B04", "B08", "B11"]  # đủ cho MNDWI tham chiếu + ảnh màu giả, tốn ít PU hơn


def eval_s2(bands):
    """Evalscript S2 L2A: các băng DN (×10000, đã harmonize) + SCL ở băng cuối, UINT16, 0 = không dữ liệu."""
    zeros = str([0] * (len(bands) + 1))
    return """//VERSION=3
function setup() {
  return {input: [{bands: %s, units: "DN"}], output: {bands: %d, sampleType: "UINT16"}};
}
function evaluatePixel(s) {
  if (s.dataMask == 0) return %s;
  return [%s, s.SCL];
}""" % (json.dumps(list(bands) + ["SCL", "dataMask"]), len(bands) + 1, zeros, ", ".join(f"s.{b}" for b in bands))


def s1_data(start: datetime, end: datetime, orbit_dir):
    df = {"timeRange": {"from": _iso(start - timedelta(minutes=30)), "to": _iso(end + timedelta(minutes=30))},
          "acquisitionMode": "IW", "polarization": "DV", "resolution": "HIGH", "mosaickingOrder": "mostRecent"}
    if orbit_dir:
        df["orbitDirection"] = orbit_dir
    return {"type": "sentinel-1-grd", "dataFilter": df,
            "processing": {"backCoeff": "SIGMA0_ELLIPSOID", "orthorectify": True, "demInstance": "COPERNICUS_30",
                           "speckleFilter": {"type": "NONE"}}}


def s2_data(day: str, max_cloud=100):
    d0 = datetime.fromisoformat(day).replace(tzinfo=timezone.utc)
    return {"type": "sentinel-2-l2a",
            "dataFilter": {"timeRange": {"from": _iso(d0), "to": _iso(d0 + timedelta(days=1) - timedelta(seconds=1))},
                           "maxCloudCoverage": max_cloud, "mosaickingOrder": "leastCC"},
            "processing": {"harmonizeValues": True}}


def fetch_grid(sh: SentinelHub, g, data, evalscript, n_bands, dtype, log=print):
    """Ghép các yêu cầu ≤2500 px thành một mảng (n_bands, H, W) trên lưới g."""
    from rasterio.io import MemoryFile
    out = np.zeros((n_bands, g["height"], g["width"]), dtype)
    crs = f"http://www.opengis.net/def/crs/EPSG/0/{g['epsg']}"
    parts = list(chunks(g))
    for i, (r0, c0, h, w) in enumerate(parts, 1):
        bx0 = g["x0"] + c0 * g["res"]
        by1 = g["y1"] - r0 * g["res"]
        payload = {"input": {"bounds": {"bbox": [bx0, by1 - h * g["res"], bx0 + w * g["res"], by1],
                                        "properties": {"crs": crs}}, "data": [data]},
                   "output": {"width": w, "height": h,
                              "responses": [{"identifier": "default", "format": {"type": "image/tiff"}}]},
                   "evalscript": evalscript}
        raw = sh.process(payload)
        with MemoryFile(raw) as mf, mf.open() as src:
            arr = src.read()
        if arr.shape != (n_bands, h, w):
            raise RuntimeError(f"Kích thước trả về {arr.shape} khác yêu cầu {(n_bands, h, w)}")
        out[:, r0:r0 + h, c0:c0 + w] = arr
        log(f"      mảnh {i}/{len(parts)} ({w}x{h})")
    return out


def decode_s1(u16: np.ndarray) -> np.ndarray:
    db = u16.astype(np.float32) / S1_DB_SCALE - S1_DB_OFFSET
    db[u16 == 0] = np.nan
    return db


# ----------------------------------------------------------------------------- lớp phụ trợ (đọc COG từ xa)
JRC_URL = ("https://storage.googleapis.com/global-surface-water/downloads2021/occurrence/"
           "occurrence_{lon}{ew}_{lat}{ns}v1_4_2021.tif")
WC_URL = ("https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/"
          "ESA_WorldCover_10m_2021_v200_{ns}{lat:02d}{ew}{lon:03d}_Map.tif")
# ESA WorldCover: 10 cây gỗ, 20 cây bụi, 30 cỏ, 40 đất canh tác (lúa), 50 xây dựng, 60 đất trống,
#                 70 tuyết, 80 mặt nước thường xuyên, 90 đất ngập nước, 95 rừng ngập mặn, 100 rêu/địa y
WC_CLASSES = {10: "cay_go", 20: "cay_bui", 30: "co", 40: "dat_canh_tac", 50: "xay_dung", 60: "dat_trong",
              80: "mat_nuoc", 90: "dat_ngap_nuoc", 95: "rung_ngap_man"}


def _tiles(bbox, step, ref):
    """Các ô lưới step° phủ bbox; ref='top' (JRC: tên theo góc trên-trái) hoặc 'bottom' (WorldCover)."""
    w, s, e, n = bbox
    lons = range(int(math.floor(w / step) * step), int(math.ceil(e / step) * step), step)
    lats = range(int(math.floor(s / step) * step), int(math.ceil(n / step) * step), step)
    for lo in lons:
        for la in lats:
            yield lo, (la + step if ref == "top" else la)


def ancillary_urls(bbox):
    jrc = [JRC_URL.format(lon=abs(lo), ew="E" if lo >= 0 else "W", lat=abs(la), ns="N" if la >= 0 else "S")
           for lo, la in _tiles(bbox, 10, "top")]
    wc = [WC_URL.format(lon=abs(lo), ew="E" if lo >= 0 else "W", lat=abs(la), ns="N" if la >= 0 else "S")
          for lo, la in _tiles(bbox, 3, "bottom")]
    return {"jrc_occurrence": jrc, "worldcover": wc}


def warp_to_grid(urls, g, nodata_src, fill):
    """Đọc (các) COG từ xa qua /vsicurl/ và chiếu về lưới g (nearest). Trả về uint8."""
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.warp import reproject
    from rasterio.transform import Affine
    dst = np.full((g["height"], g["width"]), fill, np.uint8)
    for u in urls:
        tmp = np.full_like(dst, fill)
        with rasterio.open("/vsicurl/" + u) as src:
            reproject(rasterio.band(src, 1), tmp, src_nodata=nodata_src, dst_nodata=fill,
                      dst_transform=Affine(*g["transform"]), dst_crs=f"EPSG:{g['epsg']}",
                      resampling=Resampling.nearest)
        dst = np.where(dst == fill, tmp, dst)
    return dst
