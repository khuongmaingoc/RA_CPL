"""Suy luận trên cảnh Sentinel-1 lớn và xuất sản phẩm cho WebAtlas:
GeoTIFF xác suất nước, mặt nạ nước, thống kê diện tích theo đơn vị hành chính, (tuỳ chọn) vector hoá."""
from __future__ import annotations

import math

import numpy as np
import torch

from .data.common import s1_to_input

R_EARTH_KM = 6371.0088


def read_s1(path, scale="auto", bands=(1, 2)):
    import rasterio
    with rasterio.open(path) as src:
        arr = src.read(list(bands)).astype(np.float32)
        profile = src.profile.copy()
        nod = src.nodata
    if nod is not None and not (isinstance(nod, float) and math.isnan(nod)):
        arr[arr == nod] = np.nan
    fin = arr[np.isfinite(arr)]
    if scale == "linear" or (scale == "auto" and fin.size and np.nanmedian(fin) > 0 and np.nanmedian(fin) < 1.5):
        arr = np.where(arr > 0, 10 * np.log10(np.clip(arr, 1e-6, None)), np.nan).astype(np.float32)
    return arr, profile


def read_aligned(path, profile, band=1, resampling="nearest"):
    """Đọc một raster khác (JRC, ...) và nội suy về lưới của ảnh S1."""
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.vrt import WarpedVRT
    with rasterio.open(path) as src, WarpedVRT(src, crs=profile["crs"], transform=profile["transform"],
                                               width=profile["width"], height=profile["height"],
                                               resampling=getattr(Resampling, resampling)) as vrt:
        return vrt.read(band).astype(np.float32)


def write_tif(path, arr, profile, dtype, nodata, overviews=True):
    import rasterio
    from rasterio.enums import Resampling
    p = profile.copy()
    p.update(driver="GTiff", count=1, dtype=dtype, nodata=nodata, compress="deflate", tiled=True,
             blockxsize=256, blockysize=256, BIGTIFF="IF_SAFER")
    with rasterio.open(path, "w", **p) as dst:
        dst.write(arr.astype(dtype), 1)
        if overviews:
            dst.build_overviews([2, 4, 8, 16], Resampling.average if dtype == "float32" else Resampling.nearest)
            dst.update_tags(ns="rio_overview", resampling="average")


def _window(n, tile, step):
    if n <= tile:
        return [0]
    pos = list(range(0, n - tile + 1, step))
    if pos[-1] != n - tile:
        pos.append(n - tile)
    return pos


@torch.no_grad()
def sliding_window_predict(model, s1_db, device, tile=512, overlap=64, batch=4, amp=True):
    """Trả về xác suất nước (H,W) float32 (NaN ở nodata), ghép mềm bằng cửa sổ cosine."""
    x, valid = s1_to_input(s1_db)
    C, H, W = x.shape
    pad_h, pad_w = max(0, tile - H), max(0, tile - W)
    if pad_h or pad_w:
        x = np.pad(x, ((0, 0), (0, pad_h), (0, pad_w)), mode="reflect")
    Hp, Wp = x.shape[1:]
    t = min(tile, Hp, Wp)
    step = max(1, t - overlap)
    win1d = np.hanning(t + 2)[1:-1].astype(np.float32)
    win = np.outer(win1d, win1d) + 1e-3
    acc = np.zeros((Hp, Wp), np.float32)
    wsum = np.zeros((Hp, Wp), np.float32)
    coords = [(y, xx) for y in _window(Hp, t, step) for xx in _window(Wp, t, step)]
    model.eval()
    for i in range(0, len(coords), batch):
        cs = coords[i:i + batch]
        xb = torch.from_numpy(np.stack([x[:, y:y + t, xx:xx + t] for y, xx in cs])).to(device)
        with torch.autocast(device.type, enabled=amp and device.type == "cuda"):
            pb = torch.sigmoid(model(xb).float())[:, 0].cpu().numpy()
        for (y, xx), pr in zip(cs, pb):
            acc[y:y + t, xx:xx + t] += pr * win
            wsum[y:y + t, xx:xx + t] += win
    prob = (acc / np.maximum(wsum, 1e-6))[:H, :W]
    prob[~valid] = np.nan
    return prob


def pixel_area_km2(transform, crs, height):
    """Diện tích pixel (km²) theo từng hàng, shape (H,1). Hỗ trợ CRS địa lý và CRS phẳng."""
    if crs is not None and crs.is_geographic:
        a, e, f = abs(transform.a), transform.e, transform.f
        lat_top = f + np.arange(height) * e
        lat_bot = lat_top + e
        rad = np.pi / 180
        area = R_EARTH_KM ** 2 * (a * rad) * np.abs(np.sin(lat_top * rad) - np.sin(lat_bot * rad))
        return area[:, None].astype(np.float64)
    unit = 1.0
    try:
        unit = crs.linear_units_factor[1]
    except Exception:  # noqa: BLE001
        pass
    px = abs(transform.a * transform.e) * unit ** 2 / 1e6
    return np.full((height, 1), px, np.float64)


def zonal_area(admin_path, name_field, profile, layers: dict, valid, id_field=None):
    """layers: {tên_cột: mảng (H,W) giá trị 0..1 (mặt nạ hoặc xác suất)} -> GeoDataFrame EPSG:4326."""
    import geopandas as gpd
    from rasterio import features, windows

    transform, crs, H, W = profile["transform"], profile["crs"], profile["height"], profile["width"]
    gdf = gpd.read_file(admin_path)
    gdf_r = gdf.to_crs(crs)
    area = pixel_area_km2(transform, crs, H)
    full = windows.Window(0, 0, W, H)
    rows = []
    for i, geom in enumerate(gdf_r.geometry):
        rec = {"name": str(gdf.iloc[i][name_field]) if name_field in gdf.columns else str(i)}
        if id_field and id_field in gdf.columns:
            rec["admin_id"] = gdf.iloc[i][id_field]
        try:
            win = windows.from_bounds(*geom.bounds, transform=transform).round_offsets().round_lengths()
            win = win.intersection(full)
        except Exception:  # noqa: BLE001 - polygon nằm ngoài ảnh
            win = None
        if win is None or win.width == 0 or win.height == 0:
            rec.update({"covered_km2": 0.0, **{k: 0.0 for k in layers}})
            rows.append(rec)
            continue
        r0, c0, h, w = int(win.row_off), int(win.col_off), int(win.height), int(win.width)
        inside = features.geometry_mask([geom], out_shape=(h, w), transform=windows.transform(win, transform),
                                        invert=True)
        a = area[r0:r0 + h] * np.ones((1, w))
        v = valid[r0:r0 + h, c0:c0 + w] & inside
        rec["admin_km2"] = float((a * inside).sum())
        rec["covered_km2"] = float((a * v).sum())
        for k, lay in layers.items():
            rec[k] = float(np.nansum(lay[r0:r0 + h, c0:c0 + w] * a * v))
        rec["coverage_frac"] = rec["covered_km2"] / max(1e-9, rec["admin_km2"])
        rows.append(rec)
    out = gpd.GeoDataFrame(rows, geometry=gdf.geometry.values, crs=gdf.crs).to_crs("EPSG:4326")
    return out


def vectorize(mask, profile, min_area_km2=0.001, simplify_m=10.0):
    import geopandas as gpd
    from rasterio import features
    from shapely.geometry import shape
    geoms = [shape(g) for g, v in features.shapes(mask.astype(np.uint8), mask=mask.astype(bool),
                                                  transform=profile["transform"]) if v == 1]
    if not geoms:
        return None
    g = gpd.GeoDataFrame(geometry=geoms, crs=profile["crs"])
    gm = g.to_crs(g.estimate_utm_crs())
    gm["area_km2"] = gm.area / 1e6
    gm = gm[gm["area_km2"] >= min_area_km2]
    gm["geometry"] = gm.simplify(simplify_m)
    return gm.to_crs("EPSG:4326")
