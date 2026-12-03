"""Utilitas pengunduhan citra Sentinel-2 L2A (7-band GeoTIFF) via AWS Earth Search STAC API.

Contoh penggunaan:
    python -m src.unduh_sentinel2 --nama jatigede --bbox 108.05 -6.95 108.15 -6.85 --mulai 2026-01-01 --akhir 2026-10-31
"""

from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path
from typing import List

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import transform_bounds
from rasterio.windows import from_bounds

STAC_URL = "https://earth-search.aws.element84.com/v1/search"
BAND_KEYS = ["blue", "green", "red", "nir", "swir16", "swir22", "scl"]


def cari_citra_stac(bbox: List[float], tanggal_mulai: str, tanggal_akhir: str, maks_awan: float = 20.0) -> List[dict]:
    """Mencari daftar produk Sentinel-2 L2A pada area dan rentang tanggal tertentu."""
    payload = json.dumps(
        {
            "collections": ["sentinel-2-l2a"],
            "bbox": bbox,
            "datetime": f"{tanggal_mulai}T00:00:00Z/{tanggal_akhir}T23:59:59Z",
            "limit": 30,
            "query": {"eo:cloud_cover": {"lte": maks_awan}},
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        STAC_URL,
        data=payload,
        headers={"Content-Type": "application/json", "User-Agent": "Mozilla/5.0"},
    )
    with urllib.request.urlopen(req, timeout=25) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    feats = data.get("features", [])
    feats.sort(key=lambda f: f["properties"].get("eo:cloud_cover", 100.0))
    return feats


def unduh_stack_geotiff(scene: dict, bbox: List[float], path_keluaran: Path) -> bool:
    """Mengunduh potongan 7 band Sentinel-2 (B2, B3, B4, B8, B11, B12, SCL) pada grid 10 m."""
    assets = scene["assets"]
    if not all(k in assets for k in BAND_KEYS):
        return False

    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_TIMEOUT=30, GDAL_HTTP_MAX_RETRY=2):
        with rasterio.open(assets["nir"]["href"]) as src_b8:
            crs_ref = src_b8.crs
            trans_ref = src_b8.transform
            w, s, e, n = transform_bounds("EPSG:4326", crs_ref, *bbox)
            w, e = np.floor(w / 10.0) * 10.0, np.ceil(e / 10.0) * 10.0
            s, n = np.floor(s / 10.0) * 10.0, np.ceil(n / 10.0) * 10.0
            win_b8 = from_bounds(w, s, e, n, trans_ref).round_offsets().round_lengths()
            out_h, out_w = int(win_b8.height), int(win_b8.width)
            sub_transform = rasterio.windows.transform(win_b8, trans_ref)
            raw_b8 = src_b8.read(1, window=win_b8, boundless=True, fill_value=0)
            if np.mean(raw_b8 > 0) < 0.80:
                return False

        def baca_band(kunci: str, metode: Resampling = Resampling.nearest) -> np.ndarray:
            with rasterio.open(assets[kunci]["href"]) as src:
                return src.read(
                    1,
                    window=from_bounds(w, s, e, n, src.transform),
                    out_shape=(out_h, out_w),
                    resampling=metode,
                    boundless=True,
                    fill_value=0,
                )

        raw_bands = [
            baca_band("blue"),
            baca_band("green"),
            baca_band("red"),
            raw_b8,
            baca_band("swir16", Resampling.bilinear),
            baca_band("swir22", Resampling.bilinear),
        ]
        raw_scl = baca_band("scl", Resampling.nearest)

    sr_stack = np.full((6, out_h, out_w), -9999.0, dtype=np.float32)
    for i, band in enumerate(raw_bands):
        valid = (band > 0) & (band < 65535)
        sr_stack[i] = np.where(valid, band.astype(np.float64) * 0.0001, -9999.0).astype(np.float32)

    scl_band = np.where(raw_scl > 0, raw_scl, -9999.0).astype(np.float32)[None, ...]
    full_stack = np.concatenate([sr_stack, scl_band], axis=0)

    path_keluaran.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "driver": "GTiff",
        "dtype": "float32",
        "nodata": -9999.0,
        "width": out_w,
        "height": out_h,
        "count": 7,
        "crs": crs_ref,
        "transform": sub_transform,
        "compress": "lzw",
    }
    with rasterio.open(path_keluaran, "w", **meta) as dst:
        dst.write(full_stack)
        dst.update_tags(product_id=scene["id"], cloud_cover=str(scene["properties"].get("eo:cloud_cover", "")))
        for idx, desc in enumerate(["B2", "B3", "B4", "B8", "B11", "B12", "SCL"], start=1):
            dst.set_band_description(idx, desc)
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nama", required=True, help="Nama singkat waduk untuk awalan file")
    parser.add_argument("--bbox", nargs=4, type=float, required=True, metavar=("WEST", "SOUTH", "EAST", "NORTH"))
    parser.add_argument("--mulai", default="2025-01-01", help="Tanggal mulai (YYYY-MM-DD)")
    parser.add_argument("--akhir", default="2026-10-31", help="Tanggal akhir (YYYY-MM-DD)")
    parser.add_argument("--maks-awan", type=float, default=20.0, help="Batas maksimum persentase awan")
    parser.add_argument("--keluaran", type=Path, default=Path("input_citra"), help="Folder tujuan file .tif")
    args = parser.parse_args()

    scenes = cari_citra_stac(args.bbox, args.mulai, args.akhir, args.maks_awan)
    if not scenes:
        print("Tidak ditemukan citra Sentinel-2 sesuai kriteria.")
        return

    for sc in scenes:
        tgl = sc["properties"]["datetime"][:10].replace("-", "")
        cc = int(round(float(sc["properties"].get("eo:cloud_cover", 0))))
        target = args.keluaran / f"{args.nama}_{tgl}_cc{cc}.tif"
        print(f"Mengunduh {sc['id']} (awan {cc}%) -> {target}...")
        if unduh_stack_geotiff(sc, args.bbox, target):
            print("Berhasil diunduh:", target)
            return
    print("Semua kandidat scene terpotong batas tile. Coba ubah rentang tanggal atau bbox.")


if __name__ == "__main__":
    main()
