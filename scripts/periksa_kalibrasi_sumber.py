"""Audit baca-saja COG/JP2 publik dan stack lokal. --online memperbarui bukti sumber.

Jalankan dari folder proyek dengan python -m scripts.periksa_kalibrasi_sumber.
Tanpa --online, gunakan bukti sumber yang sudah disimpan dan cek ulang TIFF lokal.
"""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.windows import Window, from_bounds

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "hasil/pemeriksaan_data/verifikasi_reflektansi_sumber.json"
KEYS = ["blue", "green", "red", "nir", "swir16", "swir22"]
TOLERANCE = 2e-7


def read_catalog():
    scenes = {}
    for year in (2025, 2026):
        path = ROOT / f"arsip/eksplorasi_citra/catalog_comparison_{year}.json"
        for scene in json.loads(path.read_text(encoding="utf-8"))["features"]:
            scenes[scene["id"]] = scene
    return scenes


def https_href(href):
    if href.startswith("s3://"):
        bucket, key = href[5:].split("/", 1)
        return f"https://{bucket}.s3.amazonaws.com/{key}"
    return href


def collect_source_evidence():
    catalog = read_catalog()
    result = {"checked_at_utc": datetime.now(timezone.utc).isoformat(), "scenes": {}}
    for meta_path in sorted((ROOT / "dataset/citra_satelit").glob("*_metadata.json")):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        prefix = meta_path.name.removesuffix("_metadata.json")
        scene = catalog[meta["product_id"]]
        print("Membaca sumber", prefix, flush=True)
        with rasterio.open(meta_path.with_name(prefix + "_multiband.tif")) as local:
            rows = [int(local.height * f) for f in (0.25, 0.5, 0.75)]
            cols = [int(local.width * f) for f in (0.25, 0.5, 0.75)]
            positions = [(r, c) for r in rows for c in cols]
            xy = [local.xy(r, c) for r, c in positions]
            points = [{"row": r, "col": c, "x_utm": float(x), "y_utm": float(y), "cog_dn": []}
                      for (r, c), (x, y) in zip(positions, xy)]
            urls = {}
            for b, key in enumerate(KEYS):
                url = https_href(scene["assets"][key]["href"])
                urls[key] = url
                with rasterio.open(url) as src:
                    if b < 4:
                        values = [int(v[0]) for v in src.sample(xy)]
                    else:
                        # Identik dengan penyelarasan SWIR pada stack lama,
                        # termasuk pembulatan DN UInt16 oleh rasterio/GDAL.
                        win = from_bounds(*local.bounds, src.transform)
                        aligned = src.read(1, window=win,
                                           out_shape=(local.height, local.width),
                                           resampling=Resampling.bilinear)
                        values = [int(aligned[r, c]) for r, c in positions]
                for point, value in zip(points, values):
                    point["cog_dn"].append(value)
            jp2_samples = []
            reference_idx = next((i for i in [4, 0, 1, 2, 3, 5, 6, 7, 8]
                                  if points[i]["cog_dn"][2] > 1 and points[i]["cog_dn"][3] > 1), None)
            if reference_idx is None:
                raise RuntimeError("Tidak tersedia titik merah/NIR tanpa clipping untuk audit JP2")
            x, y = xy[reference_idx]
            for index, key in ((2, "red"), (3, "nir")):
                url = https_href(scene["assets"][key + "-jp2"]["href"])
                with rasterio.open(url) as src:
                    r, c = src.index(x, y)
                    jp2 = int(src.read(1, window=Window(c, r, 1, 1))[0, 0])
                cog = points[reference_idx]["cog_dn"][index]
                if not (cog > 1 and jp2 - cog == 1000):
                    raise RuntimeError(f"Riwayat offset berbeda pada {prefix} {key}")
                jp2_samples.append({"band": key, "jp2_dn": jp2, "cog_dn": cog,
                                    "jp2_minus_cog": jp2 - cog, "url": url,
                                    "row": positions[reference_idx][0], "col": positions[reference_idx][1]})
            result["scenes"][prefix] = {
                "product_id": scene["id"], "points": points, "cog_urls": urls,
                "grid": {"shape": list(local.shape), "transform": list(local.transform)[:6], "crs": str(local.crs)},
                "jp2_samples": jp2_samples,
                "item_boa_offset_applied": scene["properties"].get("earthsearch:boa_offset_applied"),
                "conclusion": "COG sudah dikurangi 1000 DN; SR = COG * 0.0001",
            }
    return result


def check_local(evidence):
    results = {}
    for prefix, scene in evidence["scenes"].items():
        path = ROOT / "dataset/citra_satelit" / (prefix + "_multiband.tif")
        meta = json.loads(path.with_name(prefix + "_metadata.json").read_text(encoding="utf-8"))
        if meta["product_id"] != scene["product_id"]:
            raise RuntimeError("Bukti sumber tidak cocok dengan produk lokal")
        errors, pending_errors = [], []
        with rasterio.open(path) as src:
            if "grid" in scene and (list(src.shape) != scene["grid"]["shape"] or list(src.transform)[:6] != scene["grid"]["transform"]):
                raise RuntimeError("Grid berubah; perbarui pemeriksaan sumber dengan --online")
            for point in scene["points"]:
                dn = np.array(point["cog_dn"], dtype=np.float64)
                local = src.read(window=Window(point["col"], point["row"], 1, 1))[:6, 0, 0]
                expected = dn * 0.0001
                valid = (dn > 0) & (dn < 65535) & np.isfinite(local) & (local != src.nodata)
                errors.extend(np.abs(local[valid] - expected[valid]).tolist())
                pending_errors.extend(np.abs(local[valid] + 0.1 - expected[valid]).tolist())
        if not errors:
            raise RuntimeError("Sampel sumber yang valid tidak tersedia")
        max_error = max(errors)
        pending_error = max(pending_errors)
        if max_error <= TOLERANCE:
            status = "pass"
        elif pending_error <= TOLERANCE:
            status = "duplicate_offset_confirmed"
        else:
            status = "fail_other_difference"
        results[prefix] = {"status": status, "n_band_samples": len(errors),
                           "max_abs_error_sr": max_error,
                           "max_abs_error_if_add_0_1": pending_error}
    evidence["local_validation"] = results
    evidence["local_checked_at_utc"] = datetime.now(timezone.utc).isoformat()
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    temp = REPORT.with_suffix(".tmp")
    temp.write_text(json.dumps(evidence, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temp.replace(REPORT)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--online", action="store_true")
    args = parser.parse_args()
    if args.online:
        with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
                          CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif,.jp2",
                          GDAL_HTTP_TIMEOUT=30, GDAL_HTTP_MAX_RETRY=0):
            evidence = collect_source_evidence()
    else:
        evidence = json.loads(REPORT.read_text(encoding="utf-8"))
    results = check_local(evidence)
    print(json.dumps(results, indent=2))
    if any(r["status"] == "fail_other_difference" for r in results.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
