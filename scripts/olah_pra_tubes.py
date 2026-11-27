"""Perbaikan reflektansi terverifikasi, tampilan, mask SCL dan NDVI/FAI empat citra.

Jalankan python pipeline_pcd.py atau python -m scripts.olah_pra_tubes.
Tanpa pelatihan ML, perubahan label atau penetapan domain waduk otomatis.
"""
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import rasterio
from rasterio.features import rasterize
from rasterio.warp import transform_geom
from PIL import Image, ImageDraw, ImageFont

from pipeline_pcd import build_quality_masks, compute_ndvi_and_fai, FAI_K_NOMINAL
from scripts.periksa_kalibrasi_sumber import REPORT, check_local

ROOT = Path(__file__).resolve().parents[1]
STATE = "cog_scaled_v1"
NODATA = -9999.0


def save_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def digest(data):
    return hashlib.sha256(np.ascontiguousarray(data).tobytes()).hexdigest()


def correct_stack(path, evidence):
    meta_path = path.with_name(path.name.replace("_multiband.tif", "_metadata.json"))
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    prefix = path.name.removesuffix("_multiband.tif")
    proof = evidence["scenes"][prefix]
    if proof["product_id"] != meta["product_id"]:
        raise RuntimeError("Identitas produk berbeda dengan bukti sumber")
    with rasterio.open(path) as src:
        tags, profile, descriptions = src.tags(), src.profile, src.descriptions
        scaled_already = tags.get("pcd_reflectance_state") == STATE
        data = src.read()
    if not scaled_already:
        if meta.get("quality_status") != "needs_reflectance_offset_correction":
            raise RuntimeError(f"Status konversi belum dikenali untuk {prefix}")
        if evidence["local_validation"][prefix]["status"] != "duplicate_offset_confirmed":
            raise RuntimeError(f"Offset ganda belum dibuktikan untuk {prefix}")
        before_scl_hash = digest(data[6])
        optical = data[:6]
        valid = np.isfinite(optical) & (optical != NODATA)
        nodata_hash = digest(~valid)
        previous_values = optical[valid].copy()
        before_hash = hashlib.sha256(path.read_bytes()).hexdigest()
        optical[valid] = (optical[valid].astype(np.float64) + 0.1).astype(np.float32)
        max_error = float(np.max(np.abs(optical[valid].astype(np.float64)
                                        - previous_values.astype(np.float64) - 0.1)))
        if digest(data[6]) != before_scl_hash or digest(~(np.isfinite(optical) & (optical != NODATA))) != nodata_hash:
            raise RuntimeError("SCL atau lokasi nodata berubah saat koreksi")
        temporary = path.with_suffix(".tmp.tif")
        correction = {"method": "Tambah 0.1 hanya pada enam band optik valid",
                      "before_tiff_sha256": before_hash,
                      "scl_sha256_unchanged": before_scl_hash,
                      "optical_invalid_mask_sha256_unchanged": nodata_hash,
                      "n_corrected_band_pixels": int(valid.sum()),
                      "max_rounding_error_sr": max_error,
                      "source_evidence": str(REPORT.relative_to(ROOT)).replace("\\", "/"),
                      "corrected_at_utc": datetime.now(timezone.utc).isoformat()}
        with rasterio.open(temporary, "w", **profile) as dst:
            dst.write(data)
            dst.update_tags(**tags, pcd_reflectance_state=STATE,
                            pcd_correction_record=json.dumps(correction))
            for i, description in enumerate(descriptions, 1):
                if description:
                    dst.set_band_description(i, description)
        # Baca ulang berkas sementara sebelum mengganti satu berkas acuan.
        with rasterio.open(temporary) as verify:
            if not np.array_equal(verify.read(), data, equal_nan=True):
                raise RuntimeError("Verifikasi penulisan GeoTIFF gagal")
        # OneDrive/antivirus dapat menahan handle sesaat pada Windows.
        for attempt in range(5):
            try:
                temporary.replace(path)
                break
            except PermissionError:
                if attempt == 4:
                    raise
                time.sleep(0.25 * (attempt + 1))
    else:
        correction = json.loads(tags["pcd_correction_record"])
    meta.update({"scale_formula": "rho = COG_DN * 0.0001 (DN 0 masked; BOA offset already applied in COG)",
                 "quality_status": "calibrated_expanded_roi_domain_candidate_labels_pending",
                 "quality_note": "Reflektansi mengikuti audit COG/JP2. Domain kartografis kandidat dan label campuran belum final.",
                 "reflectance_correction": correction})
    save_json(meta_path, meta)
    return meta


def write_raster(path, array, profile, names, nodata, **tags):
    path.parent.mkdir(parents=True, exist_ok=True)
    profile = profile.copy()
    profile.update(count=array.shape[0], dtype=str(array.dtype), nodata=nodata, compress="lzw")
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(array)
        dst.update_tags(**tags)
        for i, name in enumerate(names, 1):
            dst.set_band_description(i, name)


def stretch(channels, valid):
    rgb = np.zeros((*valid.shape, 3), dtype=np.uint8)
    for c, band in enumerate(channels):
        values = band[valid]
        if values.size:
            low, high = np.percentile(values, [1.5, 98.5])
            intensity = np.clip((band - low) / max(high - low, 1e-6), 0, 1)
            rgb[..., c] = np.where(valid, np.nan_to_num(intensity) * 255, 0).astype(np.uint8)
    return rgb


def colour_index(array, low, high):
    finite = np.isfinite(array)
    t = np.clip(np.nan_to_num((array - low) / (high - low)), 0, 1)
    anchors = np.array([[35, 55, 150], [30, 175, 170], [245, 230, 100], [45, 135, 45]])
    out = np.stack([np.interp(t, [0, 1/3, 2/3, 1], anchors[:, c]) for c in range(3)], axis=-1).astype(np.uint8)
    out[~finite] = (24, 24, 24)
    return out


def font(size):
    for path in ("C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/segoeui.ttf"):
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def sheet(panels, title, footer, output, cols=3):
    width, height = 440, 460
    rows = (len(panels) + cols - 1) // cols
    canvas = Image.new("RGB", (width * cols, 80 + rows * height + 85), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((15, 12), title, fill="black", font=font(23))
    for i, (label, rgb) in enumerate(panels):
        x, y = (i % cols) * width, 65 + (i // cols) * height
        draw.text((x + 10, y), label, fill="black", font=font(17))
        im = Image.fromarray(rgb)
        im.thumbnail((width - 20, height - 45))
        canvas.paste(im, (x + (width - im.width) // 2, y + 32))
    draw.multiline_text((15, 80 + rows * height), footer, fill="black", font=font(16), spacing=5)
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output)


def process_stack(path, meta):
    from scripts.domain_waduk import domain_on_grid, load_boundary
    prefix = path.name.removesuffix("_multiband.tif")
    with rasterio.open(path) as src:
        data, profile = src.read(), src.profile
        if src.count != 7 or str(src.crs) != "EPSG:32748" or src.res != (10, 10):
            raise RuntimeError("Grid atau jumlah band tidak sesuai spesifikasi")
        domain, _ = domain_on_grid(load_boundary(meta["reservoir"]), src)
        inside_domain = domain[0].astype(bool)
    sr, scl = data[:6].transpose(1, 2, 0), data[6]
    masks = build_quality_masks(sr, scl, buffer_pixels=2)
    valid_source = np.all(np.isfinite(sr) & (sr != NODATA), axis=-1)
    if np.any(masks["valid_strict"] & ~masks["valid_diag"]):
        raise RuntimeError("Mask ketat harus subset mask diagnostik")
    quality_names = ["valid_strict", "valid_diag", "flag_shadow_scl3", "flag_cirrus_scl10", "flag_buffer20m"]
    quality = np.stack([masks[k] for k in quality_names] + [valid_source]).astype(np.uint8)
    quality_names.append("valid_source_six_optical_bands")
    write_raster(ROOT / f"hasil/mask_kualitas/{prefix}_mask_kualitas.tif", quality,
                 profile, quality_names, 255, meaning="0 false, 1 true; bukan kelas permukaan",
                 buffer_radius_m="20", glint_detection="not_implemented")
    ndvi, fai, invalid_denominator = compute_ndvi_and_fai(data[2], data[3], data[4])
    # Domain OSM tetap kandidat: konflik genangan/tanggal belum diselesaikan.
    # Simpan indeks ROI agar perairan di luar peta tidak hilang dari review.
    indices = np.stack([np.where(masks[mode] & np.isfinite(a), a, NODATA)
                        for mode in ("valid_strict", "valid_diag") for a in (ndvi, fai)]).astype(np.float32)
    write_raster(ROOT / f"hasil/indeks_spektral/{prefix}_ndvi_fai.tif", indices, profile,
                 ["NDVI_strict", "FAI_strict", "NDVI_diagnostic", "FAI_diagnostic"], NODATA,
                 FAI_k=str(FAI_K_NOMINAL), domain="rectangular_ROI_includes_land_candidate_domain_not_applied",
                 interpretation="indices_only_not_four_class_segmentation")
    rgb = stretch([data[2], data[1], data[0]], valid_source)
    fc = stretch([data[3], data[2], data[1]], valid_source)
    swir = stretch([data[5], data[4], data[2]], valid_source)
    out = ROOT / "hasil/tampilan_citra"
    out.mkdir(parents=True, exist_ok=True)
    for suffix, image in (("rgb", rgb), ("falsecolor", fc), ("swir", swir)):
        Image.fromarray(image).save(out / f"{prefix}_{suffix}_tampilan.png")
    # Tetap gunakan peregangan yang sama pada sebelum/sesudah mask.
    strict_rgb = rgb.copy()
    strict_rgb[~masks["valid_strict"]] = (24, 24, 24)
    diag_rgb = rgb.copy()
    diag_rgb[~masks["valid_diag"]] = (24, 24, 24)
    quality_rgb = np.full_like(rgb, (24, 24, 24))
    quality_rgb[masks["valid_diag"]] = (235, 170, 50)
    quality_rgb[masks["valid_strict"]] = (50, 155, 190)
    counts = {key: int(np.count_nonzero(masks[key])) for key in quality_names[:-1]}
    total = int(scl.size)
    pct = 100 * counts["valid_strict"] / total
    d_pct = 100 * counts["valid_diag"] / total
    # Skala warna tetap lintas citra; nilai GeoTIFF tidak dipotong ke skala PNG.
    panels = [("RGB sebelum mask", rgb), (f"RGB ketat ({pct:.2f}% ROI)", strict_rgb),
              (f"RGB diagnostik ({d_pct:.2f}% ROI)", diag_rgb),
              ("Kualitas: biru ketat, kuning diag saja", quality_rgb),
              ("NDVI ketat [-1, 1]", colour_index(np.where(masks["valid_strict"], ndvi, np.nan), -1, 1)),
              ("FAI ketat [-0.05, 0.15]", colour_index(np.where(masks["valid_strict"], fai, np.nan), -.05, .15))]
    sheet(panels, f"{meta['reservoir']} | {meta['target_date']} | Pra-tubes",
          "Penyebut persentase = seluruh kotak citra, termasuk daratan. Hitam = dikeluarkan.\n"
          "NDVI/FAI mencakup ROI. Batas OSM kandidat dipisahkan untuk review. Belum peta empat kelas.",
          ROOT / f"hasil/pra_tubes/{prefix}_ringkasan.png")
    stats = {}
    for name, array in (("NDVI", ndvi), ("FAI", fai)):
        values = array[masks["valid_strict"] & np.isfinite(array)]
        stats[name] = {"n_valid": int(values.size), "min": float(values.min()) if values.size else None,
                       "p05_p50_p95": np.percentile(values, [5, 50, 95]).tolist() if values.size else None,
                       "max": float(values.max()) if values.size else None}
    return {"prefix": prefix, "reservoir": meta["reservoir"], "date": meta["target_date"],
            "total_roi_pixels": total, "counts": counts, "valid_source_pixels": int(valid_source.sum()),
            "strict_roi_pct": pct, "diagnostic_roi_pct": d_pct,
            "strict_valid_area_km2_including_land": counts["valid_strict"] * .0001,
            "ndvi_invalid_denominator_source_pixels": invalid_denominator, "index_statistics": stats,
            "index_domain_pixels": int(inside_domain.sum()),
            "domain_status": "OSM_cartographic_candidate_with_edge_flags", "four_class_segmentation_status": "not_run"}, strict_rgb


def refresh_sample_index_attributes():
    """Perbarui statistik terukur; geometri, kelas dan catatan review tetap sama."""
    prefix = "cirata_20250505"
    path = ROOT / f"dataset/label_sampel/{prefix}_label_sementara_32petak.geojson"
    if not path.exists():
        return None
    labels = json.loads(path.read_text(encoding="utf-8"))
    # Seluruh kolom selain statistik indeks harus dipertahankan.
    def identity_hash():
        content = [{"geometry": f["geometry"], "properties": {
            key: val for key, val in f["properties"].items()
            if key not in ("mean_ndvi", "mean_fai", "index_valid_pixel_count")}}
            for f in labels["features"]]
        return hashlib.sha256(json.dumps(content, sort_keys=True).encode()).hexdigest()
    before = identity_hash()
    with rasterio.open(ROOT / f"hasil/indeks_spektral/{prefix}_ndvi_fai.tif") as src:
        indices = src.read([1, 2])
        for feature in labels["features"]:
            geometry = transform_geom("EPSG:4326", src.crs, feature["geometry"])
            inside = rasterize([(geometry, 1)], out_shape=src.shape, transform=src.transform,
                               all_touched=False, dtype="uint8").astype(bool)
            valid = inside & np.all(np.isfinite(indices) & (indices != src.nodata), axis=0)
            feature["properties"]["index_valid_pixel_count"] = int(valid.sum())
            for name, array in zip(("mean_ndvi", "mean_fai"), indices):
                feature["properties"][name] = float(array[valid].astype(np.float64).mean()) if valid.any() else None
    assert identity_hash() == before
    labels["spectral_attributes"] = {
        "source": f"hasil/indeks_spektral/{prefix}_ndvi_fai.tif, bands 1 and 2",
        "mask_mode": "strict; pixel centres within polygon",
        "mean_ndvi_units": "dimensionless", "mean_fai_units": "surface_reflectance",
        "note": "Statistik dihitung ulang dari citra terkalibrasi. Kelas/geometri/review dipertahankan.",
        "label_geometry_review_sha256": before}
    save_json(path, labels)
    return {"n_features": len(labels["features"]), "label_geometry_review_sha256": before,
            "valid_index_pixels": sum(f["properties"]["index_valid_pixel_count"] for f in labels["features"])}


def main():
    from scripts.domain_waduk import build_boundaries, process_domains
    build_boundaries()
    if not REPORT.exists():
        raise RuntimeError("Jalankan python -m scripts.periksa_kalibrasi_sumber --online terlebih dahulu.")
    evidence = json.loads(REPORT.read_text(encoding="utf-8"))
    # Cek keadaan berkas sekarang, sehingga bukti lama tidak memicu koreksi ulang.
    check_local(evidence)
    paths = sorted((ROOT / "dataset/citra_satelit").glob("*_multiband.tif"))
    if len(paths) != 4 or len(evidence["scenes"]) != 4:
        raise RuntimeError("Paket tahap ini harus berisi empat pengamatan terverifikasi")
    metadata = {path: correct_stack(path, evidence) for path in paths}
    validation = check_local(evidence)
    if any(result["status"] != "pass" for result in validation.values()):
        raise RuntimeError("Reflektansi lokal belum cocok dengan sumber")
    results, overview = [], []
    for path in paths:
        print("Mengolah", path.name, flush=True)
        result, image = process_stack(path, metadata[path])
        results.append(result)
        overview.append((f"{result['reservoir']} {result['date']} | {result['strict_roi_pct']:.2f}%", image))
    domain_results = process_domains()
    sample_statistics = refresh_sample_index_attributes()
    save_json(ROOT / "hasil/pra_tubes/ringkasan_pengolahan.json",
              {"generated_at_utc": datetime.now(timezone.utc).isoformat(),
               "scope": "Four expanded ROIs; indices retain ROI. OSM candidate domains are separate, not accepted dated shorelines",
               "quality_buffer_radius_m": 20, "ML_training_run": False,
               "glint_correction_run": False, "FAI_k_nominal": FAI_K_NOMINAL,
               "sample_attribute_refresh": sample_statistics, "domain_observations": domain_results,
               "observations": results})
    sheet(overview, "Empat pengamatan | RGB setelah mask ketat",
          "Persentase = piksel lolos mask kualitas dibagi seluruh ROI, termasuk daratan.\n"
          "Perbedaan lokasi/tanggal dan peregangan tampilan tidak membuktikan perubahan kualitas air.",
          ROOT / "hasil/pra_tubes/perbandingan_empat_pengamatan.png", cols=2)
    print("Selesai. Ringkasan di hasil/pra_tubes. Pelatihan ML tidak dijalankan.")


if __name__ == "__main__":
    main()
