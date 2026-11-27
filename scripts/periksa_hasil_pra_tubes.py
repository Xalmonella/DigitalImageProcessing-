"""Periksa grid, integritas SCL/nodata, indeks dan mask pada empat hasil pra-tubes."""
import hashlib
import json
from pathlib import Path

import numpy as np
import rasterio
from rasterio.features import rasterize
from rasterio.warp import transform_geom
from pipeline_pcd import build_quality_masks
from scripts.olah_pra_tubes import ROOT, STATE, digest, save_json
from scripts.periksa_kalibrasi_sumber import REPORT, check_local


def main():
    source = check_local(json.loads(REPORT.read_text(encoding="utf-8")))
    assert len(source) == 4 and all(v["status"] == "pass" for v in source.values())
    results = []
    for path in sorted((ROOT / "dataset/citra_satelit").glob("*_multiband.tif")):
        prefix = path.name.removesuffix("_multiband.tif")
        meta = json.loads(path.with_name(prefix + "_metadata.json").read_text(encoding="utf-8"))
        with rasterio.open(path) as src:
            data = src.read()
            assert src.tags()["pcd_reflectance_state"] == STATE
            reference = (src.crs, src.transform, src.shape)
            assert src.count == 7 and src.dtypes == ("float32",) * 7
        correction = meta["reflectance_correction"]
        if "scl_sha256_unchanged" in correction:
            assert digest(data[6]) == correction["scl_sha256_unchanged"]
            invalid = ~(np.isfinite(data[:6]) & (data[:6] != -9999))
            assert digest(invalid) == correction["optical_invalid_mask_sha256_unchanged"]
        masks = build_quality_masks(data[:6].transpose(1, 2, 0), data[6], 2)
        quality_path = ROOT / f"hasil/mask_kualitas/{prefix}_mask_kualitas.tif"
        with rasterio.open(quality_path) as quality:
            assert reference == (quality.crs, quality.transform, quality.shape)
            assert quality.count == 6 and set(np.unique(quality.read())).issubset({0, 1})
            assert np.array_equal(quality.read(1).astype(bool), masks["valid_strict"])
            assert np.array_equal(quality.read(2).astype(bool), masks["valid_diag"])
            assert not np.any(quality.read(1) > quality.read(2))
        with rasterio.open(ROOT / f"hasil/mask_waduk/{prefix}_mask_waduk.tif") as domain:
            assert reference == (domain.crs, domain.transform, domain.shape)
            assert domain.count == 3 and set(np.unique(domain.read())).issubset({0, 1})
            inside_domain = domain.read(1).astype(bool)
            assert not np.any(domain.read(2).astype(bool) & ~inside_domain)
        red, nir, swir = data[[2, 3, 4]].astype(np.float64)
        source_valid = np.all(np.isfinite(data[:6]) & (data[:6] != -9999), axis=0)
        denominator_valid = np.abs(nir + red) > 1e-6
        ndvi = np.full(red.shape, np.nan)
        np.divide(nir - red, nir + red, out=ndvi, where=source_valid & denominator_valid)
        fai = nir - red - (swir - red) * (170 / 945)
        with rasterio.open(ROOT / f"hasil/indeks_spektral/{prefix}_ndvi_fai.tif") as indices:
            assert reference == (indices.crs, indices.transform, indices.shape)
            maximum_error = 0.0
            for i, (mode, index) in enumerate([
                ("valid_strict", ndvi), ("valid_strict", fai),
                ("valid_diag", ndvi), ("valid_diag", fai)], 1):
                valid = masks[mode] & source_valid & np.isfinite(index)
                actual = indices.read(i)
                assert np.array_equal(actual != -9999, valid)
                if valid.any():
                    error = float(np.max(np.abs(actual[valid] - index[valid])))
                    assert error <= 1e-7
                    maximum_error = max(maximum_error, error)
        results.append({"prefix": prefix, "status": "pass",
                        "tiff_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                        "maximum_index_storage_error": maximum_error,
                        "checks": ["source_samples", "grid", "SCL_and_nodata_integrity",
                                   "quality_modes", "all_pixels_index_formula_and_nodata"]})
    label_path = ROOT / "dataset/label_sampel/cirata_20250505_label_sementara_32petak.geojson"
    labels = json.loads(label_path.read_text(encoding="utf-8"))
    preserved = [{"geometry": f["geometry"], "properties": {
        k: v for k, v in f["properties"].items()
        if k not in ("mean_ndvi", "mean_fai", "index_valid_pixel_count")}}
        for f in labels["features"]]
    identity_hash = hashlib.sha256(json.dumps(preserved, sort_keys=True).encode()).hexdigest()
    assert identity_hash == labels["spectral_attributes"]["label_geometry_review_sha256"]
    assert labels["spectral_attributes"]["mean_fai_units"] == "surface_reflectance"
    with rasterio.open(ROOT / "hasil/indeks_spektral/cirata_20250505_ndvi_fai.tif") as src:
        values = src.read([1, 2])
        for f in labels["features"]:
            geom = transform_geom("EPSG:4326", src.crs, f["geometry"])
            inside = rasterize([(geom, 1)], out_shape=src.shape, transform=src.transform,
                               dtype="uint8").astype(bool)
            valid = inside & np.all(np.isfinite(values) & (values != src.nodata), axis=0)
            assert int(valid.sum()) == f["properties"]["index_valid_pixel_count"]
            for k, array in zip(("mean_ndvi", "mean_fai"), values):
                if valid.any():
                    assert np.isclose(f["properties"][k], array[valid].astype(np.float64).mean(), atol=1e-10)
                else:
                    assert f["properties"][k] is None
    save_json(ROOT / "hasil/pemeriksaan_data/pemeriksaan_hasil_pra_tubes.json",
              {"scope": "data integrity, not class accuracy", "observations": results,
               "sample_index_attributes": "pass",
               "preserved_label_geometry_review_sha256": identity_hash})
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
