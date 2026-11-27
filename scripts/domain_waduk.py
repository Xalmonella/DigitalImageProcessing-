"""Bangun domain kartografis OSM, audit cakupan dan zona tepian pada grid citra.

Snapshot sumber disimpan lokal agar geometri dapat direproduksi.
Batas OSM bukan pengukuran garis air pada tanggal Sentinel-2.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import rasterio
from rasterio.features import rasterize
from rasterio.warp import transform_bounds, transform_geom
from shapely.geometry import LineString, shape, mapping, box
from shapely.ops import polygonize_full, unary_union

from scripts.olah_pra_tubes import ROOT, save_json, write_raster, stretch, sheet

RELATIONS = {"Cirata": 551779, "Saguling": 296847, "Jatiluhur": 6495627,
             "Cirata_inlet_context": 20311038}
GEOMETRY_PATH = ROOT / "dataset/batas_waduk/batas_waduk.geojson"
SOURCE_PATH = ROOT / "dataset/batas_waduk/sumber_osm.json"
EDGE_M = 20


def build_boundaries():
    source = json.loads(SOURCE_PATH.read_text(encoding="utf-8"))
    elements = {(e["type"], e["id"]): e for e in source["elements"]}
    features = []
    for name, rid in RELATIONS.items():
        relation = elements["relation", rid]
        polygons, diagnostics = {}, {}
        for role in ("outer", "inner"):
            lines = []
            for member in relation["members"]:
                if member["type"] == "way" and member["role"] == role:
                    way = elements["way", member["ref"]]
                    coords = [(elements["node", n]["lon"], elements["node", n]["lat"])
                              for n in way["nodes"]]
                    lines.append(LineString(coords))
            poly, cuts, dangles, invalid = polygonize_full(lines)
            if not cuts.is_empty or not dangles.is_empty or not invalid.is_empty:
                raise RuntimeError(f"Topologi OSM belum lengkap/valid untuk {name} {role}")
            polygons[role] = unary_union(list(poly.geoms))
            diagnostics[role + "_rings"] = len(poly.geoms)
        geometry = polygons["outer"].difference(polygons["inner"])
        if geometry.is_empty or not geometry.is_valid or geometry.geom_type not in ("Polygon", "MultiPolygon"):
            raise RuntimeError(f"Poligon {name} tidak valid")
        # Inner rings/pulau tetap dipertahankan. Tidak menggunakan buffer(0),
        # convex hull, threshold indeks atau label untuk memperbaiki geometri.
        features.append({"type": "Feature", "geometry": mapping(geometry), "properties": {
            "reservoir": name, "source": "OpenStreetMap", "osm_type": "relation", "osm_id": rid,
            "osm_version": relation["version"], "relation_last_edit": relation["timestamp"],
            "source_url": f"https://www.openstreetmap.org/relation/{rid}",
            "attribution": "© OpenStreetMap contributors", "license": "ODbL 1.0",
            "status": "cartographic_candidate_not_dated_shoreline", **diagnostics}})
    main = next(f for f in features if f["properties"]["reservoir"] == "Cirata")
    context = next(f for f in features if f["properties"]["reservoir"] == "Cirata_inlet_context")
    g_main = shape(main["geometry"])
    g_context = shape(context["geometry"])
    projected_main = shape(transform_geom("EPSG:4326", "EPSG:32748", main["geometry"]))
    projected_context = shape(transform_geom("EPSG:4326", "EPSG:32748", context["geometry"]))
    common_length = projected_main.boundary.intersection(projected_context.boundary).length
    if common_length <= 0:
        raise RuntimeError("Perairan konteks tidak berbagi garis batas dengan Cirata")
    main["geometry"] = mapping(unary_union([g_main, g_context]))
    main["properties"].update({
        "context_water_relation": 20311038,
        "context_source_url": context["properties"]["source_url"],
        "context_relation_last_edit": context["properties"]["relation_last_edit"],
        "context_shared_boundary_m": common_length,
        "context_role": "connected_inlet_context; separate from reservoir object semantics",
        "context_selection": "public water polygon sharing a boundary; no fitting to sample labels"})
    main["properties"]["context_discovery"] = "Found during label/domain coverage audit; exploratory source selection recorded."
    features.remove(context)
    for feature in features:
        geometry = shape(feature["geometry"])
        parts = list(geometry.geoms) if geometry.geom_type == "MultiPolygon" else [geometry]
        feature["properties"].update(geometry_part_count=len(parts),
                                      geometry_hole_count=sum(len(p.interiors) for p in parts))
    result = {"type": "FeatureCollection", "name": "batas_waduk",
              "provenance": {**source["project_provenance"],
                             "source_sha256": hashlib.sha256(SOURCE_PATH.read_bytes()).hexdigest(),
                             "edge_band_m": EDGE_M,
                             "edge_note": "Pilihan operasional ±20 m, bukan estimasi akurasi batas OSM."},
              "features": features}
    save_json(GEOMETRY_PATH, result)
    return result


def load_boundary(name):
    data = json.loads(GEOMETRY_PATH.read_text(encoding="utf-8"))
    return next(f for f in data["features"] if f["properties"]["reservoir"] == name)


def candidate_crop_bbox(name, previous_bounds=None):
    feature = load_boundary(name)
    projected = shape(transform_geom("EPSG:4326", "EPSG:32748", feature["geometry"]))
    left, bottom, right, top = projected.bounds
    bounds = [left - 100, bottom - 100, right + 100, top + 100]
    if previous_bounds is None:
        existing = list((ROOT / "dataset/citra_satelit").glob(name.lower() + "_*_multiband.tif"))
        if existing:
            boxes = []
            for path in existing:
                with rasterio.open(path) as src:
                    boxes.append(src.bounds)
            previous_bounds = [min(b.left for b in boxes), min(b.bottom for b in boxes),
                               max(b.right for b in boxes), max(b.top for b in boxes)]
    if previous_bounds is not None:
        bounds = [min(bounds[0], previous_bounds[0]), min(bounds[1], previous_bounds[1]),
                  max(bounds[2], previous_bounds[2]), max(bounds[3], previous_bounds[3])]
    return list(transform_bounds("EPSG:32748", "EPSG:4326", *bounds))


def expand_stacks():
    # Dilakukan hanya saat ROI belum mencakup seluruh batas. Label geografis
    # tidak dipindah untuk mengikuti perubahan baris/kolom raster.
    from scripts.unduh_cirata_2025 import build_reservoir_stack
    from scripts.periksa_kalibrasi_sumber import read_catalog
    catalog = read_catalog()
    audit_path = ROOT / "hasil/pemeriksaan_data/perluasan_cakupan.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8")) if audit_path.exists() else {}
    for path in sorted((ROOT / "dataset/citra_satelit").glob("*_multiband.tif")):
        prefix = path.name.removesuffix("_multiband.tif")
        meta = json.loads(path.with_name(prefix + "_metadata.json").read_text(encoding="utf-8"))
        feature = load_boundary(meta["reservoir"])
        projected = shape(transform_geom("EPSG:4326", "EPSG:32748", feature["geometry"]))
        with rasterio.open(path) as src:
            previous = list(src.bounds)
            fraction = projected.intersection(box(*src.bounds)).area / projected.area
            previous_shape = list(src.shape)
        if fraction >= 1 - 1e-10:
            print("Cakupan lengkap, tidak diunduh ulang", prefix, flush=True)
            continue
        bbox = candidate_crop_bbox(meta["reservoir"], previous)
        record = {"before_osm_coverage_pct": 100 * fraction,
                  "before_shape": previous_shape, "before_bounds_utm": previous,
                  "new_bbox_lonlat": bbox, "context_margin_m": 100,
                  "source_relation": feature["properties"]["source_url"]}
        build_reservoir_stack(meta["reservoir"], bbox, meta["target_date"], str(path),
                              scene=catalog[meta["product_id"]])
        with rasterio.open(path) as src:
            after = min(1.0, projected.intersection(box(*src.bounds)).area / projected.area)
            record.update(after_shape=list(src.shape), after_bounds_utm=list(src.bounds),
                          after_osm_coverage_pct=100 * after)
        assert after >= 1 - 1e-10
        audit[prefix] = record
        save_json(audit_path, audit)


def domain_on_grid(feature, src):
    polygon = shape(transform_geom("EPSG:4326", src.crs, feature["geometry"]))
    interior = polygon.buffer(-EDGE_M)
    band = polygon.buffer(EDGE_M).difference(interior)
    def burn(geom):
        if geom.is_empty:
            return np.zeros(src.shape, dtype=np.uint8)
        return rasterize([(mapping(geom), 1)], out_shape=src.shape, transform=src.transform,
                         dtype="uint8", all_touched=False)
    return np.stack([burn(polygon), burn(interior), burn(band)]), polygon


def process_domains():
    boundaries = build_boundaries()
    report, panels = [], []
    for path in sorted((ROOT / "dataset/citra_satelit").glob("*_multiband.tif")):
        prefix = path.name.removesuffix("_multiband.tif")
        meta = json.loads(path.with_name(prefix + "_metadata.json").read_text(encoding="utf-8"))
        feature = load_boundary(meta["reservoir"])
        with rasterio.open(path) as src:
            masks, polygon = domain_on_grid(feature, src)
            data, profile, transform = src.read(), src.profile, src.transform
            full_coverage = min(1.0, polygon.intersection(box(*src.bounds)).area / polygon.area)
        if full_coverage < 1 - 1e-10:
            raise RuntimeError(f"ROI masih memotong batas {prefix}; jalankan --perluas-citra")
        names = ["inside_OSM_pixel_centre", "interior_at_least_20m_from_OSM_boundary", "OSM_boundary_band_plus_minus_20m"]
        write_raster(ROOT / f"hasil/mask_waduk/{prefix}_mask_waduk.tif", masks, profile, names, 255,
                     domain_status="cartographic_candidate_not_dated_shoreline",
                     source_relation=feature["properties"]["source_url"],
                     license="ODbL 1.0; © OpenStreetMap contributors", edge_band_m=str(EDGE_M),
                     values="0 false, 1 true; boundary zone is a flag, not a water class")
        with rasterio.open(ROOT / f"hasil/mask_kualitas/{prefix}_mask_kualitas.tif") as quality:
            assert quality.shape == masks.shape[1:] and quality.transform == transform
            strict, diagnostic = quality.read([1, 2]).astype(bool)
        inside, interior, edge = masks.astype(bool)
        valid = np.all(np.isfinite(data[:6]) & (data[:6] != -9999), axis=0)
        rgb = stretch(data[[2, 1, 0]], valid)
        fc = stretch(data[[3, 2, 1]], valid)
        overlay = (rgb * .25).astype(np.uint8)
        overlay[inside] = rgb[inside]
        overlay[edge] = (0.4 * overlay[edge] + .6 * np.array([255, 210, 35])).astype(np.uint8)
        sheet([("RGB + domain; kuning zona tepian", overlay),
               ("NIR false color; konteks vegetasi", fc)],
              f"{meta['reservoir']} {meta['target_date']} | Batas OSM",
              "Tepian ±20 m adalah flag operasional; batas belum memastikan garis air setiap tanggal.\n"
              "© OpenStreetMap contributors, ODbL. https://www.openstreetmap.org/copyright",
              ROOT / f"hasil/mask_waduk/{prefix}_mask_waduk_tampilan.png", cols=2)
        panels.append((meta["reservoir"] + " " + meta["target_date"], overlay))
        n_inside = int(inside.sum())
        item = {"prefix": prefix, "reservoir": meta["reservoir"], "date": meta["target_date"],
                "shape": list(inside.shape), "osm_roi_coverage_pct": 100 * full_coverage,
                "inside_pixels": n_inside, "interior_pixels": int(interior.sum()),
                "boundary_band_pixels_both_sides": int(edge.sum()),
                "rasterized_osm_domain_area_km2": n_inside * .0001,
                "strict_inside_pixels": int((inside & strict).sum()),
                "diagnostic_inside_pixels": int((inside & diagnostic).sum()),
                "strict_inside_pct": 100 * int((inside & strict).sum()) / n_inside,
                "scl_distribution_inside": {str(int(s)): int(((data[6] == s) & inside).sum())
                                             for s in np.unique(data[6][inside])},
                "status": "candidate_with_boundary_flags_not_final_shoreline"}
        label_path = ROOT / f"dataset/label_sampel/{prefix}_label_sementara_32petak.geojson"
        if not label_path.exists():
            label_path = ROOT / f"dataset/label_sampel/{prefix}_label_percontohan_16petak.geojson"
        if label_path.exists():
            labels = json.loads(label_path.read_text(encoding="utf-8"))
            samples = []
            for f in labels["features"]:
                geom = transform_geom("EPSG:4326", profile["crs"], f["geometry"])
                pixels = rasterize([(geom, 1)], out_shape=inside.shape, transform=transform,
                                   dtype="uint8").astype(bool)
                samples.append({"plot_id": f["properties"].get("plot_id", f["properties"].get("sample_id")),
                                "proposed_class_id": f["properties"].get("class_id", f["properties"].get("consensus_label")),
                                "n_pixels": int(pixels.sum()), "inside_osm": int((pixels & inside).sum()),
                                "interior_osm": int((pixels & interior).sum()),
                                "boundary_band": int((pixels & edge).sum()),
                                "strict_inside": int((pixels & inside & strict).sum())})
            item["sample_coverage"] = samples
            item["sample_pixels_total"] = sum(p["n_pixels"] for p in samples)
            item["sample_pixels_inside"] = sum(p["inside_osm"] for p in samples)
            item["sample_pixels_outside"] = item["sample_pixels_total"] - item["sample_pixels_inside"]
        report.append(item)
    save_json(ROOT / "hasil/pemeriksaan_data/pemeriksaan_domain_waduk.json",
              {"source": str(GEOMETRY_PATH.relative_to(ROOT)).replace("\\", "/"),
               "geometry_source_sha256": boundaries["provenance"]["source_sha256"],
               "edge_band_m": EDGE_M, "edge_band_status": "operational_choice_not_measured_error",
               "observations": report})
    sheet(panels, "Domain kartografis ketiga waduk pada empat citra",
          "Kuning = zona tepian ±20 m. Pulau tidak dimasukkan. Batas perlu pemeriksaan per tanggal.\n"
          "© OpenStreetMap contributors, ODbL. https://www.openstreetmap.org/copyright",
          ROOT / "hasil/mask_waduk/perbandingan_domain_waduk.png", cols=2)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--perluas-citra", action="store_true", help="unduh ulang crop yang memotong batas")
    args = parser.parse_args()
    build_boundaries()
    if args.perluas_citra:
        with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
                          CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif,.jp2",
                          GDAL_HTTP_TIMEOUT=30, GDAL_HTTP_MAX_RETRY=1):
            expand_stacks()
    else:
        process_domains()


if __name__ == "__main__":
    main()
