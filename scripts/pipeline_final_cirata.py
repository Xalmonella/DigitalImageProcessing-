"""Pipeline Final Tugas Besar PCD — Waduk Cirata 2025-05-05.

Menggabungkan:
1. Domain genangan final (Batas OSM + alur inlet Sungai Citarum selatan yang
   tergenang pada citra 2025-05-05, sesuai persetujuan pengguna).
2. Dataset label terverifikasi 4 kelas lengkap:
   - Kelas 0 (Air Jernih Optik): M01, M02 (494 piksel)
   - Kelas 1 (Air Keruh): M11, M12, M13 (3x3), M14 (84 piksel, 4 lokasi)
   - Kelas 2 (Alga/Gulma): M05, M06 (1.347 piksel)
   - Kelas 3 (Keramba KJA): M07, M08, M09 (212 piksel)
   - Kelas 99 (Dikecualikan/Objek Lain): M03, M04 (ragu), M10 (PLTS)
3. Evaluasi Spatial Block Cross-Validation (4 fold berbasis poligon independen),
   perbandingan Model B (Spektral 8 fitur) vs Model C (+ Tekstur GLCM B8 12 fitur)
   untuk Regresi Logistik L2 & Random Forest, peta tematik penuh, dan estimasi
   luas tutupan (Hektar).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import rasterio
from PIL import Image, ImageDraw
from rasterio.features import rasterize
from rasterio.warp import transform_geom
from scipy.ndimage import binary_dilation, binary_erosion, label
from shapely.geometry import Polygon, mapping
from sklearn.ensemble import RandomForestClassifier

from pipeline_pcd import (
    CLASS_NAMES,
    MultinomialLogisticL2,
    compute_glcm_b8_no_nodata_fill,
    evaluate_4class,
    extract_features_b,
)
from scripts.eksperimen_ml_tubes import (
    COLORS,
    FEATURES_B,
    FEATURES_C,
    clean,
    other_object_review_flag,
    save,
    texture_samples,
)
from scripts.olah_pra_tubes import ROOT, font, stretch, write_raster

PREFIX = "cirata_20250505"
OUT_FINAL = ROOT / "hasil/final_tubes"
OUT_MASK = ROOT / "hasil/mask_waduk"
ANOTASI_PATH = ROOT / f"dataset/label_sampel/{PREFIX}_anotasi_manual.geojson"
FINAL_LABEL_PATH = ROOT / f"dataset/label_sampel/{PREFIX}_label_final_terverifikasi.geojson"

TURBID_CONFIRMED = [
    {
        "annotation_id": "M11",
        "col": 161,
        "row": 1255,
        "half": 2,  # 5x5
        "desc": "Alur utama Sungai Citarum selatan (K_KERUH_1)",
    },
    {
        "annotation_id": "M12",
        "col": 175,
        "row": 1183,
        "half": 2,  # 5x5
        "desc": "Alur masuk Citarum bagian dalam (K_KERUH_2)",
    },
    {
        "annotation_id": "M13",
        "col": 30,
        "row": 419,
        "half": 1,  # 3x3 inti alur agar bebas vegetasi tepi
        "desc": "Inti alur perairan barat Cirata 3x3 (K_KERUH_3)",
    },
    {
        "annotation_id": "M14",
        "col": 351,
        "row": 844,
        "half": 2,  # 5x5
        "desc": "Perairan terbuka tengah-barat Cirata (K_KERUH_4)",
    },
]


def build_final_domain(sr: np.ndarray, quality: np.ndarray, profile: dict) -> np.ndarray:
    """Perluas mask OSM dengan genangan inlet selatan Citarum yang terhubung."""
    with rasterio.open(OUT_MASK / f"{PREFIX}_mask_waduk.tif") as src:
        in_osm = src.read(1).astype(bool)

    b3, b8, b11 = sr[..., 1], sr[..., 3], sr[..., 4]
    mndwi = (b3 - b11) / np.where(np.abs(b3 + b11) > 1e-6, b3 + b11, np.nan)
    water_sig = quality & (mndwi > 0.15) & (b8 < 0.08)

    # Fokus perluasan hanya pada pintu masuk sungai selatan (row >= 1050, col <= 350)
    south_box = np.zeros_like(in_osm)
    south_box[1050:, :350] = True
    seed = binary_dilation(in_osm, iterations=1) & south_box
    lbl, _ = label(water_sig & south_box)
    touching_ids = np.unique(lbl[seed & (lbl > 0)])
    south_inlet_add = np.isin(lbl, touching_ids) & (~in_osm)

    final_domain = in_osm | south_inlet_add
    write_raster(
        OUT_MASK / f"{PREFIX}_mask_waduk_final.tif",
        np.stack([final_domain.astype(np.uint8), in_osm.astype(np.uint8), south_inlet_add.astype(np.uint8)]),
        profile,
        ["final_domain_mask", "base_osm_mask", "added_south_inlet_water"],
        255,
        domain_status="final_user_approved_cirata_2025_with_south_inlet",
    )

    # Buat tampilan PNG domain final
    valid = np.all(np.isfinite(sr) & (sr != -9999), axis=-1)
    rgb = stretch([sr[..., 2], sr[..., 1], sr[..., 0]], valid)
    vis = (rgb * 0.25).astype(np.uint8)
    vis[in_osm] = rgb[in_osm]
    vis[south_inlet_add] = np.round(0.45 * rgb[south_inlet_add] + 0.55 * np.array([0, 225, 255])).astype(np.uint8)
    border = final_domain ^ binary_erosion(final_domain, iterations=2)
    vis[border] = [255, 220, 0]

    img = Image.fromarray(vis)
    img.thumbnail((1100, 1200), Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (img.width + 40, img.height + 90), (20, 24, 30))
    dr = ImageDraw.Draw(canvas)
    dr.text((20, 14), "DOMAIN GENANGAN FINAL CIRATA 2025-05-05 (OSM + Perluasan Inlet Selatan)", fill=(255, 255, 255), font=font(16))
    dr.text(
        (20, 42),
        f"Base OSM: {int(in_osm.sum()):,} px | Tambahan Inlet Selatan (Cyan): +{int(south_inlet_add.sum()):,} px | Total Domain: {int(final_domain.sum()):,} px ({final_domain.sum()*0.01:,.2f} Ha)",
        fill=(150, 235, 255),
        font=font(13),
    )
    canvas.paste(img, (20, 70))
    canvas.save(OUT_MASK / f"{PREFIX}_mask_waduk_final_tampilan.png")
    return final_domain


def build_final_dataset(profile: dict) -> Tuple[np.ndarray, np.ndarray, List[dict]]:
    """Gabungkan 7 area anotasi manual + 4 area Air Keruh (M11-M14) terkonfirmasi."""
    base = json.loads(ANOTASI_PATH.read_text(encoding="utf-8"))
    features = []
    for f in base["features"]:
        p = dict(f["properties"])
        if p.get("approved_for_training"):
            features.append({"type": "Feature", "geometry": f["geometry"], "properties": p})

    trans = profile["transform"]
    crs = profile["crs"]
    for tc in TURBID_CONFIRMED:
        c0, c1 = tc["col"] - tc["half"], tc["col"] + tc["half"] + 1
        r0, r1 = tc["row"] - tc["half"], tc["row"] + tc["half"] + 1
        x0, y0 = trans * (c0, r0)
        x1, y1 = trans * (c1, r1)
        poly_utm = Polygon([(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)])
        geom_wgs = transform_geom(crs, "EPSG:4326", mapping(poly_utm))
        n_px = (2 * tc["half"] + 1) ** 2
        features.append(
            {
                "type": "Feature",
                "geometry": geom_wgs,
                "properties": {
                    "annotation_id": tc["annotation_id"],
                    "proposed_class_id": 1,
                    "class_id": 1,
                    "class_name": "Air keruh",
                    "approved_for_training": True,
                    "status": "user_confirmed_visual_label",
                    "pixel_count": n_px,
                    "description": tc["desc"],
                    "confirmation_date": "2026-11-27",
                },
            }
        )

    out_geo = {
        "type": "FeatureCollection",
        "name": f"{PREFIX}_label_final_terverifikasi",
        "features": features,
    }
    save(FINAL_LABEL_PATH, out_geo)

    h, w = profile["height"], profile["width"]
    ymap = np.full((h, w), 99, dtype=np.int32)
    pmap = np.zeros((h, w), dtype=np.int32)
    meta_list = []
    for idx, f in enumerate(features, start=1):
        geom = transform_geom("EPSG:4326", crs, f["geometry"])
        mask = rasterize([(geom, 1)], out_shape=(h, w), transform=trans, dtype="uint8").astype(bool)
        cid = int(f["properties"]["proposed_class_id"])
        ymap[mask] = cid
        pmap[mask] = idx
        meta_list.append(
            {
                "poly_idx": idx,
                "annotation_id": f["properties"]["annotation_id"],
                "class_id": cid,
                "n_pixels": int(mask.sum()),
            }
        )
    return ymap, pmap, meta_list


def assign_polygon_folds(pmap_ids: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Setiap poligon adalah unit blok independen; bagi ke 4 fold secara seimbang per kelas."""
    folds = np.zeros(len(labels), dtype=int)
    for cls in range(4):
        cls_polys = np.unique(pmap_ids[labels == cls])
        # Urutkan berdasarkan ukuran agar fold seimbang
        cls_polys = sorted(cls_polys, key=lambda p: -int((pmap_ids == p).sum()))
        for i, p in enumerate(cls_polys):
            folds[pmap_ids == p] = i % 4
    return folds


def main() -> None:
    OUT_FINAL.mkdir(parents=True, exist_ok=True)
    with rasterio.open(ROOT / f"dataset/citra_satelit/{PREFIX}_multiband.tif") as src:
        sr = src.read(range(1, 7)).transpose(1, 2, 0)
        profile = src.profile
    with rasterio.open(ROOT / f"hasil/mask_kualitas/{PREFIX}_mask_kualitas.tif") as src:
        quality = src.read(1).astype(bool)

    print("1. Membangun domain genangan final (OSM + inlet selatan)...")
    final_domain = build_final_domain(sr, quality, profile)

    print("2. Menyusun dataset 4 kelas terverifikasi (M01,M02,M05-M09,M11-M14)...")
    ymap, pmap, poly_meta = build_final_dataset(profile)

    rows, cols = np.where((pmap > 0) & (ymap != 99))
    labels = ymap[rows, cols]
    poly_ids = pmap[rows, cols]
    folds = assign_polygon_folds(poly_ids, labels)

    # Ekstraksi fitur B dan C (memakai quality & final_domain)
    xb, vb = extract_features_b(sr, quality & final_domain)
    sample_x = xb[rows, cols]
    probe = texture_samples(sr[..., 3], vb, rows, cols, 0.0, 1.0)
    eligible = vb[rows, cols] & np.isfinite(probe).all(axis=1)

    preds = {k: np.full(len(rows), 99, dtype=int) for k in ("LR_B", "LR_C", "RF_B", "RF_C")}
    for fold in range(4):
        train = eligible & (folds != fold)
        val = eligible & (folds == fold)
        if not val.any() or len(set(labels[train])) < 4:
            continue
        lo, hi = np.percentile(sample_x[train, 3], [1, 99])
        tex = texture_samples(sr[..., 3], vb, rows, cols, float(lo), float(hi))
        xc = np.column_stack([sample_x, tex])

        lr_b = MultinomialLogisticL2(l2_lambda=1.0, max_iter=100, solver="newton").fit(sample_x[train], labels[train])
        lr_c = MultinomialLogisticL2(l2_lambda=1.0, max_iter=100, solver="newton").fit(xc[train], labels[train])
        rf_b = RandomForestClassifier(n_estimators=100, max_depth=8, min_samples_leaf=3, class_weight="balanced", random_state=42).fit(sample_x[train], labels[train])
        rf_c = RandomForestClassifier(n_estimators=100, max_depth=8, min_samples_leaf=3, class_weight="balanced", random_state=42).fit(xc[train], labels[train])

        preds["LR_B"][val] = lr_b.predict(sample_x[val])
        preds["LR_C"][val] = lr_c.predict(xc[val])
        preds["RF_B"][val] = rf_b.predict(sample_x[val])
        preds["RF_C"][val] = rf_c.predict(xc[val])

    scored = eligible & (preds["LR_C"] != 99)
    cv_metrics = {name: evaluate_4class(labels[scored], preds[name][scored]) for name in preds}

    print("3. Melatih model final pada seluruh sampel terverifikasi...")
    lo_all, hi_all = np.percentile(sample_x[eligible, 3], [1, 99])
    tex_all = texture_samples(sr[..., 3], vb, rows, cols, float(lo_all), float(hi_all))
    xc_all = np.column_stack([sample_x, tex_all])

    # Pilih keluarga terbaik secara objektif berdasarkan Macro-F1 dan F1 Alga pada Spatial CV
    best_family = "LR" if cv_metrics["LR_C"]["macro_f1"] >= cv_metrics["RF_C"]["macro_f1"] else "RF"
    if best_family == "LR":
        model_b = MultinomialLogisticL2(l2_lambda=1.0, max_iter=100, solver="newton").fit(sample_x[eligible], labels[eligible])
        model_c = MultinomialLogisticL2(l2_lambda=1.0, max_iter=100, solver="newton").fit(xc_all[eligible], labels[eligible])
    else:
        model_b = RandomForestClassifier(n_estimators=100, max_depth=8, min_samples_leaf=3, class_weight="balanced", random_state=42).fit(sample_x[eligible], labels[eligible])
        model_c = RandomForestClassifier(n_estimators=100, max_depth=8, min_samples_leaf=3, class_weight="balanced", random_state=42).fit(xc_all[eligible], labels[eligible])

    print(f"   Keluarga model terbaik terpilih: {best_family} (LR_C Macro-F1={cv_metrics['LR_C']['macro_f1']:.4f}, RF_C Macro-F1={cv_metrics['RF_C']['macro_f1']:.4f})")

    # Simpan model final beserta rentang kuantisasi dan envelope fitur latih
    env_min = np.nanpercentile(sample_x[eligible], 1, axis=0)
    env_max = np.nanpercentile(sample_x[eligible], 99, axis=0)
    joblib.dump(
        {
            "selected_family": best_family,
            "model_b": model_b,
            "model_c": model_c,
            "glcm_quant_range": (float(lo_all), float(hi_all)),
            "feature_names_b": FEATURES_B,
            "feature_names_c": FEATURES_C,
            "train_envelope_p01": env_min,
            "train_envelope_p99": env_max,
            "trained_on": PREFIX,
        },
        OUT_FINAL / "model_final_cirata_2025.joblib",
    )

    print("4. Memetakan seluruh domain Waduk Cirata 2025 & menghitung luas Hektar...")
    h, w = final_domain.shape
    pred_b = np.full((h, w), 99, dtype=np.uint8)
    pred_c = np.full((h, w), 99, dtype=np.uint8)
    for r in range(0, h, 128):
        for c in range(0, w, 128):
            r1, c1 = min(h, r + 128), min(w, c + 128)
            a, b_idx, d, e = max(0, r - 2), max(0, c - 2), min(h, r1 + 2), min(w, c1 + 2)
            patch = np.s_[a:d, b_idx:e]
            core = np.s_[r - a:r1 - a, c - b_idx:c1 - b_idx]
            tex, vc = compute_glcm_b8_no_nodata_fill(sr[patch][..., 3], vb[patch], float(lo_all), float(hi_all))
            v_b = vb[r:r1, c:c1]
            v_c = vc[core]
            base_x = xb[r:r1, c:c1]
            aug_x = np.concatenate([base_x, tex[core]], axis=-1)
            if v_b.any():
                pred_b[r:r1, c:c1][v_b] = model_b.predict(base_x[v_b])
            if v_c.any():
                pred_c[r:r1, c:c1][v_c] = model_c.predict(aug_x[v_c])

    other_flag = other_object_review_flag(PREFIX, profile)
    pred_b[other_flag] = 99
    pred_c[other_flag] = 99

    write_raster(
        OUT_FINAL / f"{PREFIX}_klasifikasi_final.tif",
        np.stack([pred_b, pred_c, final_domain.astype(np.uint8), other_flag.astype(np.uint8)]),
        profile,
        [f"{best_family}_B_spektral", f"{best_family}_C_spektral_glcm", "domain_final_0_1", "plts_excluded_99"],
        99,
        model_family=best_family,
        classes="0=Air Bersih, 1=Air Keruh, 2=Alga/Gulma, 3=Keramba KJA, 99=PLTS/Awan/Luar Domain",
    )

    # Hitung luas tutupan (1 piksel 10x10m = 100 m2 = 0.01 Hektar)
    area_c = {}
    valid_c_in_dom = int(((pred_c != 99) & final_domain).sum())
    for cid, cname in CLASS_NAMES.items():
        px = int(((pred_c == cid) & final_domain).sum())
        area_c[str(cid)] = {
            "name": cname,
            "pixels": px,
            "hectares": round(px * 0.01, 2),
            "pct_of_classified_water": round(100.0 * px / max(valid_c_in_dom, 1), 2),
        }
    excl_px = int(((pred_c == 99) & final_domain).sum())
    area_summary = {
        "total_domain_pixels": int(final_domain.sum()),
        "total_domain_hectares": round(int(final_domain.sum()) * 0.01, 2),
        "classified_pixels": valid_c_in_dom,
        "classified_hectares": round(valid_c_in_dom * 0.01, 2),
        "excluded_plts_or_cloud_edge_pixels": excl_px,
        "excluded_hectares": round(excl_px * 0.01, 2),
        "classes_model_c": area_c,
    }

    # Buat peta visual perbandingan akhir
    valid_rgb = np.all(np.isfinite(sr) & (sr != -9999), axis=-1)
    rgb = stretch([sr[..., 2], sr[..., 1], sr[..., 0]], valid_rgb)
    vis_rgb = (rgb * 0.30).astype(np.uint8)
    vis_rgb[final_domain] = rgb[final_domain]

    panels = [("Citra RGB Asli (Domain Final)", vis_rgb), (f"Model {best_family}_B (Spektral)", COLORS[pred_b]), (f"Model {best_family}_C (Spektral + GLCM)", COLORS[pred_c])]
    thumb_w, thumb_h = 480, 560
    canvas = Image.new("RGB", (3 * thumb_w + 80, thumb_h + 185), (248, 250, 252))
    dr = ImageDraw.Draw(canvas)
    dr.text((20, 14), "HASIL FINAL KLASIFIKASI WADUK CIRATA (05 MEI 2025) — DATASET TERVERIFIKASI 4 KELAS", fill=(15, 23, 42), font=font(18))
    dr.text((20, 42), f"Model Terpilih: {best_family}_C (Macro-F1={cv_metrics[best_family+'_C']['macro_f1']:.4f}, F1 Alga={cv_metrics[best_family+'_C']['algae_f1']:.4f}) | Luas Domain: {area_summary['total_domain_hectares']:,.2f} Ha", fill=(51, 65, 85), font=font(13))

    for i, (title, arr) in enumerate(panels):
        im = Image.fromarray(arr)
        im.thumbnail((thumb_w, thumb_h), Image.Resampling.NEAREST)
        x0 = 20 + i * (thumb_w + 20)
        dr.text((x0, 74), title, fill=(15, 23, 42), font=font(14))
        canvas.paste(im, (x0, 98))

    y_leg = thumb_h + 110
    dr.text(
        (20, y_leg),
        f"Legenda & Luas Model {best_family}_C:   Biru = Air Bersih ({area_c['0']['hectares']:,.2f} Ha)   |   Cokelat = Air Keruh ({area_c['1']['hectares']:,.2f} Ha)   |   Hijau = Alga/Gulma ({area_c['2']['hectares']:,.2f} Ha)   |   Ungu = Keramba KJA ({area_c['3']['hectares']:,.2f} Ha)",
        fill=(15, 23, 42),
        font=font(13),
    )
    dr.text(
        (20, y_leg + 26),
        f"Abu-abu = PLTS M10 / Awan / Luar Domain ({area_summary['excluded_hectares']:,.2f} Ha di dalam domain). Evaluasi: Spatial CV 4-Fold berbasis poligon independen.",
        fill=(71, 85, 105),
        font=font(12),
    )
    canvas.save(OUT_FINAL / f"{PREFIX}_peta_klasifikasi_final.png")

    summary = {
        "prefix": PREFIX,
        "selected_family": best_family,
        "dataset_polygons": poly_meta,
        "total_eligible_pixels": int(eligible.sum()),
        "class_counts_eligible": {str(k): int((labels[eligible] == k).sum()) for k in range(4)},
        "spatial_cv_metrics": cv_metrics,
        "area_summary_hectares": area_summary,
    }
    save(OUT_FINAL / "ringkasan_final.json", summary)

    # Tulis laporan Markdown ringkas
    m_b = cv_metrics[f"{best_family}_B"]
    m_c = cv_metrics[f"{best_family}_C"]
    md_lines = [
        "# Laporan Final Klasifikasi Waduk Cirata (5 Mei 2025)",
        "",
        "## 1. Ringkasan Dataset & Domain Terverifikasi",
        f"- **Domain Final:** Poligon OSM + perluasan *inlet* Sungai Citarum selatan = **{area_summary['total_domain_pixels']:,} piksel ({area_summary['total_domain_hectares']:,.2f} Ha)**.",
        f"- **Sampel Terverifikasi Pengguna (11 Poligon / {int(eligible.sum()):,} piksel valid):**",
        f"  - Air Jernih (`M01, M02`): {summary['class_counts_eligible']['0']} piksel",
        f"  - Air Keruh (`M11, M12, M13 [3x3], M14`): {summary['class_counts_eligible']['1']} piksel",
        f"  - Alga/Gulma (`M05, M06`): {summary['class_counts_eligible']['2']} piksel",
        f"  - Keramba KJA (`M07, M08, M09`): {summary['class_counts_eligible']['3']} piksel",
        "  - Dikecualikan (`99`): `M03, M04` (belum pasti dasar/keruh) dan `M10` (PLTS Terapung).",
        "",
        "## 2. Evaluasi Spatial Block Cross-Validation (4-Fold Independen per Poligon)",
        "",
        "| Model | Macro-F1 (4 Kelas) | Precision Alga | Recall Alga | F1 Alga/Gulma | Keramba → Alga | Keruh → Alga |",
        "|---|---:|---:|---:|---:|---:|---:|",
        f"| `{best_family}_B` (Spektral 8 Fitur) | {m_b['macro_f1']:.4f} | {m_b['algae_precision']:.4f} | {m_b['algae_recall']:.4f} | {m_b['algae_f1']:.4f} | {m_b['cage_to_algae_num']}/{m_b['cage_to_algae_den']} | {m_b['turbid_to_algae_num']}/{m_b['turbid_to_algae_den']} |",
        f"| `{best_family}_C` (Spektral + GLCM 12 Fitur) | **{m_c['macro_f1']:.4f}** | **{m_c['algae_precision']:.4f}** | **{m_c['algae_recall']:.4f}** | **{m_c['algae_f1']:.4f}** | **{m_c['cage_to_algae_num']}/{m_c['cage_to_algae_den']}** | **{m_c['turbid_to_algae_num']}/{m_c['turbid_to_algae_den']}** |",
        "",
        f"## 3. Estimasi Luas Tutupan Waduk Cirata (5 Mei 2025) — Model `{best_family}_C`",
        "",
        "| Kelas | Piksel | Luas (Hektar) | Persentase Air Terklasifikasi |",
        "|---|---:|---:|---:|",
    ]
    for cid in ("0", "1", "2", "3"):
        c_info = area_c[cid]
        md_lines.append(f"| {c_info['name']} | {c_info['pixels']:,} | **{c_info['hectares']:,.2f} Ha** | {c_info['pct_of_classified_water']:.2f}% |")
    md_lines.append(f"| PLTS / Awan / Tepi Tak Teramati (`99`) | {excl_px:,} | {area_summary['excluded_hectares']:,.2f} Ha | - |")
    md_lines.append("")
    md_lines.append("![Peta Klasifikasi Final Cirata 2025](cirata_20250505_peta_klasifikasi_final.png)")
    (OUT_FINAL / "LAPORAN_FINAL_CIRATA_2025.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print("Selesai! Hasil tersimpan di hasil/final_tubes/")


if __name__ == "__main__":
    main()
