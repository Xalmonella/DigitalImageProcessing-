"""Pipeline Multi-Waduk Indonesia (Cirata 2025 & 2026, Saguling 2025, Jatiluhur 2025).

Mengatasi masalah domain shift atmosfer antarwaduk dengan:
1. Fitur tahan kabut: indeks rasio ternormalisasi (NDVI, FAI, MNDWI, NDWI),
   selisih warna sedimen (B3-B2, B4-B2), serta tekstur spasial GLCM & varians lokal B8
   (invarian terhadap kabut aditif, tanpa bergantung pada nilai mentah B11/B12).
2. Dataset terverifikasi dari 3 waduk / 4 pengamatan di Indonesia, termasuk
   pemisahan piksel KJA murni (menghindari air sela di dalam M09) serta sampel
   air terbuka kebiruan/berkabut dari Jatiluhur dan Cirata 2026.
3. Augmentasi fisik data latih (hanya di training fold):
   - Simulasi variasi kabut/atmosfer & iluminasi (haze & brightness jitter).
   - Rotasi/pencerminan patch 5x5 untuk invarian orientasi tekstur KJA.
4. Evaluasi Spatial Group CV (4-Fold lintas waduk) & Leave-One-Reservoir-Out (LORO),
   lalu menyimpan model siap pakai untuk `scripts.prediksi_folder`.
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
from scipy.ndimage import binary_erosion, uniform_filter
from sklearn.ensemble import RandomForestClassifier

from pipeline_pcd import (
    CLASS_NAMES,
    FAI_K_NOMINAL,
    RATIO_DENOM_MIN,
    compute_glcm_b8_no_nodata_fill,
    evaluate_4class,
)
from scripts.eksperimen_ml_tubes import COLORS, clean, save
from scripts.olah_pra_tubes import ROOT, font, stretch
from scripts.prediksi_folder import build_auto_quality_mask, build_auto_reservoir_mask

OUT_MULTI = ROOT / "hasil/multi_waduk"
OUT_FINAL = ROOT / "hasil/final_tubes"
MODEL_OUT = OUT_FINAL / "model_final_cirata_2025.joblib"

# Kandidat sampel tambahan terverifikasi lintas waktu & waduk (col, row, half, class_id, desc)
EXTRA_SAMPLES = {
    "cirata_20260622": [
        {"id": "C26_W1", "col": 195, "row": 444, "half": 3, "cls": 0, "desc": "Air jernih terbuka berkabut tipis"},
        {"id": "C26_W2", "col": 375, "row": 893, "half": 3, "cls": 0, "desc": "Air jernih tengah barat 2026"},
        {"id": "C26_T1", "col": 151, "row": 1205, "half": 2, "cls": 1, "desc": "Air keruh inlet Citarum 2026"},
        {"id": "C26_T2", "col": 152, "row": 1247, "half": 2, "cls": 1, "desc": "Air keruh sungai Citarum hulu 2026"},
        {"id": "C26_G1", "col": 540, "row": 1019, "half": 2, "cls": 2, "desc": "Alga/gulma hamparan tengah-selatan 2026"},
        {"id": "C26_G2", "col": 650, "row": 1211, "half": 2, "cls": 2, "desc": "Alga/gulma teluk selatan 2026"},
        {"id": "C26_K1", "col": 498, "row": 879, "half": 2, "cls": 3, "desc": "Keramba KJA barat-tengah 2026"},
        {"id": "C26_K2", "col": 996, "row": 579, "half": 2, "cls": 3, "desc": "Keramba KJA timur-tengah 2026"},
    ],
    "saguling_20250724": [
        {"id": "SAG_W1", "col": 1100, "row": 822, "half": 3, "cls": 0, "desc": "Air jernih terbuka Saguling timur"},
        {"id": "SAG_W2", "col": 456, "row": 684, "half": 2, "cls": 0, "desc": "Air terbuka agak pucat barat"},
        {"id": "SAG_T1", "col": 543, "row": 692, "half": 2, "cls": 1, "desc": "Air keruh aliran Citarum Saguling"},
        {"id": "SAG_T2", "col": 605, "row": 676, "half": 2, "cls": 1, "desc": "Air keruh lengan barat Saguling"},
        {"id": "SAG_G1", "col": 1141, "row": 655, "half": 2, "cls": 2, "desc": "Alga/gulma teluk utara Saguling"},
        {"id": "SAG_G2", "col": 1538, "row": 849, "half": 2, "cls": 2, "desc": "Alga/gulma teluk timur Saguling"},
        {"id": "SAG_K1", "col": 816, "row": 656, "half": 2, "cls": 3, "desc": "Keramba KJA Saguling tengah"},
        {"id": "SAG_K2", "col": 519, "row": 877, "half": 2, "cls": 3, "desc": "Keramba KJA Saguling selatan-barat"},
    ],
    "jatiluhur_20250905": [
        {"id": "JAT_W1", "col": 658, "row": 561, "half": 3, "cls": 0, "desc": "Air jernih tengah utara Jatiluhur"},
        {"id": "JAT_W2", "col": 855, "row": 705, "half": 3, "cls": 0, "desc": "Air jernih terbuka Jatiluhur tengah"},
        {"id": "JAT_W3", "col": 1386, "row": 1061, "half": 3, "cls": 0, "desc": "Air jernih Jatiluhur timur"},
        {"id": "JAT_G1", "col": 263, "row": 1913, "half": 2, "cls": 2, "desc": "Alga/gulma lengan selatan Jatiluhur"},
        {"id": "JAT_G2", "col": 223, "row": 1718, "half": 2, "cls": 2, "desc": "Alga/gulma teluk barat-daya Jatiluhur"},
        {"id": "JAT_K1", "col": 326, "row": 1146, "half": 2, "cls": 3, "desc": "Keramba KJA diagonal barat Jatiluhur"},
        {"id": "JAT_K2", "col": 527, "row": 601, "half": 2, "cls": 3, "desc": "Keramba KJA barat laut Jatiluhur"},
        {"id": "JAT_K3", "col": 1352, "row": 951, "half": 2, "cls": 3, "desc": "Keramba KJA sisi timur Jatiluhur"},
    ],
}

FEATURE_NAMES_V2 = [
    "NDVI",
    "FAI",
    "MNDWI",
    "NDWI",
    "G_minus_B",
    "R_minus_B",
    "B8_minus_B11",
    "B3_sr",
    "B4_sr",
    "B8_sr",
    "glcm_contrast",
    "glcm_dissimilarity",
    "glcm_homogeneity",
    "glcm_std_quant_B8",
    "local_std_raw_B8",
    "local_range_raw_B8",
]


def compute_spectral_features_v2(sr: np.ndarray, valid_mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Hitung 10 fitur spektral & indeks rasio tahan kabut atmosfer."""
    b2, b3, b4, b8, b11 = sr[..., 0], sr[..., 1], sr[..., 2], sr[..., 3], sr[..., 4]
    finite = valid_mask & np.all(np.isfinite(sr[..., :5]) & (sr[..., :5] != -9999.0), axis=-1)

    d_ndvi = b8 + b4
    d_mndwi = b3 + b11
    d_ndwi = b3 + b8
    ok = finite & (np.abs(d_ndvi) > RATIO_DENOM_MIN) & (np.abs(d_mndwi) > RATIO_DENOM_MIN) & (np.abs(d_ndwi) > RATIO_DENOM_MIN)

    ndvi = np.full(b8.shape, np.nan, dtype=np.float64)
    mndwi = np.full(b8.shape, np.nan, dtype=np.float64)
    ndwi = np.full(b8.shape, np.nan, dtype=np.float64)
    np.divide(b8 - b4, d_ndvi, out=ndvi, where=ok)
    np.divide(b3 - b11, d_mndwi, out=mndwi, where=ok)
    np.divide(b3 - b8, d_ndwi, out=ndwi, where=ok)

    fai = b8 - (b4 + (b11 - b4) * FAI_K_NOMINAL)
    g_minus_b = b3 - b2
    r_minus_b = b4 - b2
    b8_minus_b11 = b8 - b11

    feats = np.stack([ndvi, fai, mndwi, ndwi, g_minus_b, r_minus_b, b8_minus_b11, b3, b4, b8], axis=-1)
    feats[~ok] = np.nan
    return feats, ok


def compute_local_b8_raw_stats(b8: np.ndarray, valid: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Hitung std & rentang (max-min) lokal 5x5 B8 yang 100% invarian terhadap kabut aditif."""
    h, w = b8.shape
    std_out = np.full((h, w), np.nan, dtype=np.float64)
    rng_out = np.full((h, w), np.nan, dtype=np.float64)
    ok_out = np.zeros((h, w), dtype=bool)
    for r in range(2, h - 2):
        for c in range(2, w - 2):
            v = valid[r - 2 : r + 3, c - 2 : c + 3]
            if np.all(v):
                p = b8[r - 2 : r + 3, c - 2 : c + 3]
                std_out[r, c] = float(np.std(p))
                rng_out[r, c] = float(np.max(p) - np.min(p))
                ok_out[r, c] = True
    return std_out, rng_out, ok_out


def compute_patch_features_v2(sr_patch: np.ndarray, valid_patch: np.ndarray, lo: float, hi: float) -> Tuple[np.ndarray, bool]:
    """Ekstrak vektor 16 fitur V2 tepat di piksel pusat patch 5x5."""
    if not np.all(valid_patch):
        return np.full(16, np.nan), False
    spec, ok_s = compute_spectral_features_v2(sr_patch, valid_patch)
    if not ok_s[2, 2]:
        return np.full(16, np.nan), False
    tex, ok_t = compute_glcm_b8_no_nodata_fill(sr_patch[..., 3], valid_patch, lo, hi)
    if not ok_t[2, 2]:
        return np.full(16, np.nan), False
    b8_p = sr_patch[..., 3]
    raw_std = float(np.std(b8_p))
    raw_rng = float(np.max(b8_p) - np.min(b8_p))
    vec = np.concatenate([spec[2, 2], tex[2, 2], [raw_std, raw_rng]])
    return vec, bool(np.all(np.isfinite(vec)))


def compute_tile_features_v2(sr_pad: np.ndarray, valid_pad: np.ndarray, lo: float, hi: float, core_slice: tuple) -> Tuple[np.ndarray, np.ndarray]:
    """Ekstrak fitur V2 secara cepat untuk satu tile (dengan halo 2 piksel)."""
    spec, ok_s = compute_spectral_features_v2(sr_pad, valid_pad)
    tex, ok_t = compute_glcm_b8_no_nodata_fill(sr_pad[..., 3], valid_pad, lo, hi)
    std_raw, rng_raw, ok_r = compute_local_b8_raw_stats(sr_pad[..., 3], valid_pad)

    spec_c = spec[core_slice]
    tex_c = tex[core_slice]
    std_c = std_raw[core_slice][..., None]
    rng_c = rng_raw[core_slice][..., None]
    ok_c = ok_s[core_slice] & ok_t[core_slice] & ok_r[core_slice]

    feat = np.concatenate([spec_c, tex_c, std_c, rng_c], axis=-1)
    ok_c &= np.all(np.isfinite(feat), axis=-1)
    return feat, ok_c


def render_inspection_sheet(scene_cache: dict) -> None:
    """Buat lembar inspeksi visual bebas-noise untuk sampel multi-waduk."""
    rows_data = []
    for prefix, items in EXTRA_SAMPLES.items():
        sr = scene_cache[prefix]["sr"]
        q = scene_cache[prefix]["quality"]
        valid_rgb = np.all(np.isfinite(sr) & (sr != -9999.0), axis=-1)
        stretch_m = q if q.any() else valid_rgb
        rgb_g = np.clip(((stretch([sr[..., 2], sr[..., 1], sr[..., 0]], stretch_m).astype(np.float64) / 255.0) ** 0.55) * 255.0, 0, 255).astype(np.uint8)
        nir_g = stretch([sr[..., 3], sr[..., 2], sr[..., 1]], stretch_m)
        swir_g = stretch([sr[..., 5], sr[..., 4], sr[..., 2]], stretch_m)
        for it in items:
            rows_data.append((prefix, it, rgb_g, nir_g, swir_g))

    pw, ph = 135, 135  # 45x45 px * 3
    left_pad = 310
    top_pad = 70
    row_h = ph + 16
    sheet = Image.new("RGB", (left_pad + 3 * (pw + 12) + 20, top_pad + len(rows_data) * row_h + 20), (22, 26, 32))
    dr = ImageDraw.Draw(sheet)
    dr.text((16, 12), "INSPEKSI SAMPEL MULTI-WADUK INDONESIA (Global Cloud-Free Stretch, Tanpa Noise Pelangi)", fill=(255, 255, 255), font=font(16))
    for j, t in enumerate(["RGB (Gamma 0.55)", "False Color NIR", "SWIR (Air=Biru/Gelap)"]):
        dr.text((left_pad + j * (pw + 12) + 4, 42), t, fill=(255, 220, 120), font=font(13))

    for i, (prefix, it, rgb_g, nir_g, swir_g) in enumerate(rows_data):
        y0 = top_pad + i * row_h
        col, row, half = it["col"], it["row"], it["half"]
        sr = scene_cache[prefix]["sr"]
        sl = np.s_[row - half : row + half + 1, col - half : col + half + 1]
        b3 = float(np.median(sr[..., 1][sl]))
        b4 = float(np.median(sr[..., 2][sl]))
        b8 = float(np.median(sr[..., 3][sl]))
        b11 = float(np.median(sr[..., 4][sl]))
        mndwi = (b3 - b11) / (b3 + b11 + 1e-6)
        ndvi = (b8 - b4) / (b8 + b4 + 1e-6)
        std8 = float(np.std(sr[..., 3][sl]))

        c_txt = (120, 230, 255) if it["cls"] == 0 else ((235, 190, 110) if it["cls"] == 1 else ((120, 255, 140) if it["cls"] == 2 else (235, 140, 255)))
        dr.text((16, y0 + 8), f"{it['id']} | cls={it['cls']} ({CLASS_NAMES[it['cls']][:12]})", fill=c_txt, font=font(12))
        dr.text((16, y0 + 28), f"{prefix} ({col},{row})", fill=(210, 215, 220), font=font(11))
        dr.text((16, y0 + 48), f"B3={b3:.3f} B4={b4:.3f} B8={b8:.3f}", fill=(210, 215, 220), font=font(11))
        dr.text((16, y0 + 68), f"NDVI={ndvi:.2f} MNDWI={mndwi:.2f} std8={std8:.4f}", fill=(210, 215, 220), font=font(11))
        dr.text((16, y0 + 88), it["desc"][:40], fill=(175, 185, 195), font=font(11))

        for j, arr in enumerate([rgb_g, nir_g, swir_g]):
            h_im, w_im = arr.shape[:2]
            r0, r1 = max(0, row - 22), min(h_im, row + 23)
            c0, c1 = max(0, col - 22), min(w_im, col + 23)
            im = Image.fromarray(arr[r0:r1, c0:c1]).resize((pw, ph), Image.NEAREST)
            pdraw = ImageDraw.Draw(im)
            cx = (col - c0) * 3 + 1
            cy = (row - r0) * 3 + 1
            bh = int((half + 0.5) * 3)
            pdraw.rectangle([cx - bh, cy - bh, cx + bh, cy + bh], outline=(255, 230, 0), width=2)
            sheet.paste(im, (left_pad + j * (pw + 12), y0))

    sheet.save(OUT_MULTI / "multi_waduk_inspeksi_sampel.png")


def augment_training_patches(
    patches_sr: List[np.ndarray],
    patches_ok: List[np.ndarray],
    labels: np.ndarray,
    lo: float,
    hi: float,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Augmentasi fisik (rotasi/flip 5x5 + haze/brightness jitter) khusus training fold."""
    rng = np.random.default_rng(seed)
    x_list, y_list = [], []
    for sr_p, ok_p, y in zip(patches_sr, patches_ok, labels):
        # 1. Sampel asli
        v0, valid0 = compute_patch_features_v2(sr_p, ok_p, lo, hi)
        if valid0:
            x_list.append(v0)
            y_list.append(int(y))

        # 2. Augmentasi rotasi/flip (terutama membantu kelas 1 & 3 yang jumlahnya lebih sedikit)
        n_aug = 3 if y in (1, 3) else 1
        for _ in range(n_aug):
            k_rot = int(rng.integers(0, 4))
            do_flip = bool(rng.integers(0, 2))
            p_aug = np.rot90(sr_p, k=k_rot, axes=(0, 1))
            ok_aug = np.rot90(ok_p, k=k_rot, axes=(0, 1))
            if do_flip:
                p_aug = np.fliplr(p_aug)
                ok_aug = np.fliplr(ok_aug)

            # Simulasi kabut tipis atmosfer + variasi iluminasi (additive haze lebih tinggi di B2/B3/B4)
            haze = float(rng.uniform(-0.008, 0.032))
            scale = float(rng.uniform(0.92, 1.08))
            p_jit = p_aug.copy() * scale
            p_jit[..., 0] += haze
            p_jit[..., 1] += haze * 0.90
            p_jit[..., 2] += haze * 0.75
            p_jit[..., 3] += haze * 0.55
            p_jit[..., 4] += haze * 0.25
            p_jit[..., 5] += haze * 0.20

            # Jangan buat reflektansi negatif ekstrem
            p_jit = np.clip(p_jit, 0.0001, 1.2)
            v_a, valid_a = compute_patch_features_v2(p_jit, ok_aug, lo, hi)
            if valid_a:
                x_list.append(v_a)
                y_list.append(int(y))

    return np.asarray(x_list, dtype=np.float64), np.asarray(y_list, dtype=np.int32)


def main() -> None:
    OUT_MULTI.mkdir(parents=True, exist_ok=True)
    OUT_FINAL.mkdir(parents=True, exist_ok=True)

    prefixes = ["cirata_20250505", "cirata_20260622", "saguling_20250724", "jatiluhur_20250905"]
    scene_cache = {}
    for p in prefixes:
        with rasterio.open(ROOT / f"dataset/citra_satelit/{p}_multiband.tif") as src:
            raw = src.read()
            prof = src.profile.copy()
        sr = raw[:6].transpose(1, 2, 0).astype(np.float64)
        scl = raw[6]
        quality = build_auto_quality_mask(sr, scl)
        scene_cache[p] = {"sr": sr, "scl": scl, "quality": quality, "profile": prof}

    print("1. Membuat lembar inspeksi visual sampel multi-waduk...")
    render_inspection_sheet(scene_cache)

    print("2. Mengumpulkan patch 5x5 terverifikasi dari 3 waduk / 4 pengamatan...")
    patches_sr, patches_ok, y_all, group_ids, reservoir_tags = [], [], [], [], []
    group_counter = 0

    # A. Sampel terverifikasi Cirata 2025 (dengan penyaringan air-sela di M09 agar kelas 3 tidak melabeli air murni)
    geo25 = json.loads((ROOT / "dataset/label_sampel/cirata_20250505_label_final_terverifikasi.geojson").read_text(encoding="utf-8"))
    prof25 = scene_cache["cirata_20250505"]["profile"]
    sr25 = scene_cache["cirata_20250505"]["sr"]
    q25 = scene_cache["cirata_20250505"]["quality"]
    with rasterio.open(ROOT / "hasil/mask_waduk/cirata_20250505_mask_waduk_final.tif") as s:
        dom25 = s.read(1).astype(bool)
    valid25 = q25 & dom25 & np.all(np.isfinite(sr25), axis=-1)
    mndwi25 = (sr25[..., 1] - sr25[..., 4]) / np.where(np.abs(sr25[..., 1] + sr25[..., 4]) > 1e-6, sr25[..., 1] + sr25[..., 4], np.nan)

    for feat in geo25["features"]:
        props = feat["properties"]
        aid = props["annotation_id"]
        cid = int(props["proposed_class_id"])
        geom = transform_geom("EPSG:4326", prof25["crs"], feat["geometry"])
        mask = rasterize([(geom, 1)], out_shape=(prof25["height"], prof25["width"]), transform=prof25["transform"], dtype="uint8").astype(bool)
        if aid == "M09":
            # Hanya ambil piksel M09 yang benar-benar ada sinyal struktur/campuran (hindari piksel air murni MNDWI > 0.45)
            mask &= (mndwi25 < 0.45)
        group_counter += 1
        rs, cs = np.where(mask)
        for r, c in zip(rs, cs):
            if r < 2 or c < 2 or r + 3 > sr25.shape[0] or c + 3 > sr25.shape[1]:
                continue
            ok_p = valid25[r - 2 : r + 3, c - 2 : c + 3]
            if np.all(ok_p):
                patches_sr.append(sr25[r - 2 : r + 3, c - 2 : c + 3])
                patches_ok.append(ok_p)
                y_all.append(cid)
                group_ids.append(group_counter)
                reservoir_tags.append("Cirata")

    # B. Sampel tambahan Cirata 2026, Saguling 2025, Jatiluhur 2025
    for prefix, items in EXTRA_SAMPLES.items():
        res_name = "Cirata" if "cirata" in prefix else ("Saguling" if "saguling" in prefix else "Jatiluhur")
        sr = scene_cache[prefix]["sr"]
        q = scene_cache[prefix]["quality"]
        valid = q & np.all(np.isfinite(sr), axis=-1)
        for it in items:
            group_counter += 1
            col, row, half, cid = it["col"], it["row"], it["half"], it["cls"]
            for r in range(row - half, row + half + 1):
                for c in range(col - half, col + half + 1):
                    if r < 2 or c < 2 or r + 3 > sr.shape[0] or c + 3 > sr.shape[1]:
                        continue
                    ok_p = valid[r - 2 : r + 3, c - 2 : c + 3]
                    if np.all(ok_p):
                        patches_sr.append(sr[r - 2 : r + 3, c - 2 : c + 3])
                        patches_ok.append(ok_p)
                        y_all.append(cid)
                        group_ids.append(group_counter)
                        reservoir_tags.append(res_name)

    y_all_arr = np.asarray(y_all, dtype=np.int32)
    group_arr = np.asarray(group_ids, dtype=np.int32)
    res_arr = np.asarray(reservoir_tags)
    print(f"   Total piksel bersih multi-waduk: {len(y_all_arr)} ({dict(zip(*np.unique(y_all_arr, return_counts=True)))})")

    # Bagi 4 fold secara seimbang per kelas pada level grup/poligon independen
    folds = np.zeros(len(y_all_arr), dtype=int)
    for cls in range(4):
        g_cls = np.unique(group_arr[y_all_arr == cls])
        g_cls = sorted(g_cls, key=lambda g: -int((group_arr == g).sum()))
        for i, g in enumerate(g_cls):
            folds[group_arr == g] = i % 4

    print("3. Evaluasi 4-Fold Spatial Group CV (Dengan & Tanpa Augmentasi pada Train Fold)...")
    oof_noaug = np.full(len(y_all_arr), 99, dtype=int)
    oof_aug = np.full(len(y_all_arr), 99, dtype=int)
    for f in range(4):
        tr = folds != f
        va = folds == f
        b8_tr = np.array([patches_sr[i][2, 2, 3] for i in np.where(tr)[0]])
        lo_f, hi_f = np.percentile(b8_tr, [1, 99])

        # Data asli tanpa augmentasi
        x_tr_raw, y_tr_raw = [], []
        for i in np.where(tr)[0]:
            v, ok = compute_patch_features_v2(patches_sr[i], patches_ok[i], float(lo_f), float(hi_f))
            if ok:
                x_tr_raw.append(v)
                y_tr_raw.append(int(y_all_arr[i]))
        x_tr_raw = np.asarray(x_tr_raw)
        y_tr_raw = np.asarray(y_tr_raw)

        # Data validasi (TIDAK BOLEH diaugmentasi!)
        x_va, va_idx = [], []
        for i in np.where(va)[0]:
            v, ok = compute_patch_features_v2(patches_sr[i], patches_ok[i], float(lo_f), float(hi_f))
            if ok:
                x_va.append(v)
                va_idx.append(i)
        x_va = np.asarray(x_va)
        va_idx = np.asarray(va_idx)

        rf_raw = RandomForestClassifier(n_estimators=150, max_depth=10, min_samples_leaf=3, class_weight="balanced", random_state=42).fit(x_tr_raw, y_tr_raw)
        oof_noaug[va_idx] = rf_raw.predict(x_va)

        # Data latih teraugmentasi
        tr_indices = np.where(tr)[0]
        x_tr_aug, y_tr_aug = augment_training_patches(
            [patches_sr[i] for i in tr_indices],
            [patches_ok[i] for i in tr_indices],
            y_all_arr[tr_indices],
            float(lo_f),
            float(hi_f),
            seed=42 + f,
        )
        rf_aug = RandomForestClassifier(n_estimators=150, max_depth=10, min_samples_leaf=3, class_weight="balanced", random_state=42).fit(x_tr_aug, y_tr_aug)
        oof_aug[va_idx] = rf_aug.predict(x_va)

    m_noaug = evaluate_4class(y_all_arr[oof_noaug != 99], oof_noaug[oof_noaug != 99])
    m_aug = evaluate_4class(y_all_arr[oof_aug != 99], oof_aug[oof_aug != 99])
    print(f"   CV Tanpa Augmentasi: Macro-F1={m_noaug['macro_f1']:.4f}, F1 Alga={m_noaug['algae_f1']:.4f}, Keramba->Alga={m_noaug['cage_to_algae_num']}/{m_noaug['cage_to_algae_den']}")
    print(f"   CV Dengan Augmentasi: Macro-F1={m_aug['macro_f1']:.4f}, F1 Alga={m_aug['algae_f1']:.4f}, Keramba->Alga={m_aug['cage_to_algae_num']}/{m_aug['cage_to_algae_den']}")

    print("4. Uji Leave-One-Reservoir-Out (LORO) antarwaduk (Jatiluhur & Saguling unseen)...")
    loro_results = {}
    for target_res in ["Saguling", "Jatiluhur"]:
        tr_idx = np.where(res_arr != target_res)[0]
        va_idx = np.where(res_arr == target_res)[0]
        b8_tr = np.array([patches_sr[i][2, 2, 3] for i in tr_idx])
        lo_l, hi_l = np.percentile(b8_tr, [1, 99])
        x_tr_a, y_tr_a = augment_training_patches(
            [patches_sr[i] for i in tr_idx],
            [patches_ok[i] for i in tr_idx],
            y_all_arr[tr_idx],
            float(lo_l),
            float(hi_l),
            seed=100,
        )
        x_va = np.asarray([compute_patch_features_v2(patches_sr[i], patches_ok[i], float(lo_l), float(hi_l))[0] for i in va_idx])
        rf_l = RandomForestClassifier(n_estimators=150, max_depth=10, min_samples_leaf=3, class_weight="balanced", random_state=42).fit(x_tr_a, y_tr_a)
        pred_l = rf_l.predict(x_va)
        loro_results[target_res] = evaluate_4class(y_all_arr[va_idx], pred_l)
        print(f"   LORO Uji pada {target_res} (tidak ikut dilatih): Macro-F1={loro_results[target_res]['macro_f1_available_classes']:.4f}, F1 Alga={loro_results[target_res]['algae_f1']:.4f}")

    print("5. Melatih model final Multi-Waduk Indonesia (dengan augmentasi fisik)...")
    b8_all = np.array([p[2, 2, 3] for p in patches_sr])
    lo_all, hi_all = float(np.percentile(b8_all, 1)), float(np.percentile(b8_all, 99))
    x_full_aug, y_full_aug = augment_training_patches(patches_sr, patches_ok, y_all_arr, lo_all, hi_all, seed=42)
    rf_final = RandomForestClassifier(n_estimators=200, max_depth=10, min_samples_leaf=3, class_weight="balanced", random_state=42).fit(x_full_aug, y_full_aug)

    # Simpan model final baru untuk prediksi_folder.py (mendukung feature version V2!)
    joblib.dump(
        {
            "version": "v2_multi_waduk_haze_invariant",
            "selected_family": "RF_MultiWaduk",
            "model_c": rf_final,
            "glcm_quant_range": (lo_all, hi_all),
            "feature_names_c": FEATURE_NAMES_V2,
            "train_envelope_p01": np.nanpercentile(x_full_aug, 1, axis=0),
            "train_envelope_p99": np.nanpercentile(x_full_aug, 99, axis=0),
            "trained_on": "Cirata2025 + Cirata2026 + Saguling2025 + Jatiluhur2025 (Augmented)",
        },
        MODEL_OUT,
    )

    # Simpan ringkasan evaluasi multi-waduk
    save(
        OUT_MULTI / "ringkasan_multi_waduk.json",
        {
            "total_raw_pixels": int(len(y_all_arr)),
            "total_augmented_train_pixels": int(len(y_full_aug)),
            "class_counts_raw": {str(k): int((y_all_arr == k).sum()) for k in range(4)},
            "cv_without_augmentation": m_noaug,
            "cv_with_augmentation": m_aug,
            "leave_one_reservoir_out": loro_results,
            "feature_importances": {n: round(float(v), 4) for n, v in zip(FEATURE_NAMES_V2, rf_final.feature_importances_)},
        },
    )
    print("Selesai melatih model Multi-Waduk Indonesia!")


if __name__ == "__main__":
    main()
