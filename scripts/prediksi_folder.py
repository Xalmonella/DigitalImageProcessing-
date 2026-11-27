"""Prediksi Otomatis Berbasis Folder untuk Citra Sentinel-2 Waduk Indonesia.

Cara pakai:
  1. Taruh file GeoTIFF Sentinel-2 (minimal 6 band: B2, B3, B4, B8, B11, B12,
     opsional band 7 SCL) ke dalam folder `input_citra/`.
  2. Jalankan:
       python -m scripts.prediksi_folder
     Atau tentukan folder khusus:
       python -m scripts.prediksi_folder --input dataset/citra_satelit --pola "*saguling*.tif"

Keluaran per file tersimpan di `hasil/prediksi_folder/<nama_file>/`:
  - <nama>_klasifikasi.tif  (GeoTIFF 4 kelas + domain mask)
  - <nama>_peta_analisis.png (RGB, Auto-Mask Waduk, Peta Klasifikasi & Luas Ha)
  - <nama>_ringkasan.json   (Statistik luas & pemeriksaan domain shift)
  - <nama>_laporan.md       (Laporan ringkas siap baca)
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Tuple

import joblib
import numpy as np
import rasterio
from PIL import Image, ImageDraw
from scipy.ndimage import binary_dilation, binary_erosion, binary_fill_holes, binary_opening, label

from pipeline_pcd import CLASS_NAMES, compute_glcm_b8_no_nodata_fill, extract_features_b
from scripts.eksperimen_ml_tubes import COLORS, save
from scripts.olah_pra_tubes import ROOT, font, stretch, write_raster

MODEL_PATH = ROOT / "hasil/final_tubes/model_final_cirata_2025.joblib"
DEFAULT_INPUT = ROOT / "input_citra"
DEFAULT_OUTPUT = ROOT / "hasil/prediksi_folder"


def build_auto_quality_mask(sr: np.ndarray, scl: np.ndarray | None) -> np.ndarray:
    """Bangun mask kualitas otomatis (mendukung citra dengan atau tanpa band SCL)."""
    valid = np.all(np.isfinite(sr) & (sr != -9999.0) & (sr >= -0.05) & (sr <= 1.5), axis=-1)
    if scl is not None:
        bad_scl = np.isin(scl, [0, 1, 3, 8, 9, 10, 11])
        cloud_buf = binary_dilation(np.isin(scl, [3, 8, 9, 10]), iterations=2)
        valid &= (~bad_scl) & (~cloud_buf)
    return valid


def build_auto_reservoir_mask(sr: np.ndarray, quality: np.ndarray) -> np.ndarray:
    """Deteksi otomatis badan air waduk Indonesia termasuk hamparan eceng gondok terapung."""
    b3, b8, b11, b12 = sr[..., 1], sr[..., 3], sr[..., 4], sr[..., 5]
    mndwi = (b3 - b11) / np.where(np.abs(b3 + b11) > 1e-6, b3 + b11, np.nan)
    water_seed = quality & (mndwi > 0.10) & (b8 < 0.08)

    lbl, n = label(water_seed)
    if n == 0:
        return np.zeros(quality.shape, dtype=bool)
    sizes = np.bincount(lbl.ravel())
    sizes[0] = 0
    max_size = int(sizes.max())
    # Pertahankan komponen air utama dan komponen besar >= 3% dari air utama (jika terbelah jembatan/gulma)
    keep_ids = np.where(sizes >= max(100, int(0.03 * max_size)))[0]
    basin_core = np.isin(lbl, keep_ids)

    # Tangkap hamparan eceng gondok & KJA basah yang terhubung langsung ke badan air
    # (eceng gondok terapung memiliki SWIR B11 < 0.128 & MNDWI > -0.40, berbeda dari hutan bukit B11 ~ 0.17)
    wet_surface = quality & (mndwi > -0.40) & (b11 < 0.128) & (b12 < 0.058)
    wet_clean = basin_core | binary_opening(wet_surface, iterations=1)
    lbl2, _ = label(wet_clean)
    touch_ids = np.unique(lbl2[basin_core & (lbl2 > 0)])
    base_dom = np.isin(lbl2, touch_ids)

    # Tutup lubang kecil internal (<= 1000 px = 10 Ha) tanpa menutup pulau daratan besar
    holes = binary_fill_holes(base_dom) & (~base_dom)
    h_lbl, _ = label(holes)
    h_sizes = np.bincount(h_lbl.ravel())
    small_holes = np.isin(h_lbl, np.where((h_sizes > 0) & (h_sizes <= 1000))[0])

    expanded = binary_dilation(base_dom | small_holes, iterations=2)
    dry_land = (b11 > 0.14) & (mndwi < -0.42)
    return expanded & (~dry_land)


def process_tiff(tif_path: Path, bundle: dict, out_dir: Path) -> dict:
    """Jalankan deteksi lengkap pada satu file GeoTIFF waduk."""
    stem = tif_path.stem
    target_dir = out_dir / stem
    target_dir.mkdir(parents=True, exist_ok=True)

    with rasterio.open(tif_path) as src:
        if src.count < 6:
            raise ValueError(
                f"{tif_path.name} hanya memiliki {src.count} band. "
                "Dibutuhkan minimal 6 band Sentinel-2 [B2, B3, B4, B8, B11, B12]."
            )
        raw = src.read()
        profile = src.profile.copy()
        res_x, res_y = abs(float(src.res[0])), abs(float(src.res[1]))
        px_area_ha = (res_x * res_y) / 10000.0

    sr = raw[:6].transpose(1, 2, 0).astype(np.float64)
    scl = raw[6] if raw.shape[0] >= 7 else None

    # Deteksi otomatis apakah data masih dalam skala DN (0-10000) atau sudah reflektansi (0-1)
    finite_vals = sr[np.isfinite(sr) & (sr != -9999.0)]
    scale_converted = False
    if finite_vals.size > 0 and np.percentile(finite_vals, 95) > 2.0:
        sr = np.where((sr != -9999.0) & np.isfinite(sr), sr * 0.0001, np.nan)
        scale_converted = True

    quality = build_auto_quality_mask(sr, scl)
    reservoir_mask = build_auto_reservoir_mask(sr, quality)

    lo_all, hi_all = bundle["glcm_quant_range"]
    is_v2 = bundle.get("version") == "v2_multi_waduk_haze_invariant"
    model_c = bundle["model_c"]
    family = bundle["selected_family"]

    h, w = reservoir_mask.shape
    pred_b = np.full((h, w), 99, dtype=np.uint8)
    pred_c = np.full((h, w), 99, dtype=np.uint8)
    valid_mask_all = quality & reservoir_mask

    if is_v2:
        from scripts.pipeline_multi_waduk import compute_spectral_features_v2, compute_tile_features_v2

        feat_spec_all, _ = compute_spectral_features_v2(sr, valid_mask_all)
        for r in range(0, h, 128):
            for c in range(0, w, 128):
                r1, c1 = min(h, r + 128), min(w, c + 128)
                a, b_idx, d, e = max(0, r - 2), max(0, c - 2), min(h, r1 + 2), min(w, c1 + 2)
                patch = np.s_[a:d, b_idx:e]
                core = np.s_[r - a : r1 - a, c - b_idx : c1 - b_idx]
                feat_v2, ok_v2 = compute_tile_features_v2(sr[patch], valid_mask_all[patch], float(lo_all), float(hi_all), core)
                if ok_v2.any():
                    pred_c[r:r1, c:c1][ok_v2] = model_c.predict(feat_v2[ok_v2])
        pred_final = pred_c
        env_check_feats = feat_spec_all[..., :4]
    else:
        xb, vb = extract_features_b(sr, valid_mask_all)
        model_b = bundle["model_b"]
        for r in range(0, h, 128):
            for c in range(0, w, 128):
                r1, c1 = min(h, r + 128), min(w, c + 128)
                a, b_idx, d, e = max(0, r - 2), max(0, c - 2), min(h, r1 + 2), min(w, c1 + 2)
                patch = np.s_[a:d, b_idx:e]
                core = np.s_[r - a : r1 - a, c - b_idx : c1 - b_idx]
                tex, vc = compute_glcm_b8_no_nodata_fill(sr[patch][..., 3], vb[patch], float(lo_all), float(hi_all))
                v_b = vb[r:r1, c:c1]
                v_c = vc[core]
                base_x = xb[r:r1, c:c1]
                aug_x = np.concatenate([base_x, tex[core]], axis=-1)
                if v_b.any():
                    pred_b[r:r1, c:c1][v_b] = model_b.predict(base_x[v_b])
                if v_c.any():
                    pred_c[r:r1, c:c1][v_c] = model_c.predict(aug_x[v_c])
        edge_fallback = (pred_c == 99) & (pred_b != 99) & reservoir_mask
        pred_final = pred_c.copy()
        pred_final[edge_fallback] = pred_b[edge_fallback]
        env_check_feats = xb[..., :4]

    # Cek apakah piksel masuk rentang spektral latih
    p01 = bundle["train_envelope_p01"][:4]
    p99 = bundle["train_envelope_p99"][:4]
    valid_pred = (pred_final != 99) & reservoir_mask
    if valid_pred.any():
        in_env = np.all((env_check_feats >= p01) & (env_check_feats <= p99), axis=-1)
        in_env_pct = round(100.0 * float((in_env & valid_pred).sum()) / float(valid_pred.sum()), 2)
    else:
        in_env_pct = 0.0

    # Simpan GeoTIFF klasifikasi
    write_raster(
        target_dir / f"{stem}_klasifikasi.tif",
        np.stack([pred_final, pred_b, reservoir_mask.astype(np.uint8)]),
        profile,
        [f"{family}_C_utama", f"{family}_B_spektral", "auto_reservoir_mask_0_1"],
        99,
        trained_on=bundle["trained_on"],
        model_family=family,
        classes="0=Air Bersih, 1=Air Keruh, 2=Alga/Gulma, 3=Keramba KJA, 99=Awan/Luar Waduk",
    )

    # Hitung luas Hektar
    n_valid = int(valid_pred.sum())
    area_classes: Dict[str, dict] = {}
    for cid, cname in CLASS_NAMES.items():
        px = int(((pred_final == cid) & reservoir_mask).sum())
        area_classes[str(cid)] = {
            "name": cname,
            "pixels": px,
            "hectares": round(px * px_area_ha, 2),
            "pct_of_classified_water": round(100.0 * px / max(n_valid, 1), 2),
        }

    # Buat gambar analisis 3 panel (hitung persentil tanpa awan + gamma 0.55 agar air & daratan terlihat jelas)
    valid_rgb = np.all(np.isfinite(sr) & (sr != -9999.0), axis=-1)
    stretch_mask = quality if quality.any() else valid_rgb
    rgb_lin = stretch([sr[..., 2], sr[..., 1], sr[..., 0]], stretch_mask).astype(np.float64) / 255.0
    rgb = np.clip((rgb_lin ** 0.55) * 255.0, 0, 255).astype(np.uint8)
    # Pertahankan area awan agar tetap tampak putih terang (tidak menjadi hitam karena di luar stretch_mask)
    if quality.any():
        cloud_px = valid_rgb & (~quality)
        rgb[cloud_px] = stretch([sr[..., 2], sr[..., 1], sr[..., 0]], valid_rgb)[cloud_px]

    vis_mask = (rgb * 0.30).astype(np.uint8)
    vis_mask[reservoir_mask] = rgb[reservoir_mask]
    border = reservoir_mask ^ binary_erosion(reservoir_mask, iterations=2)
    vis_mask[border] = [255, 220, 0]

    panels = [
        ("1. Citra RGB Asli", rgb),
        ("2. Auto-Mask Badan Waduk", vis_mask),
        (f"3. Peta Klasifikasi ({family}_C)", COLORS[pred_final]),
    ]
    thumb_w, thumb_h = 460, 520
    canvas = Image.new("RGB", (3 * thumb_w + 80, thumb_h + 185), (248, 250, 252))
    dr = ImageDraw.Draw(canvas)
    dr.text((20, 14), f"ANALISIS OTOMATIS WADUK: {stem}", fill=(15, 23, 42), font=font(18))
    dr.text(
        (20, 42),
        f"Domain Otomatis: {int(reservoir_mask.sum()):,} px ({reservoir_mask.sum()*px_area_ha:,.2f} Ha) | Kemiripan Spektral Latih: {in_env_pct:.1f}%",
        fill=(51, 65, 85),
        font=font(13),
    )

    for i, (title, arr) in enumerate(panels):
        im = Image.fromarray(arr)
        im.thumbnail((thumb_w, thumb_h), Image.Resampling.NEAREST)
        x0 = 20 + i * (thumb_w + 20)
        dr.text((x0, 74), title, fill=(15, 23, 42), font=font(14))
        canvas.paste(im, (x0, 98))

    y_leg = thumb_h + 110
    dr.text(
        (20, y_leg),
        f"Luas ({family}_C):  Biru = Air Bersih ({area_classes['0']['hectares']:,.2f} Ha)  |  Cokelat = Air Keruh ({area_classes['1']['hectares']:,.2f} Ha)  |  Hijau = Alga/Gulma ({area_classes['2']['hectares']:,.2f} Ha)  |  Ungu = Keramba ({area_classes['3']['hectares']:,.2f} Ha)",
        fill=(15, 23, 42),
        font=font(13),
    )
    dr.text(
        (20, y_leg + 26),
        f"Resolusi piksel: {res_x:.1f}x{res_y:.1f} m ({px_area_ha:.4f} Ha/px). Skala dikonversi otomatis: {'Ya' if scale_converted else 'Tidak (sudah SR)'}.",
        fill=(71, 85, 105),
        font=font(12),
    )
    canvas.save(target_dir / f"{stem}_peta_analisis.png")

    summary = {
        "input_file": str(tif_path.name),
        "shape_hw": [h, w],
        "pixel_size_m": [res_x, res_y],
        "pixel_area_ha": px_area_ha,
        "scale_auto_converted_from_dn": scale_converted,
        "has_scl_band": scl is not None,
        "auto_reservoir_pixels": int(reservoir_mask.sum()),
        "auto_reservoir_hectares": round(int(reservoir_mask.sum()) * px_area_ha, 2),
        "classified_pixels": n_valid,
        "classified_hectares": round(n_valid * px_area_ha, 2),
        "spectral_in_cirata_envelope_pct": in_env_pct,
        "classes": area_classes,
    }
    save(target_dir / f"{stem}_ringkasan.json", summary)

    md = [
        f"# Laporan Analisis Otomatis: `{stem}`",
        "",
        f"- **Berkas Masukan:** `{tif_path.name}` ({h} x {w} piksel, resolusi {res_x:.1f}x{res_y:.1f} m)",
        f"- **Luas Badan Waduk Terdeteksi Otomatis:** **{summary['auto_reservoir_hectares']:,.2f} Ha** ({summary['auto_reservoir_pixels']:,} piksel)",
        f"- **Kemiripan Spektral dengan Data Latih Cirata:** `{in_env_pct:.1f}%`",
        "",
        "| Kelas | Piksel | Luas (Hektar) | Persentase |",
        "|---|---:|---:|---:|",
    ]
    for cid in ("0", "1", "2", "3"):
        c = area_classes[cid]
        md.append(f"| {c['name']} | {c['pixels']:,} | **{c['hectares']:,.2f} Ha** | {c['pct_of_classified_water']:.2f}% |")
    md.append("")
    md.append(f"![Peta Analisis {stem}]({stem}_peta_analisis.png)")
    (target_dir / f"{stem}_laporan.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Folder berisi file GeoTIFF (.tif)")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Folder keluaran hasil analisis")
    parser.add_argument("--pola", type=str, default="*.tif", help="Pola pencarian file (default: *.tif)")
    args = parser.parse_args()

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model final belum ditemukan di {MODEL_PATH}. Jalankan python -m scripts.pipeline_final_cirata terlebih dahulu.")
    bundle = joblib.load(MODEL_PATH)

    args.input.mkdir(parents=True, exist_ok=True)
    tifs = sorted(list(args.input.glob(args.pola)))
    if not tifs:
        print(f"Tidak ada file {args.pola} di folder {args.input}. Silakan masukkan file GeoTIFF Sentinel-2 terlebih dahulu.")
        return

    args.output.mkdir(parents=True, exist_ok=True)
    all_summaries = []
    for tif in tifs:
        print(f"Memproses {tif.name}...", flush=True)
        res = process_tiff(tif, bundle, args.output)
        all_summaries.append(res)
        print(f"  Selesai -> Alga/Gulma: {res['classes']['2']['hectares']:,.2f} Ha ({res['classes']['2']['pct_of_classified_water']:.1f}%)", flush=True)

    save(args.output / "ringkasan_semua_waduk.json", {"total_files": len(all_summaries), "results": all_summaries})
    print(f"Semua hasil tersimpan di {args.output}")


if __name__ == "__main__":
    main()
