"""Audit konflik batas domain OSM Cirata 2025 dan siapkan lembar inspeksi
5 kandidat Air Keruh (Kelas 1) untuk konfirmasi pengguna.

Skrip ini TIDAK mengubah label atau model aktif. Keluaran disimpan di
hasil/review_tubes/ untuk ditinjau pengguna sebelum disahkan.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image, ImageDraw
from rasterio.warp import transform
from scipy.ndimage import binary_erosion

from scripts.olah_pra_tubes import ROOT, font, save_json, stretch

PREFIX = "cirata_20250505"
DEST = ROOT / "hasil/review_tubes"

# 5 kandidat Air Keruh (kolom, baris) di pusat klaster spektral terverifikasi
TURBID_CANDIDATES = [
    {
        "id": "K_KERUH_1",
        "col": 161,
        "row": 1255,
        "desc": "Alur utama Sungai Citarum (inlet selatan, di luar poligon OSM)",
    },
    {
        "id": "K_KERUH_2",
        "col": 175,
        "row": 1183,
        "desc": "Alur masuk Citarum bagian dalam (di dalam batas OSM selatan)",
    },
    {
        "id": "K_KERUH_3",
        "col": 30,
        "row": 419,
        "desc": "Perairan barat Cirata / inlet barat (di dalam interior OSM 20311038)",
    },
    {
        "id": "K_KERUH_4",
        "col": 351,
        "row": 844,
        "desc": "Perairan terbuka tengah-barat (di dalam interior OSM utama)",
    },
    {
        "id": "K_KERUH_5",
        "col": 886,
        "row": 1467,
        "desc": "Teluk selatan-tenggara (di dalam interior OSM; cek pembanding 2026)",
    },
]


def _gamma_rgb(r: np.ndarray, g: np.ndarray, b: np.ndarray, valid: np.ndarray, gamma: float = 0.5) -> np.ndarray:
    """Peregangan tampilan konsisten dengan anotasi_visual_manual (gamma 0.5)."""
    rgb = stretch([r, g, b], valid).astype(np.float64) / 255.0
    return np.clip((rgb ** gamma) * 255.0, 0, 255).astype(np.uint8)


def _crop_panel(arr_rgb: np.ndarray, col: int, row: int, half: int = 35, scale: int = 3) -> Image.Image:
    h, w = arr_rgb.shape[:2]
    r0, r1 = max(0, row - half), min(h, row + half + 1)
    c0, c1 = max(0, col - half), min(w, col + half + 1)
    patch = arr_rgb[r0:r1, c0:c1]
    img = Image.fromarray(patch).resize((patch.shape[1] * scale, patch.shape[0] * scale), Image.NEAREST)
    draw = ImageDraw.Draw(img)
    # Gambar kotak 5x5 piksel (50x50 m) di sekitar pusat
    cx = (col - c0) * scale + scale // 2
    cy = (row - r0) * scale + scale // 2
    box_half = int(2.5 * scale)
    draw.rectangle([cx - box_half, cy - box_half, cx + box_half, cy + box_half], outline=(255, 230, 0), width=2)
    return img


def main() -> None:
    DEST.mkdir(parents=True, exist_ok=True)
    with rasterio.open(ROOT / f"dataset/citra_satelit/{PREFIX}_multiband.tif") as src:
        sr25 = src.read()
        trans = src.transform
        crs = src.crs
    with rasterio.open(ROOT / "dataset/citra_satelit/cirata_20260622_multiband.tif") as src:
        sr26 = src.read()
    with rasterio.open(ROOT / f"hasil/mask_kualitas/{PREFIX}_mask_kualitas.tif") as src:
        q25 = src.read(1) == 1
    with rasterio.open(ROOT / f"hasil/mask_waduk/{PREFIX}_mask_waduk.tif") as src:
        in_osm = src.read(1) == 1
        int_osm = src.read(2) == 1
    with rasterio.open(ROOT / f"hasil/indeks_spektral/{PREFIX}_ndvi_fai.tif") as src:
        ndvi25 = src.read(1)
        fai25 = src.read(2)

    b2, b3, b4, b8, b11, b12, scl = sr25
    mndwi25 = (b3 - b11) / np.where(np.abs(b3 + b11) > 1e-6, b3 + b11, np.nan)
    mndwi26 = (sr26[1] - sr26[4]) / np.where(np.abs(sr26[1] + sr26[4]) > 1e-6, sr26[1] + sr26[4], np.nan)

    # 1. Audit Domain Genangan vs OSM
    water_signal = q25 & (mndwi25 > 0.15) & (b8 < 0.08)
    inlet_box = np.zeros_like(in_osm)
    inlet_box[1050:1400, 100:350] = True
    audit_domain = {
        "prefix": PREFIX,
        "osm_inside_pixels": int(in_osm.sum()),
        "osm_interior_pixels": int(int_osm.sum()),
        "water_signal_inside_osm_pixels": int((water_signal & in_osm).sum()),
        "water_signal_outside_osm_pixels": int((water_signal & ~in_osm).sum()),
        "inlet_south_water_outside_osm_pixels": int((water_signal & ~in_osm & inlet_box).sum()),
        "scl6_inside_osm_pixels": int((in_osm & (scl == 6)).sum()),
        "scl6_outside_osm_pixels": int((~in_osm & (scl == 6)).sum()),
        "note": "water_signal = mask_kualitas_ketat & (MNDWI > 0.15) & (B8 < 0.08). Menunjukkan genangan/alur sungai aktual di luar batas OSM.",
    }
    save_json(DEST / f"{PREFIX}_audit_domain_genangan.json", audit_domain)

    # Gambar peta audit domain
    valid25 = np.isfinite(b2) & np.isfinite(b3) & np.isfinite(b4) & np.isfinite(b8) & np.isfinite(b11) & np.isfinite(b12)
    valid26 = np.isfinite(sr26[0]) & np.isfinite(sr26[1]) & np.isfinite(sr26[2])
    rgb25 = stretch([b4, b3, b2], valid25)
    rgb25_g = _gamma_rgb(b4, b3, b2, valid25, gamma=0.55)
    nir25 = stretch([b8, b4, b3], valid25)
    swir25 = stretch([b12, b11, b4], valid25)
    rgb26_g = _gamma_rgb(sr26[2], sr26[1], sr26[0], valid26, gamma=0.55)

    # Overlay batas OSM (kuning) dan water_signal di luar OSM (cyan)
    overlay = rgb25_g.copy()
    osm_border = in_osm ^ binary_erosion(in_osm, iterations=2)
    overlay[water_signal & ~in_osm] = [0, 230, 255]
    overlay[osm_border] = [255, 220, 0]

    h, w = overlay.shape[:2]
    scale_full = 0.45
    full_img = Image.fromarray(overlay).resize((int(w * scale_full), int(h * scale_full)), Image.BILINEAR)
    inlet_crop = Image.fromarray(overlay[1050:1420, 80:360]).resize((280 * 2, 370 * 2), Image.NEAREST)

    canvas_dom = Image.new("RGB", (full_img.width + inlet_crop.width + 60, max(full_img.height, inlet_crop.height) + 90), (20, 24, 30))
    draw_dom = ImageDraw.Draw(canvas_dom)
    draw_dom.text((20, 14), "AUDIT DOMAIN CIRATA 2025-05-05: Batas OSM (Kuning) vs Sinyal Air di Luar OSM (Cyan)", fill=(255, 255, 255), font=font(16))
    draw_dom.text((20, 40), f"Total piksel air di luar OSM: {audit_domain['water_signal_outside_osm_pixels']:,} px (Inlet selatan: {audit_domain['inlet_south_water_outside_osm_pixels']:,} px)", fill=(160, 235, 255), font=font(13))
    canvas_dom.paste(full_img, (20, 70))
    canvas_dom.paste(inlet_crop, (full_img.width + 40, 70))
    draw_dom.text((full_img.width + 40, 46), "Zoom Inlet Selatan Citarum (Alur sungai di luar batas OSM)", fill=(255, 220, 120), font=font(13))
    canvas_dom.save(DEST / f"{PREFIX}_audit_domain_genangan.png")

    # 2. Ekstrak statistik & buat lembar inspeksi 5 kandidat Air Keruh
    cand_records = []
    rows_imgs = []
    panel_w, panel_h = 213, 213  # 71*3
    for c in TURBID_CANDIDATES:
        col, row = c["col"], c["row"]
        r0, r1 = row - 2, row + 3
        c0, c1 = col - 2, col + 3
        lon, lat = transform(crs, "EPSG:4326", [trans.c + col * 10], [trans.f - row * 10])
        in_d = bool(in_osm[row, col])
        int_d = bool(int_osm[row, col])
        rec = {
            **c,
            "lon": round(float(lon[0]), 6),
            "lat": round(float(lat[0]), 6),
            "inside_osm": in_d,
            "interior_osm": int_d,
            "quality_strict_ok": bool(np.all(q25[r0:r1, c0:c1])),
            "median_2025": {
                "B2": round(float(np.nanmedian(b2[r0:r1, c0:c1])), 4),
                "B3": round(float(np.nanmedian(b3[r0:r1, c0:c1])), 4),
                "B4": round(float(np.nanmedian(b4[r0:r1, c0:c1])), 4),
                "B8": round(float(np.nanmedian(b8[r0:r1, c0:c1])), 4),
                "B11": round(float(np.nanmedian(b11[r0:r1, c0:c1])), 4),
                "NDVI": round(float(np.nanmedian(ndvi25[r0:r1, c0:c1])), 4),
                "FAI": round(float(np.nanmedian(fai25[r0:r1, c0:c1])), 4),
                "MNDWI": round(float(np.nanmedian(mndwi25[r0:r1, c0:c1])), 4),
            },
            "median_2026": {
                "B4": round(float(np.nanmedian(sr26[2][r0:r1, c0:c1])), 4),
                "B8": round(float(np.nanmedian(sr26[3][r0:r1, c0:c1])), 4),
                "MNDWI": round(float(np.nanmedian(mndwi26[r0:r1, c0:c1])), 4),
            },
        }
        cand_records.append(rec)

        p1 = _crop_panel(rgb25, col, row)
        p2 = _crop_panel(rgb25_g, col, row)
        p3 = _crop_panel(nir25, col, row)
        p4 = _crop_panel(swir25, col, row)
        p5 = _crop_panel(rgb26_g, col, row)
        rows_imgs.append((rec, [p1, p2, p3, p4, p5]))

    save_json(DEST / f"{PREFIX}_kandidat_air_keruh.json", {"prefix": PREFIX, "candidates": cand_records})

    # Rangkai lembar inspeksi
    cols_titles = ["RGB 2025 Asli", "RGB 2025 (Gamma 0.5)", "False Color NIR 2025", "SWIR 2025 (Air=Gelap)", "Pembanding RGB 2026"]
    left_pad = 310
    top_pad = 90
    row_h = panel_h + 30
    sheet_w = left_pad + len(cols_titles) * (panel_w + 15) + 20
    sheet_h = top_pad + len(rows_imgs) * row_h + 20
    sheet = Image.new("RGB", (sheet_w, sheet_h), (24, 28, 34))
    dr = ImageDraw.Draw(sheet)
    dr.text((20, 14), "LEMBAR INSPEKSI 5 KANDIDAT AIR KERUH (KELAS 1) — CIRATA 2025-05-05 (Kotak Kuning = 50x50 m)", fill=(255, 255, 255), font=font(16))
    dr.text((20, 40), "Kriteria: MNDWI > 0.35 (Air Murni), B8 < 0.04 & NDVI < 0 (Bukan Alga), B3 & B4 tinggi (Sedimen Keruh). Periksa SWIR & Pembanding 2026!", fill=(180, 220, 255), font=font(12))

    for j, title in enumerate(cols_titles):
        dr.text((left_pad + j * (panel_w + 15) + 10, 65), title, fill=(255, 225, 130), font=font(13))

    for i, (rec, panels) in enumerate(rows_imgs):
        y0 = top_pad + i * row_h
        m25 = rec["median_2025"]
        m26 = rec["median_2026"]
        osm_lbl = "DALAM OSM" if rec["interior_osm"] else ("TEPI OSM" if rec["inside_osm"] else "LUAR OSM (Inlet)")
        info_lines = [
            f"{rec['id']} ({osm_lbl})",
            f"Pos: col={rec['col']}, row={rec['row']}",
            f"Lon/Lat: {rec['lon']}, {rec['lat']}",
            f"2025 B3={m25['B3']} B4={m25['B4']} B8={m25['B8']}",
            f"2025 NDVI={m25['NDVI']} MNDWI={m25['MNDWI']}",
            f"2026 B8={m26['B8']} MNDWI={m26['MNDWI']}",
            rec["desc"][:38],
            rec["desc"][38:76],
        ]
        for li, line in enumerate(info_lines):
            if line:
                color = (120, 255, 180) if li == 0 and rec["inside_osm"] else ((255, 210, 110) if li == 0 else (220, 225, 230))
                dr.text((20, y0 + 10 + li * 20), line, fill=color, font=font(12))
        for j, p in enumerate(panels):
            sheet.paste(p, (left_pad + j * (panel_w + 15), y0))

    sheet.save(DEST / f"{PREFIX}_kandidat_air_keruh.png")
    print("Selesai membuat audit domain dan lembar kandidat air keruh.")


if __name__ == "__main__":
    main()
