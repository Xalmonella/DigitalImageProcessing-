import json
import os
import rasterio
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from rasterio.transform import xy
from rasterio.warp import transform as transform_coords

def main():
    print("=" * 78)
    print("LANGKAH 1 & 2: EKSTRAKSI WATER MASK & GENERASI SAMPEL 4 KELAS CIRATA 2025")
    print("=" * 78)

    stack_path = r"data\scientific_rasters\cirata_20250505_sr_stack.tif"
    with rasterio.open(stack_path) as src:
        sr = src.read()
        trans = src.transform
        crs = src.crs
        H, W = src.shape
        bounds = src.bounds

    # Unpack bands & convert to raw DN for index math
    # sr is stored as float32: (DN * 0.0001) - 0.1
    # raw DN = (sr + 0.1) / 0.0001
    dn_b2 = np.clip((sr[0] + 0.1) / 0.0001, 0, 65535)
    dn_b3 = np.clip((sr[1] + 0.1) / 0.0001, 0, 65535)
    dn_b4 = np.clip((sr[2] + 0.1) / 0.0001, 0, 65535)
    dn_b8 = np.clip((sr[3] + 0.1) / 0.0001, 0, 65535)
    dn_b11 = np.clip((sr[4] + 0.1) / 0.0001, 0, 65535)
    dn_b12 = np.clip((sr[5] + 0.1) / 0.0001, 0, 65535)
    scl = sr[6]

    # Calculate PCD indices
    ndvi = (dn_b8 - dn_b4) / (dn_b8 + dn_b4 + 1e-6)
    mndwi = (dn_b3 - dn_b11) / (dn_b3 + dn_b11 + 1e-6)
    fai = dn_b8 - (dn_b4 + (dn_b11 - dn_b4) * 0.179894)

    # -------------------------------------------------------------------------
    # LANGKAH 1: EKSTRAKSI WATER MASK CIRATA 2025
    # -------------------------------------------------------------------------
    print("\n[LANGKAH 1] Ekstraksi Water Mask Badan Air...")
    # Cloud and shadow buffer
    cloud_shadow = np.isin(scl, [3, 8, 9, 10])
    # Lake water body: MNDWI > 0 or SCL == 6
    water_candidate = ((mndwi > 0.0) | (scl == 6)) & (~cloud_shadow)

    # Simpan Water Mask ke GeoTIFF
    water_mask_tif = r"data\scientific_rasters\cirata_20250505_water_mask.tif"
    meta_mask = {
        'driver': 'GTiff',
        'dtype': 'uint8',
        'nodata': 0,
        'width': W,
        'height': H,
        'count': 1,
        'crs': crs,
        'transform': trans,
        'compress': 'lzw',
    }
    with rasterio.open(water_mask_tif, 'w', **meta_mask) as dst:
        dst.write(water_candidate.astype(np.uint8), 1)
        dst.set_band_description(1, 'Cirata_20250505_Water_Mask')
    print(f"-> GeoTIFF Water Mask tersimpan: {water_mask_tif}")

    # Simpan PNG tampilan Water Mask
    water_mask_png = r"data\scientific_rasters\cirata_20250505_water_mask_tampilan.png"
    Image.fromarray((water_candidate.astype(np.uint8) * 255)).save(water_mask_png)
    print(f"-> PNG Water Mask tersimpan: {water_mask_png}")
    print(f"Total Piksel Air Waduk: {np.sum(water_candidate):,} piksel (~{np.sum(water_candidate)*0.01:.1f} Ha)")

    # -------------------------------------------------------------------------
    # LANGKAH 2: PEMILIHAN 32 KOTAK SAMPEL INDEPENDEN (8 PER KELAS, 10x10 PIKSEL)
    # -------------------------------------------------------------------------
    print("\n[LANGKAH 2] Pemilihan 32 Poligon Sampel Berlabel (8 per kelas)...")

    # Grid search untuk mencari patch 10x10 yang murni dan terpisah secara spasial
    patch_size = 10  # 10 x 10 piksel = 100 m x 100 m = 1 Ha

    def find_pure_patches(condition_mask, n_target, min_dist_px=40, min_purity=0.90):
        """Mencari patch 10x10 yang memenuhi kondisi dan berjarak minimal min_dist_px."""
        selected = []
        integral = condition_mask.astype(int)
        # 2D rolling sum over 10x10
        from scipy.signal import convolve2d
        kernel = np.ones((patch_size, patch_size), dtype=int)
        counts = convolve2d(integral, kernel, mode='valid')
        
        # Cari lokasi dengan skor kemurnian tinggi
        target_count = int(patch_size * patch_size * min_purity)
        candidates = np.argwhere(counts >= target_count)
        # Shuffle candidates agar tersebar di berbagai sektor waduk
        rng = np.random.default_rng(2025)
        rng.shuffle(candidates)

        for r, c in candidates:
            # Pastikan jarak ke patch yang sudah terpilih >= min_dist_px
            too_close = False
            for sr, sc in selected:
                if (r - sr)**2 + (c - sc)**2 < min_dist_px**2:
                    too_close = True
                    break
            if not too_close:
                selected.append((r, c))
                if len(selected) >= n_target:
                    break
        return selected

    # Kriteria kemurnian patch 10x10:
    # 0: Air Bersih (MNDWI > 0.1, B4 < 320, B8 < 200, FAI < 0)
    cond_clean = (scl == 6) & (mndwi > 0.1) & (dn_b4 < 320) & (dn_b8 < 200) & (fai < 0)
    # 1: Air Keruh (Sedimen inlet: B4 > 400, B3 > 400, B8 < 450, FAI < 100, MNDWI > -0.15)
    cond_turbid = ((scl == 6) | (scl == 7) | (scl == 5)) & (dn_b4 > 400) & (dn_b3 > 400) & (dn_b8 < 450) & (fai < 100) & (mndwi > -0.15)
    # 2: Alga/Gulma (FAI > 800, NDVI > 0.45, di area air)
    cond_algae = (fai > 800) & (ndvi > 0.45) & (dn_b8 > 1400)
    # 3: Keramba KJA (B8 antara 400-1100, FAI antara 40-500, di area air)
    cond_cages = ((scl == 6) | (scl == 7)) & (dn_b8 >= 400) & (dn_b8 <= 1100) & (fai >= 40) & (fai <= 500)

    clean_patches = find_pure_patches(cond_clean, n_target=8, min_dist_px=60, min_purity=1.0)
    turbid_patches = find_pure_patches(cond_turbid, n_target=8, min_dist_px=12, min_purity=0.90)
    algae_patches = find_pure_patches(cond_algae, n_target=8, min_dist_px=35, min_purity=0.95)
    cage_patches = find_pure_patches(cond_cages, n_target=8, min_dist_px=35, min_purity=0.90)

    print(f"Ditemukan patch: Bersih={len(clean_patches)}, Keruh={len(turbid_patches)}, Gulma={len(algae_patches)}, Keramba={len(cage_patches)}")

    # Gabungkan menjadi 32 plot
    all_plots = []
    classes_info = [
        ("Air Bersih", 0, "W", clean_patches),
        ("Air Keruh", 1, "T", turbid_patches),
        ("Alga/Gulma", 2, "G", algae_patches),
        ("Keramba KJA", 3, "K", cage_patches),
    ]

    geojson_features = []
    plot_list = []

    for cname, cid, code, plist in classes_info:
        for idx, (r, c) in enumerate(plist):
            pid = f"{code}{idx+1:02d}"
            bid = f"BLK_{code}{idx+1:02d}"

            # Hitung koordinat UTM dan Lat/Lon
            # r, c adalah top-left patch
            x_min, y_max = rasterio.transform.xy(trans, r, c, offset='ul')
            x_max, y_min = rasterio.transform.xy(trans, r + patch_size, c + patch_size, offset='ul')
            center_x = (x_min + x_max) / 2.0
            center_y = (y_min + y_max) / 2.0

            # Transform ke WGS84 (lon, lat)
            xs, ys = transform_coords(crs, 'EPSG:4326', [center_x, x_min, x_max, x_max, x_min],
                                     [center_y, y_max, y_max, y_min, y_min])
            lon_c, lat_c = xs[0], ys[0]
            poly_coords = [[
                [xs[1], ys[1]],
                [xs[2], ys[2]],
                [xs[3], ys[3]],
                [xs[4], ys[4]],
                [xs[1], ys[1]],
            ]]

            # Statistik nilai di dalam patch
            p_ndvi = float(np.mean(ndvi[r:r+patch_size, c:c+patch_size]))
            p_fai = float(np.mean(fai[r:r+patch_size, c:c+patch_size]))
            p_b8 = float(np.mean(dn_b8[r:r+patch_size, c:c+patch_size]))
            p_b4 = float(np.mean(dn_b4[r:r+patch_size, c:c+patch_size]))

            plot_dict = {
                "plot_id": pid,
                "block_id": bid,
                "class_id": cid,
                "class_name": cname,
                "row": int(r),
                "col": int(c),
                "patch_size": patch_size,
                "center_utm": [center_x, center_y],
                "center_lonlat": [lon_c, lat_c],
                "mean_ndvi": round(p_ndvi, 3),
                "mean_fai": round(p_fai, 1),
                "mean_b8": round(p_b8, 1),
                "mean_b4": round(p_b4, 1),
            }
            plot_list.append(plot_dict)

            feat = {
                "type": "Feature",
                "geometry": {
                    "type": "Polygon",
                    "coordinates": poly_coords
                },
                "properties": {
                    "plot_id": pid,
                    "block_id": bid,
                    "class_id": cid,
                    "class_name": cname,
                    "mean_ndvi": round(p_ndvi, 3),
                    "mean_fai": round(p_fai, 1),
                    "lon": round(lon_c, 6),
                    "lat": round(lat_c, 6),
                    "pixel_count": patch_size * patch_size,
                    "area_m2": patch_size * patch_size * 100
                }
            }
            geojson_features.append(feat)

    # Simpan GeoJSON
    geojson_out = r"data\annotations\cirata_20250505_petak_kandidat.geojson"
    with open(geojson_out, 'w', encoding='utf-8') as f:
        json.dump({
            "type": "FeatureCollection",
            "name": "cirata_20250505_kandidat_32petak",
            "crs": {"type": "name", "properties": {"name": "urn:ogc:def:crs:OGC:1.3:CRS84"}},
            "features": geojson_features
        }, f, indent=2)
    print(f"-> GeoJSON 32 Petak tersimpan: {geojson_out}")

    # -------------------------------------------------------------------------
    # GENERASI LEMBAR INSPEKSI VISUAL JERNIH (PNG RESOLUSI TINGGI)
    # -------------------------------------------------------------------------
    print("\n[LANGKAH 2] Membangun Lembar Inspeksi Visual Jernih...")

    # True Color (B4-B3-B2) dan False Color (B8-B4-B3)
    def normalize_rgb(r, g, b, p_low=2, p_high=98):
        rgb = np.stack([r, g, b], axis=-1).astype(np.float32)
        v_min = np.percentile(rgb, p_low)
        v_max = np.percentile(rgb, p_high)
        rgb_norm = np.clip((rgb - v_min) / (v_max - v_min + 1e-6), 0, 1)
        return (rgb_norm * 255).astype(np.uint8)

    full_rgb = normalize_rgb(dn_b4, dn_b3, dn_b2)
    full_fc = normalize_rgb(dn_b8, dn_b4, dn_b3)

    # Dimensi lembar review:
    # Header: 120 px
    # Layout Grid: 8 baris x 4 kolom (tiap kolom 1 kelas: W, T, G, K)
    # Tiap sel: lebar 550 px, tinggi 240 px
    # Total Canvas: lebar 4 * 550 = 2200 px, tinggi 120 + 8 * 240 = 2040 px
    col_w = 550
    row_h = 240
    canvas_w = col_w * 4 + 40
    canvas_h = 140 + row_h * 8 + 40

    sheet = Image.new("RGB", (canvas_w, canvas_h), (24, 28, 32))
    draw = ImageDraw.Draw(sheet)

    # Warna kelas:
    # 0 Air Bersih: Biru Langit (0, 160, 255)
    # 1 Air Keruh: Cokelat/Kuning (230, 180, 50)
    # 2 Alga/Gulma: Hijau Cerah (40, 220, 80)
    # 3 Keramba: Merah/Oranye (255, 90, 40)
    class_colors = {
        0: (0, 180, 255),
        1: (240, 190, 40),
        2: (40, 230, 90),
        3: (255, 110, 40),
    }

    # Judul Header
    draw.rectangle([0, 0, canvas_w, 110], fill=(16, 20, 24))
    draw.text((30, 20), "LEMBAR INSPEKSI VISUAL CALON POLIGON 4 KELAS - WADUK CIRATA (05 MEI 2025)", fill=(255, 255, 255))
    draw.text((30, 55), "Sentinel-2 L2A | 32 Petak Independen (10x10 piksel / 100x100 m = 1 Ha per petak) | 8 Petak per Kelas", fill=(180, 195, 210))
    draw.text((30, 80), "Kolom: 1) Air Bersih [W] | 2) Air Keruh [T] | 3) Alga/Gulma [G] | 4) Keramba KJA [K] | Kotak Merah = Target 10x10", fill=(220, 220, 120))

    # Kelompokkan plot per kelas
    plots_by_class = {0: [], 1: [], 2: [], 3: []}
    for p in plot_list:
        plots_by_class[p["class_id"]].append(p)

    crop_context = 18  # context padding di sekeliling 10x10 (total 46x46 piksel)

    for col_idx in range(4):
        c_plots = plots_by_class[col_idx]
        col_x = 20 + col_idx * col_w

        # Header kolom
        cname = classes_info[col_idx][0]
        ccolor = class_colors[col_idx]
        draw.rectangle([col_x, 115, col_x + col_w - 10, 140], fill=ccolor)
        draw.text((col_x + 15, 120), f"KELAS {col_idx}: {cname.upper()}", fill=(0, 0, 0))

        for row_idx, p in enumerate(c_plots):
            cell_y = 150 + row_idx * row_h
            r, c = p["row"], p["col"]

            # Buat kotak kartu
            draw.rectangle([col_x, cell_y, col_x + col_w - 10, cell_y + row_h - 10], fill=(32, 38, 44), outline=(50, 60, 70), width=1)

            # Crop region dengan context
            r_start = max(0, r - crop_context)
            r_end = min(H, r + patch_size + crop_context)
            c_start = max(0, c - crop_context)
            c_end = min(W, c + patch_size + crop_context)

            crop_rgb = full_rgb[r_start:r_end, c_start:c_end]
            crop_fc = full_fc[r_start:r_end, c_start:c_end]

            # Upscale Lanczos ke tampilan jelas (100 x 100 px untuk tiap crop)
            img_rgb = Image.fromarray(crop_rgb).resize((100, 100), Image.Resampling.LANCZOS)
            img_fc = Image.fromarray(crop_fc).resize((100, 100), Image.Resampling.LANCZOS)

            # Gambar border target 10x10 di atas gambar upscaled
            dr_rgb = ImageDraw.Draw(img_rgb)
            dr_fc = ImageDraw.Draw(img_fc)

            # Hitung offset box target di gambar upscaled
            sc_x = 100.0 / (c_end - c_start)
            sc_y = 100.0 / (r_end - r_start)
            bx0 = (c - c_start) * sc_x
            by0 = (r - r_start) * sc_y
            bx1 = bx0 + patch_size * sc_x
            by1 = by0 + patch_size * sc_y

            dr_rgb.rectangle([bx0, by0, bx1, by1], outline=(255, 255, 0), width=2)
            dr_fc.rectangle([bx0, by0, bx1, by1], outline=(255, 255, 0), width=2)

            # Tempelkan ke lembar inspeksi
            sheet.paste(img_rgb, (col_x + 15, cell_y + 15))
            sheet.paste(img_fc, (col_x + 125, cell_y + 15))

            # Label teks di bawah gambar
            draw.text((col_x + 15, cell_y + 120), "True Color (B4-3-2)", fill=(180, 190, 200))
            draw.text((col_x + 125, cell_y + 120), "False Color (B8-4-3)", fill=(255, 140, 140))

            # Metadata di sebelah kanan gambar
            tx = col_x + 240
            draw.text((tx, cell_y + 15), f"Petak : {p['plot_id']} ({p['block_id']})", fill=ccolor)
            draw.text((tx, cell_y + 40), f"Kelas : {p['class_name']}", fill=(255, 255, 255))
            draw.text((tx, cell_y + 65), f"Koordinat : {p['center_lonlat'][1]:.5f}, {p['center_lonlat'][0]:.5f}", fill=(200, 210, 220))
            draw.text((tx, cell_y + 90), f"Mean NDVI : {p['mean_ndvi']:+.3f}", fill=(180, 230, 180))
            draw.text((tx, cell_y + 115), f"Mean FAI  : {p['mean_fai']:+.1f}", fill=(240, 200, 140))
            draw.text((tx, cell_y + 140), f"Mean B8   : {p['mean_b8']:.1f} (NIR)", fill=(160, 200, 240))
            draw.text((tx, cell_y + 165), f"Ukuran    : 10x10 piksel (100 m x 100 m)", fill=(160, 160, 160))

    review_sheet_path = r"tmp\pemeriksaan_citra\cirata_20250505_lembar_inspeksi_sampel.png"
    sheet.save(review_sheet_path, quality=95)
    print(f"\n-> LEMBAR INSPEKSI VISUAL JERNIH BERHASIL DIBUAT: {review_sheet_path}")
    print(f"Dimensi Lembar: {sheet.size} piksel")

if __name__ == "__main__":
    main()
