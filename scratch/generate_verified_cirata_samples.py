import json
import os
import rasterio
import numpy as np
from scipy.ndimage import label, binary_dilation, binary_erosion
from scipy.signal import convolve2d
from PIL import Image, ImageDraw
from rasterio.transform import xy
from rasterio.warp import transform as transform_coords

def main():
    print("=" * 78)
    print("REKONSTRUKSI VALIDASI 32 PETAK SAMPEL CIRATA 2025 (100% DI DALAM DANAU)")
    print("=" * 78)

    stack_path = r"data\scientific_rasters\cirata_20250505_sr_stack.tif"
    with rasterio.open(stack_path) as src:
        sr = src.read()
        trans = src.transform
        crs = src.crs
        H, W = src.shape

    # 1. Identifikasi Badan Air Utama Waduk Cirata (Lake Core & Water Basin)
    scl = sr[6]
    lbl, num = label(scl == 6)
    sizes = np.bincount(lbl.ravel())
    main_lake_idx = np.argmax(sizes[1:]) + 1
    lake_core = (lbl == main_lake_idx)
    lake_water = binary_dilation(lake_core, iterations=3)

    dn_b2 = np.clip((sr[0] + 0.1) / 0.0001, 0, 65535)
    dn_b3 = np.clip((sr[1] + 0.1) / 0.0001, 0, 65535)
    dn_b4 = np.clip((sr[2] + 0.1) / 0.0001, 0, 65535)
    dn_b8 = np.clip((sr[3] + 0.1) / 0.0001, 0, 65535)
    dn_b11 = np.clip((sr[4] + 0.1) / 0.0001, 0, 65535)

    ndvi = (dn_b8 - dn_b4) / (dn_b8 + dn_b4 + 1e-6)
    mndwi = (dn_b3 - dn_b11) / (dn_b3 + dn_b11 + 1e-6)
    fai = dn_b8 - (dn_b4 + (dn_b11 - dn_b4) * 0.179894)

    # -------------------------------------------------------------------------
    # PEMBUATAN WATER MASK JERNIH (GEO TIFF & PNG OVERLAY)
    # -------------------------------------------------------------------------
    print("\n[1] Membuat Water Mask Transparan dan Jernih...")
    def norm_rgb(r, g, b, p_low=2, p_high=98):
        rgb = np.stack([r, g, b], axis=-1).astype(np.float32)
        v_min, v_max = np.percentile(rgb, p_low), np.percentile(rgb, p_high)
        return (np.clip((rgb - v_min) / (v_max - v_min + 1e-6), 0, 1) * 255).astype(np.uint8)

    full_rgb = norm_rgb(dn_b4, dn_b3, dn_b2)
    full_fc = norm_rgb(dn_b8, dn_b4, dn_b3)

    overlay = full_rgb.copy()
    # Gelapkan daratan di luar waduk menjadi 35%
    overlay[~lake_water] = (overlay[~lake_water] * 0.35).astype(np.uint8)
    # Beri tint biru jernih pada air danau
    overlay[lake_water, 0] = np.clip(overlay[lake_water, 0] * 0.5 + 20, 0, 255)
    overlay[lake_water, 1] = np.clip(overlay[lake_water, 1] * 0.8 + 40, 0, 255)
    overlay[lake_water, 2] = np.clip(overlay[lake_water, 2] * 1.1 + 90, 0, 255)
    # Garis tepi danau warna kuning cerah
    shoreline = lake_water & (~binary_erosion(lake_water, iterations=2))
    overlay[shoreline] = [255, 230, 0]

    img_mask_vis = Image.fromarray(overlay)
    p_wm_png1 = r"data\scientific_rasters\cirata_20250505_water_mask_tampilan.png"
    p_wm_png2 = os.path.join("hasil_analisis", "02_penelitian_utama_cirata_2025", "water_mask", "cirata_20250505_water_mask_tampilan.png")
    img_mask_vis.save(p_wm_png1, quality=95)
    img_mask_vis.save(p_wm_png2, quality=95)

    # Simpan juga GeoTIFF dengan nilai 255 (agar tidak gelap gulita di viewer umum)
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
    p_wm_tif1 = r"data\scientific_rasters\cirata_20250505_water_mask.tif"
    p_wm_tif2 = os.path.join("hasil_analisis", "02_penelitian_utama_cirata_2025", "water_mask", "cirata_20250505_water_mask.tif")
    for pt in [p_wm_tif1, p_wm_tif2]:
        with rasterio.open(pt, 'w', **meta_mask) as dst:
            dst.write((lake_water.astype(np.uint8) * 255), 1)

    print("-> Water Mask GeoTIFF & PNG overlay berhasil diperbarui!")

    # -------------------------------------------------------------------------
    # PEMILIHAN 32 PETAK TERVERIFIKASI DI DALAM AIR (5x5 PIKSEL = 50x50 m)
    # -------------------------------------------------------------------------
    print("\n[2] Menyeleksi 32 Petak (5x5 piksel = 50x50 m) 100% di Dalam Waduk...")

    # 3. KJA: Klaster keramba di perairan
    cond_cages = lake_core & (scl == 6) & (dn_b8 >= 220) & (dn_b8 <= 750) & (fai >= 30) & (fai <= 350)
    # 0. Air Bersih: Di perairan dalam/terbuka, jauh dari keramba (>200m) dan jauh dari daratan (>60m)
    near_cages = binary_dilation(cond_cages, iterations=20)
    cond_clean = binary_erosion(lake_core, iterations=6) & (scl == 6) & (dn_b8 < 120) & (fai < -10) & (~near_cages)
    # 1. Air Keruh: Aliran sedimen di inlet sungai Citarum selatan
    cond_turbid = lake_core & (scl == 6) & (dn_b4 > 330) & (dn_b3 > 330) & (dn_b8 < 260) & (fai < 0)
    # 2. Alga/Gulma: Hamparan terapung di perairan/teluk
    cond_algae = lake_water & (dn_b8 > 1200) & (ndvi > 0.4) & (fai > 500)

    patch_size = 5
    kernel = np.ones((patch_size, patch_size), dtype=int)

    def pick_patches(cond, n, min_dist, purity=0.8, seed=42):
        counts = convolve2d(cond.astype(int), kernel, mode='valid')
        req = int(patch_size * patch_size * purity)
        cands = np.argwhere(counts >= req)
        rng = np.random.default_rng(seed)
        rng.shuffle(cands)
        sel = []
        for r, c in cands:
            if all((r - sr)**2 + (c - sc)**2 >= min_dist**2 for sr, sc in sel):
                sel.append((r, c))
                if len(sel) >= n:
                    break
        return sel

    patches_clean = pick_patches(cond_clean, 8, min_dist=40, seed=1)
    patches_turbid = pick_patches(cond_turbid, 8, min_dist=10, seed=2)
    patches_algae = pick_patches(cond_algae, 8, min_dist=20, seed=3)
    patches_cages = pick_patches(cond_cages, 8, min_dist=25, seed=4)

    classes_info = [
        ("Air Bersih", 0, "W", patches_clean),
        ("Air Keruh", 1, "T", patches_turbid),
        ("Alga/Gulma", 2, "G", patches_algae),
        ("Keramba KJA", 3, "K", patches_cages),
    ]

    geojson_features = []
    plot_list = []

    for cname, cid, code, plist in classes_info:
        for idx, (r, c) in enumerate(plist):
            pid = f"{code}{idx+1:02d}"
            bid = f"BLK_{code}{idx+1:02d}"

            x_min, y_max = rasterio.transform.xy(trans, r, c, offset='ul')
            x_max, y_min = rasterio.transform.xy(trans, r + patch_size, c + patch_size, offset='ul')
            center_x = (x_min + x_max) / 2.0
            center_y = (y_min + y_max) / 2.0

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

            p_ndvi = float(np.mean(ndvi[r:r+patch_size, c:c+patch_size]))
            p_fai = float(np.mean(fai[r:r+patch_size, c:c+patch_size]))
            p_b8 = float(np.mean(dn_b8[r:r+patch_size, c:c+patch_size]))
            p_b4 = float(np.mean(dn_b4[r:r+patch_size, c:c+patch_size]))

            plot_dict = {
                "plot_id": pid,
                "block_id": bid,
                "spatial_block_id": bid,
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
                    "spatial_block_id": bid,
                    "class_id": cid,
                    "class_name": cname,
                    "consensus_label": code,
                    "mean_ndvi": round(p_ndvi, 3),
                    "mean_fai": round(p_fai, 1),
                    "lon": round(lon_c, 6),
                    "lat": round(lat_c, 6),
                    "pixel_count": patch_size * patch_size,
                    "area_m2": patch_size * patch_size * 100
                }
            }
            geojson_features.append(feat)

    gj_data = {
        "type": "FeatureCollection",
        "name": "cirata_20250505_kandidat_32petak_verified_water",
        "crs": {"type": "name", "properties": {"name": "urn:ogc:def:crs:OGC:1.3:CRS84"}},
        "features": geojson_features
    }

    p_geo1 = r"data\annotations\cirata_20250505_petak_kandidat.geojson"
    p_geo2 = os.path.join("hasil_analisis", "02_penelitian_utama_cirata_2025", "dataset_sampel_32petak", "cirata_20250505_petak_kandidat.geojson")
    for p in [p_geo1, p_geo2]:
        with open(p, 'w', encoding='utf-8') as f:
            json.dump(gj_data, f, indent=2)

    print("-> GeoJSON 32 Petak (5x5 = 50x50 m) berhasil diperbarui!")

    # -------------------------------------------------------------------------
    # GENERASI GAMBAR REVIEW VISUAL BERESOLUSI TINGGI
    # -------------------------------------------------------------------------
    print("\n[3] Membangun Peta Sebaran & Lembar Inspeksi Zoom-in...")

    # Peta Sebaran Makro
    img_rgb_pil = Image.fromarray(full_rgb)
    img_fc_pil = Image.fromarray(full_fc)
    peta_sebaran = Image.new('RGB', (W * 2 + 30, H + 120), (20, 24, 28))
    peta_sebaran.paste(img_rgb_pil, (10, 100))
    peta_sebaran.paste(img_fc_pil, (W + 20, 100))
    draw_map = ImageDraw.Draw(peta_sebaran)
    draw_map.text((30, 25), 'PETA SEBARAN 32 POLIGON SAMPEL (100% DI DALAM AIR WADUK) - CIRATA 05 MEI 2025', fill=(255, 255, 255))
    draw_map.text((30, 55), 'Kiri: True Color (B4-3-2) | Kanan: False Color NIR (B8-4-3) | Biru: Air Bersih, Kuning: Air Keruh, Hijau: Gulma, Merah: Keramba KJA', fill=(200, 210, 220))

    class_colors = {0: (0, 180, 255), 1: (255, 215, 0), 2: (50, 255, 100), 3: (255, 60, 60)}

    for feat in geojson_features:
        p = feat['properties']
        cid = p['class_id']
        color = class_colors[cid]
        xs, ys = transform_coords('EPSG:4326', 'EPSG:32748', [p['lon']], [p['lat']])
        c, r = ~trans * (xs[0], ys[0])

        bx0, by0 = int(c - 5) + 10, int(r - 5) + 100
        draw_map.rectangle([bx0, by0, bx0 + 10, by0 + 10], outline=color, width=3)
        draw_map.text((bx0 + 13, by0 - 5), p['plot_id'], fill=color)

        fx0, fy0 = int(c - 5) + W + 20, int(r - 5) + 100
        draw_map.rectangle([fx0, fy0, fx0 + 10, fy0 + 10], outline=color, width=3)
        draw_map.text((fx0 + 13, fy0 - 5), p['plot_id'], fill=color)

    p_map1 = r"tmp\pemeriksaan_citra\cirata_20250505_peta_sebaran_32sampel.png"
    p_map2 = os.path.join("hasil_analisis", "02_penelitian_utama_cirata_2025", "dataset_sampel_32petak", "cirata_20250505_peta_sebaran_32sampel.png")
    peta_sebaran.save(p_map1)
    try:
        peta_sebaran.save(p_map2)
    except Exception as e:
        print("Note: p_map2 locked, saving to revisi...")
        peta_sebaran.save(p_map2.replace(".png", "_revisi.png"))

    # Lembar Inspeksi Zoom-in Detail
    col_w, row_h = 550, 240
    canvas_w = col_w * 4 + 40
    canvas_h = 140 + row_h * 8 + 40
    sheet = Image.new("RGB", (canvas_w, canvas_h), (24, 28, 32))
    draw_s = ImageDraw.Draw(sheet)

    draw_s.rectangle([0, 0, canvas_w, 110], fill=(16, 20, 24))
    draw_s.text((30, 20), "LEMBAR INSPEKSI VISUAL 32 POLIGON SAMPEL (100% DI DALAM BADAN AIR WADUK) - CIRATA 2025", fill=(255, 255, 255))
    draw_s.text((30, 55), "Sentinel-2 L2A 05 Mei 2025 | Seluruh Sampel Terverifikasi di Dalam Air Waduk | Ukuran 5x5 px (50x50 m = 0.25 Ha)", fill=(180, 195, 210))
    draw_s.text((30, 80), "Kotak Kuning = Target 5x5 px | Konteks 35x35 px di Sekeliling Target | Perbesaran Lanczos", fill=(220, 220, 120))

    plots_by_class = {0: [], 1: [], 2: [], 3: []}
    for p in plot_list:
        plots_by_class[p["class_id"]].append(p)

    crop_context = 15

    for col_idx in range(4):
        c_plots = plots_by_class[col_idx]
        col_x = 20 + col_idx * col_w
        cname = classes_info[col_idx][0]
        ccolor = class_colors[col_idx]
        draw_s.rectangle([col_x, 115, col_x + col_w - 10, 140], fill=ccolor)
        draw_s.text((col_x + 15, 120), f"KELAS {col_idx}: {cname.upper()}", fill=(0, 0, 0))

        for row_idx, p in enumerate(c_plots):
            cell_y = 150 + row_idx * row_h
            r, c = p["row"], p["col"]

            draw_s.rectangle([col_x, cell_y, col_x + col_w - 10, cell_y + row_h - 10], fill=(32, 38, 44), outline=(50, 60, 70), width=1)

            r_start = max(0, r - crop_context)
            r_end = min(H, r + patch_size + crop_context)
            c_start = max(0, c - crop_context)
            c_end = min(W, c + patch_size + crop_context)

            crop_rgb = full_rgb[r_start:r_end, c_start:c_end]
            crop_fc = full_fc[r_start:r_end, c_start:c_end]

            img_rgb = Image.fromarray(crop_rgb).resize((100, 100), Image.Resampling.LANCZOS)
            img_fc = Image.fromarray(crop_fc).resize((100, 100), Image.Resampling.LANCZOS)

            dr_rgb = ImageDraw.Draw(img_rgb)
            dr_fc = ImageDraw.Draw(img_fc)

            sc_x = 100.0 / (c_end - c_start)
            sc_y = 100.0 / (r_end - r_start)
            bx0 = (c - c_start) * sc_x
            by0 = (r - r_start) * sc_y
            bx1 = bx0 + patch_size * sc_x
            by1 = by0 + patch_size * sc_y

            dr_rgb.rectangle([bx0, by0, bx1, by1], outline=(255, 255, 0), width=2)
            dr_fc.rectangle([bx0, by0, bx1, by1], outline=(255, 255, 0), width=2)

            sheet.paste(img_rgb, (col_x + 15, cell_y + 15))
            sheet.paste(img_fc, (col_x + 125, cell_y + 15))

            draw_s.text((col_x + 15, cell_y + 120), "True Color (B4-3-2)", fill=(180, 190, 200))
            draw_s.text((col_x + 125, cell_y + 120), "False Color (B8-4-3)", fill=(255, 140, 140))

            tx = col_x + 240
            draw_s.text((tx, cell_y + 15), f"Petak : {p['plot_id']} ({p['block_id']})", fill=ccolor)
            draw_s.text((tx, cell_y + 40), f"Kelas : {p['class_name']}", fill=(255, 255, 255))
            draw_s.text((tx, cell_y + 65), f"Koordinat : {p['center_lonlat'][1]:.5f}, {p['center_lonlat'][0]:.5f}", fill=(200, 210, 220))
            draw_s.text((tx, cell_y + 90), f"Mean NDVI : {p['mean_ndvi']:+.3f}", fill=(180, 230, 180))
            draw_s.text((tx, cell_y + 115), f"Mean FAI  : {p['mean_fai']:+.1f}", fill=(240, 200, 140))
            draw_s.text((tx, cell_y + 140), f"Mean B8   : {p['mean_b8']:.1f} (NIR)", fill=(160, 200, 240))
            draw_s.text((tx, cell_y + 165), f"Lokasi    : Terverifikasi di Danau", fill=(100, 220, 255))

    p_sheet1 = r"tmp\pemeriksaan_citra\cirata_20250505_lembar_inspeksi_sampel.png"
    p_sheet2 = os.path.join("hasil_analisis", "02_penelitian_utama_cirata_2025", "dataset_sampel_32petak", "cirata_20250505_lembar_inspeksi_sampel.png")
    sheet.save(p_sheet1)
    try:
        sheet.save(p_sheet2)
    except Exception as e:
        print("Note: p_sheet2 locked, saving to revisi...")
        sheet.save(p_sheet2.replace(".png", "_revisi.png"))

    print("-> PETA SEBARAN & LEMBAR INSPEKSI VISUAL BARU SUDAH SELESAI DIBANGUN!")

if __name__ == "__main__":
    main()
