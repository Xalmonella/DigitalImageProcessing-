import json
from datetime import datetime, timezone
from pathlib import Path
import urllib.request
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import transform_bounds
from rasterio.windows import from_bounds
from pipeline_pcd import convert_dn_to_sr
from scripts.periksa_kalibrasi_sumber import REPORT

def query_stac_scene(bbox, date_str):
    stac_url = 'https://earth-search.aws.element84.com/v1/search'
    payload = json.dumps({
        'collections': ['sentinel-2-l2a'],
        'bbox': bbox,
        'datetime': f"{date_str}T00:00:00Z/{date_str}T23:59:59Z",
    }).encode('utf-8')
    req = urllib.request.Request(stac_url, data=payload, headers={'Content-Type': 'application/json', 'User-Agent': 'Mozilla/5.0'})
    with urllib.request.urlopen(req, timeout=20) as resp:
        res = json.loads(resp.read().decode('utf-8'))
    features = res.get('features', [])
    if not features:
        raise RuntimeError(f"Tidak ada scene STAC untuk bbox={bbox} tanggal={date_str}")
    candidates = [f for f in features if '_48MYT_' in f['id']]
    if len(candidates) != 1:
        raise RuntimeError('Produk tile 48MYT tidak tunggal; pilih dan audit ID produk secara eksplisit.')
    return candidates[0]

def build_reservoir_stack(name, bbox, date_str, out_path, scene=None):
    print(f"\n=======================================================")
    print(f"Membangun Stack Ilmiah: {name} ({date_str})")
    print(f"=======================================================")
    scene = scene if scene is not None else query_stac_scene(bbox, date_str)
    pid = scene['id']
    assets = scene['assets']
    print(f"Produk STAC: {pid}")
    evidence = json.loads(REPORT.read_text(encoding='utf-8'))
    verified = [proof for proof in evidence['scenes'].values()
                if proof['product_id'] == pid and len(proof['jp2_samples']) == 2
                and all(s['jp2_minus_cog'] == 1000 for s in proof['jp2_samples'])]
    if not verified:
        raise RuntimeError('Produk ini belum memiliki audit COG/JP2. Verifikasi sumber terlebih dahulu.')

    band_keys = ['blue', 'green', 'red', 'nir', 'swir16', 'swir22', 'scl']
    band_urls = {k: assets[k]['href'] for k in band_keys}

    # 1. Buka B8 (NIR 10 m) untuk menetapkan grid acuan spasial
    nir_url = band_urls['nir']
    with rasterio.open(nir_url) as src_b8:
        crs_b8 = src_b8.crs
        trans_b8 = src_b8.transform
        # Transform bbox lon/lat ke koordinat target (EPSG:32748)
        w, s, e, n = transform_bounds('EPSG:4326', crs_b8, bbox[0], bbox[1], bbox[2], bbox[3])
        # Selaraskan ke kelipatan 10 m terdekat
        w = np.floor(w / 10.0) * 10.0
        e = np.ceil(e / 10.0) * 10.0
        s = np.floor(s / 10.0) * 10.0
        n = np.ceil(n / 10.0) * 10.0

        win_b8 = from_bounds(w, s, e, n, trans_b8)
        win_b8 = win_b8.round_offsets().round_lengths()
        out_h, out_w = int(win_b8.height), int(win_b8.width)
        sub_transform = rasterio.windows.transform(win_b8, trans_b8)
        print(f"Grid Acuan B8 10 m: Shape=({out_h}, {out_w}), CRS={crs_b8}")

        raw_b8 = src_b8.read(1, window=win_b8)

    # 2. Baca band 10 m: B2 (blue), B3 (green), B4 (red)
    with rasterio.open(band_urls['blue']) as src:
        raw_b2 = src.read(1, window=from_bounds(w, s, e, n, src.transform))
    with rasterio.open(band_urls['green']) as src:
        raw_b3 = src.read(1, window=from_bounds(w, s, e, n, src.transform))
    with rasterio.open(band_urls['red']) as src:
        raw_b4 = src.read(1, window=from_bounds(w, s, e, n, src.transform))

    # 3. Baca band 20 m dengan resampling Bilinear ke grid 10 m: B11 (swir16), B12 (swir22)
    with rasterio.open(band_urls['swir16']) as src:
        win_20 = from_bounds(w, s, e, n, src.transform)
        raw_b11 = src.read(1, window=win_20, out_shape=(out_h, out_w), resampling=Resampling.bilinear)

    with rasterio.open(band_urls['swir22']) as src:
        win_20 = from_bounds(w, s, e, n, src.transform)
        raw_b12 = src.read(1, window=win_20, out_shape=(out_h, out_w), resampling=Resampling.bilinear)

    # 4. Baca band 20 m SCL dengan resampling Nearest Neighbor ke grid 10 m
    with rasterio.open(band_urls['scl']) as src:
        win_20 = from_bounds(w, s, e, n, src.transform)
        raw_scl = src.read(1, window=win_20, out_shape=(out_h, out_w), resampling=Resampling.nearest)

    # 5. Konversi Digital Number (DN) ke Surface Reflectance (Float32)
    # Audit produk membuktikan COG sudah dikurangi 1000 DN dari JP2.
    # Karena itu cukup skala 0.0001, tanpa mengurangi offset lagi.
    sr_stack = np.full((6, out_h, out_w), -9999.0, dtype=np.float32)
    raw_bands = [raw_b2, raw_b3, raw_b4, raw_b8, raw_b11, raw_b12]
    for b_idx, r_band in enumerate(raw_bands):
        sr, valid = convert_dn_to_sr(r_band, provider='earth_search_l2a', boa_offset_applied=True)
        sr_stack[b_idx] = np.where(valid, sr, -9999.0).astype(np.float32)

    # SCL disimpan sebagai Float32 untuk stack GeoTIFF seragam (atau band ke-7)
    scl_band = np.where(raw_scl > 0, raw_scl, -9999).astype(np.float32)[None, ...]

    full_stack = np.concatenate([sr_stack, scl_band], axis=0)
    print(f"Stack 7-Band terbentuk: Shape={full_stack.shape}, Dtype={full_stack.dtype}")

    # 6. Simpan sebagai GeoTIFF 7-band
    meta = {
        'driver': 'GTiff',
        'dtype': 'float32',
        'nodata': -9999.0,
        'width': out_w,
        'height': out_h,
        'count': 7,
        'crs': crs_b8,
        'transform': sub_transform,
        'compress': 'lzw',
    }

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    correction = {'method': 'Built from audited COG DN * 0.0001',
                  'source_evidence': 'hasil/pemeriksaan_data/verifikasi_reflektansi_sumber.json',
                  'corrected_at_utc': datetime.now(timezone.utc).isoformat()}
    target = Path(out_path)
    temporary = target.with_suffix('.tmp.tif')
    with rasterio.open(temporary, 'w', **meta) as dst:
        dst.write(full_stack)
        dst.update_tags(pcd_reflectance_state='cog_scaled_v1',
                        pcd_correction_record=json.dumps(correction))
        dst.set_band_description(1, 'B02_Blue_SR')
        dst.set_band_description(2, 'B03_Green_SR')
        dst.set_band_description(3, 'B04_Red_SR')
        dst.set_band_description(4, 'B08_NIR_SR')
        dst.set_band_description(5, 'B11_SWIR1_SR_bilinear10m')
        dst.set_band_description(6, 'B12_SWIR2_SR_bilinear10m')
        dst.set_band_description(7, 'SCL_SceneClassification_nearest10m')

    # Periksa overlap berdasarkan koordinat, karena penambahan cakupan
    # mengubah indeks baris/kolom. Band asli 10 m dan SCL harus tetap sama.
    overlap_audit = None
    if target.exists():
        with rasterio.open(target) as old, rasterio.open(temporary) as new:
            old_window = from_bounds(*old.bounds, new.transform).round_offsets().round_lengths()
            if old_window.col_off >= 0 and old_window.row_off >= 0 and old_window.col_off + old.width <= new.width and old_window.row_off + old.height <= new.height:
                old_data = old.read([1, 2, 3, 4, 7])
                new_data = new.read([1, 2, 3, 4, 7], window=old_window)
                if old_data.shape != new_data.shape:
                    raise RuntimeError('Bentuk overlap berubah')
                old_valid = old_data != -9999
                if not np.array_equal(old_valid, new_data != -9999):
                    raise RuntimeError('Lokasi nodata overlap band 10 m/SCL berubah')
                max_error = float(np.max(np.abs(old_data[:4][old_valid[:4]] - new_data[:4][old_valid[:4]])))
                if max_error > 2e-7 or not np.array_equal(old_data[4], new_data[4]):
                    raise RuntimeError('Piksel overlap band 10 m atau SCL tidak cocok')
                overlap_audit = {'old_shape': list(old.shape), 'new_shape': list(new.shape),
                                 'ten_m_band_max_abs_error_sr': max_error, 'SCL_overlap_unchanged': True,
                                 'note': 'SWIR diresampling ulang; pemeriksaan sumber memakai grid baru.'}
    # Penggantian baru dilakukan setelah unduhan dan pemeriksaan lokal selesai.
    import time
    for attempt in range(5):
        try:
            temporary.replace(target)
            break
        except PermissionError:
            if attempt == 4:
                raise
            time.sleep(.25 * (attempt + 1))

    # Simpan metadata deskriptif
    info_path = out_path.replace('_multiband.tif', '_metadata.json')
    meta_json = {
        'reservoir': name,
        'target_date': date_str,
        'product_id': pid,
        'bbox_lonlat': bbox,
        'crs': str(crs_b8),
        'resolution_m': 10,
        'dimensions': [out_h, out_w],
        'bands': ['B2', 'B3', 'B4', 'B8', 'B11', 'B12', 'SCL'],
        'scale_applied': True,
        'scale_formula': 'rho = COG_DN * 0.0001 (DN 0 masked; BOA offset already applied in COG)',
        'resampling': {'SWIR': 'bilinear', 'SCL': 'nearest'},
        'nodata': -9999.0,
        'quality_status': 'reflectance_corrected_domain_labels_pending',
        'quality_note': 'Skala mengikuti audit sumber; domain waduk dan label campuran belum final.',
        'reflectance_correction': correction,
        'overlap_grid_validation': overlap_audit,
        'affine_transform': list(sub_transform)[:6],
        'acquisition_datetime_utc': scene['properties'].get('datetime'),
        'roi_definition': 'OSM polygon plus 100 m context, union with previous ROI',
    }
    with open(info_path, 'w') as f:
        json.dump(meta_json, f, indent=2)

    print(f"Berhasil menyimpan GeoTIFF ilmiah ke: {out_path}")
    print(f"Metadata tersimpan di: {info_path}")
    return out_path

if __name__ == '__main__':
    from scripts.domain_waduk import candidate_crop_bbox
    build_reservoir_stack('Cirata', candidate_crop_bbox('Cirata'), '2025-05-05', 'dataset/citra_satelit/cirata_20250505_multiband.tif')

