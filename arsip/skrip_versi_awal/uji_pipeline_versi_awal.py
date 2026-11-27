import sys
sys.path.insert(0, '.')
import json
import numpy as np
import rasterio
from rasterio.features import rasterize
from rasterio.warp import transform_geom

from pipeline_pcd import (
    CLASS_NAMES,
    SR_BAND_NAMES,
    SR_IDX,
    UNOBSERVED_OR_AMBIGUOUS,
    NODATA_VAL,
    compute_ndvi_and_fai,
    build_quality_masks,
    extract_features_b,
    compute_glcm_b8_no_nodata_fill,
    MultinomialLogisticL2,
    evaluate_4class,
    paired_block_bootstrap_4class,
)

def load_reservoir_stack(stack_path: str):
    """
    Membaca stack GeoTIFF ilmiah 7-band (B2, B3, B4, B8, B11, B12 Float32 + SCL).
    Mengembalikan: (sr_6band_h_w_6, scl_map_h_w, profile)
    """
    with rasterio.open(stack_path) as src:
        data = src.read()
        profile = src.profile
    # Bands 0..5: B2, B3, B4, B8, B11, B12 -> ubah bentuk ke (H, W, 6)
    sr_6band = np.transpose(data[:6], (1, 2, 0)).astype(np.float64)
    # Band 6: SCL
    scl_map = data[6].astype(np.int32)
    return sr_6band, scl_map, profile

def rasterize_labels_from_geojson(geojson_path: str, reference_tif_path: str):
    """
    Merasterisasi poligon label konsensus GeoJSON ke grid spasial citra GeoTIFF acuan.
    Mengembalikan: (y_label_map, spatial_block_map, metadata)
    """
    with rasterio.open(reference_tif_path) as src:
        out_shape = src.shape
        transform = src.transform
        crs = src.crs

    with open(geojson_path, 'r', encoding='utf-8') as f:
        gj = json.load(f)

    # Pemetaan kode label ke angka kelas 4-target:
    # 0 = Air Bersih, 1 = Air Keruh, 2 = Alga/Gulma, 3 = Keramba, 99 = Ambigu/Tidak teramati
    label_mapping = {
        'A': 0, 'air_bersih': 0, 'jernih': 0,
        'air_keruh': 1, 'keruh': 1,
        'G': 2, 'gulma': 2, 'alga': 2,
        'K': 3, 'keramba': 3, 'kja': 3,
        'X': UNOBSERVED_OR_AMBIGUOUS,
    }

    shapes_label = []
    shapes_block = []
    block_id_to_int = {}

    for feat in gj['features']:
        geom = feat['geometry']
        geom_utm = transform_geom('EPSG:4326', crs, geom)
        props = feat['properties']

        lbl = props.get('consensus_label', props.get('review_2', 'X'))
        code = label_mapping.get(lbl, UNOBSERVED_OR_AMBIGUOUS)

        blk_str = props.get('spatial_block_id', 'B00')
        if blk_str not in block_id_to_int:
            block_id_to_int[blk_str] = len(block_id_to_int) + 1
        blk_num = block_id_to_int[blk_str]

        shapes_label.append((geom_utm, code))
        shapes_block.append((geom_utm, blk_num))

    y_map = rasterize(shapes_label, out_shape=out_shape, transform=transform, fill=UNOBSERVED_OR_AMBIGUOUS, dtype=np.int32)
    blk_map = rasterize(shapes_block, out_shape=out_shape, transform=transform, fill=0, dtype=np.int32)

    return y_map, blk_map, {'block_mapping': block_id_to_int}

def run_real_reservoir_experiment(
    stack_path: str,
    geojson_path: str,
    train_ratio: float = 0.5,
    seed: int = 42,
):
    print("=" * 78)
    print("EKSEKUSI PIPELINE 4 KELAS (B VS C) PADA CITRA WADUK NYATA")
    print(f"Raster: {stack_path}")
    print(f"Label : {geojson_path}")
    print("=" * 78)

    sr_6band, scl_map, profile = load_reservoir_stack(stack_path)
    y_map, blk_map, meta_lbl = rasterize_labels_from_geojson(geojson_path, stack_path)

    # 1. Mask Kualitas Dua Mode
    masks = build_quality_masks(sr_6band, scl_map, buffer_pixels=2)
    x_b, valid_b = extract_features_b(sr_6band, masks["valid_strict"])

    # 2. Identifikasi blok spasial berlabel valid (kelas 0, 1, 2, 3)
    labeled_pixels = (y_map != UNOBSERVED_OR_AMBIGUOUS) & valid_b
    unique_blocks = np.unique(blk_map[labeled_pixels])
    print(f"Blok spasial berlabel valid ditemukan: {len(unique_blocks)} blok -> {unique_blocks}")

    # Bagi blok spasial menjadi Latih dan Validasi secara terkontrol
    rng = np.random.default_rng(seed)
    shuffled_blocks = rng.permutation(unique_blocks)
    n_train_blocks = max(1, int(len(unique_blocks) * train_ratio))
    train_blocks = set(shuffled_blocks[:n_train_blocks])
    val_blocks = set(shuffled_blocks[n_train_blocks:])
    print(f"Pembagian Blok: Latih ({len(train_blocks)} blok) = {sorted(train_blocks)} | Validasi ({len(val_blocks)} blok) = {sorted(val_blocks)}")

    train_pixel_mask = valid_b & np.isin(blk_map, list(train_blocks)) & (y_map != UNOBSERVED_OR_AMBIGUOUS)
    val_pixel_mask = valid_b & np.isin(blk_map, list(val_blocks)) & (y_map != UNOBSERVED_OR_AMBIGUOUS)

    print(f"Jumlah Piksel Latih: {np.sum(train_pixel_mask)} | Piksel Validasi: {np.sum(val_pixel_mask)}")

    # 3. Kuantisasi GLCM B8 dipelajari HANYA dari sampel latih
    b8_train = sr_6band[..., SR_IDX["B8"]][train_pixel_mask]
    vmin_q = float(np.percentile(b8_train, 1))
    vmax_q = float(np.percentile(b8_train, 99))

    glcm_stack, valid_glcm = compute_glcm_b8_no_nodata_fill(
        sr_6band[..., SR_IDX["B8"]], valid_b, vmin_q, vmax_q, window_size=5, levels=16
    )
    x_c = np.concatenate([x_b, glcm_stack], axis=-1)

    # 4. Irisan Sampel Valid B & C
    shared_train = train_pixel_mask & valid_glcm
    shared_val = val_pixel_mask & valid_glcm

    print(f"Irisan Valid B&C Latih: {np.sum(shared_train)} | Validasi: {np.sum(shared_val)}")

    # 5. Fit Model B dan Model C
    n_classes = 4
    model_b = MultinomialLogisticL2(l2_lambda=1.0, lr=0.2, max_iter=600).fit(
        x_b[shared_train], y_map[shared_train], n_classes=n_classes
    )
    model_c = MultinomialLogisticL2(l2_lambda=1.0, lr=0.2, max_iter=600).fit(
        x_c[shared_train], y_map[shared_train], n_classes=n_classes
    )

    # 6. Evaluasi pada data validasi
    yt = y_map[shared_val]
    blks = blk_map[shared_val]
    pb = model_b.predict(x_b[shared_val])
    pc = model_c.predict(x_c[shared_val])

    res_b = evaluate_4class(yt, pb)
    res_c = evaluate_4class(yt, pc)
    boot = paired_block_bootstrap_4class(yt, pb, pc, blks, n_boot=2000, seed=42)

    print("\n" + "=" * 78)
    print("HASIL EVALUASI VALIDASI SPASIAL INDEPENDEN (CIRATA RIIL)")
    print("=" * 78)
    print(f"{'Konfigurasi':<20} | {'F1 Alga/Gulma (Prec / Rec)':<28} | {'FP Air Keruh':<15} | {'FP Keramba':<15}")
    print("-" * 78)
    for label, r in [("B (8 Fitur Spektral)", res_b), ("C (Spektral + GLCM B8)", res_c)]:
        f1_str = f"{r['algae_f1']:.3f} ({r['algae_precision']:.2f} / {r['algae_recall']:.2f})"
        tk_str = f"{r['turbid_to_algae_num']}/{r['turbid_to_algae_den']} ({r['turbid_to_algae_rate']*100:.1f}%)" if r['turbid_to_algae_den'] > 0 else "N/A"
        kj_str = f"{r['cage_to_algae_num']}/{r['cage_to_algae_den']} ({r['cage_to_algae_rate']*100:.1f}%)" if r['cage_to_algae_den'] > 0 else "N/A"
        print(f"{label:<20} | {f1_str:<28} | {tk_str:<15} | {kj_str:<15}")

    print(f"\nMacro-F1 4 Kelas: B = {res_b['macro_f1']:.3f} -> C = {res_c['macro_f1']:.3f}")
    print(f"Paired Block Bootstrap (2000 iterasi, {boot['n_blocks']} blok):")
    print(f"  Delta F1 Alga/Gulma (C - B) = {boot['delta_algae_f1_mean']:+.3f} (CI 95%: [{boot['delta_algae_f1_ci95'][0]:+.3f}, {boot['delta_algae_f1_ci95'][1]:+.3f}])")
    return res_b, res_c, boot

if __name__ == '__main__':
    run_real_reservoir_experiment(
        'dataset/citra_satelit/cirata_20260622_multiband.tif',
        'dataset/label_sampel/cirata_20260622_label_percontohan_16petak.geojson',
        train_ratio=0.5,
        seed=42
    )
