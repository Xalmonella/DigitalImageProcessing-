import os
import rasterio
import numpy as np
from PIL import Image

def export_viewable_pngs(tif_path):
    base_name = os.path.splitext(tif_path)[0]
    rgb_png_path = base_name + '_rgb_tampilan.png'
    fc_png_path = base_name + '_falsecolor_tampilan.png'
    
    with rasterio.open(tif_path) as src:
        # Band 1: Blue, Band 2: Green, Band 3: Red, Band 4: NIR
        b_blue = src.read(1)
        b_green = src.read(2)
        b_red = src.read(3)
        b_nir = src.read(4)
        scl = src.read(7)
    
    # 1. True Color RGB: [Red, Green, Blue]
    rgb_stack = np.stack([b_red, b_green, b_blue], axis=-1)
    # Mask nodata
    valid_mask = (b_red != -9999.0) & (b_green != -9999.0) & (b_blue != -9999.0)
    
    rgb_uint8 = np.zeros((*rgb_stack.shape[:2], 3), dtype=np.uint8)
    for c in range(3):
        vals = rgb_stack[..., c][valid_mask]
        p_low = np.percentile(vals, 1.5)
        p_high = np.percentile(vals, 98.5)
        scaled = np.clip((rgb_stack[..., c] - p_low) / max(p_high - p_low, 1e-5) * 255.0, 0, 255)
        rgb_uint8[..., c] = np.where(valid_mask, scaled, 0).astype(np.uint8)
    
    Image.fromarray(rgb_uint8).save(rgb_png_path, optimize=True)
    print(f"Disimpan RGB Tampilan   : {rgb_png_path}")
    
    # 2. False Color (NIR, Red, Green) - Sangat ampuh membedakan vegetasi (merah menyala) dan air (gelap pekat)
    fc_stack = np.stack([b_nir, b_red, b_green], axis=-1)
    fc_uint8 = np.zeros((*fc_stack.shape[:2], 3), dtype=np.uint8)
    for c in range(3):
        vals = fc_stack[..., c][valid_mask]
        p_low = np.percentile(vals, 1.5)
        p_high = np.percentile(vals, 98.5)
        scaled = np.clip((fc_stack[..., c] - p_low) / max(p_high - p_low, 1e-5) * 255.0, 0, 255)
        fc_uint8[..., c] = np.where(valid_mask, scaled, 0).astype(np.uint8)
        
    Image.fromarray(fc_uint8).save(fc_png_path, optimize=True)
    print(f"Disimpan False Color PNG: {fc_png_path}")

if __name__ == '__main__':
    tifs = [
        'data/scientific_rasters/cirata_20250505_sr_stack.tif',
        'data/scientific_rasters/saguling_20250724_sr_stack.tif',
        'data/scientific_rasters/jatiluhur_20250905_sr_stack.tif',
        'data/scientific_rasters/cirata_20260622_sr_stack.tif',
    ]
    for t in tifs:
        export_viewable_pngs(t)

