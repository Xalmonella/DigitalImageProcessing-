import json
import numpy as np
from PIL import Image

im_tif = Image.open('arsip/eksplorasi_citra/cirata_20260622_rgb.tif')
arr_tif = np.array(im_tif)

diff_ids = ['P04', 'P08', 'P09', 'P14']
with open('dataset/label_sampel/cirata_20260622_label_percontohan_16petak.geojson') as f:
    gj = json.load(f)

feat_map = {f['properties']['sample_id']: f['properties'] for f in gj['features']}

for pid in diff_ids:
    p = feat_map[pid]
    r, c = p['center_row'], p['center_col']
    target = arr_tif[r-2:r+3, c-2:c+3]
    ctx = arr_tif[r-7:r+8, c-7:c+8]
    print(f"=== {pid} (row={r}, col={c}, block={p['spatial_block_id']}) ===")
    print("Target 5x5 RGB mean:", target.mean(axis=(0,1)))
    print("Target 5x5 Green/Red ratio:", target[..., 1].mean() / target[..., 0].mean())
    print("Target 5x5 Green/Blue ratio:", target[..., 1].mean() / target[..., 2].mean())
    # Min and max RGB inside the 5x5 target
    print("Min in 5x5:", target.min(axis=(0,1)), "Max in 5x5:", target.max(axis=(0,1)))

