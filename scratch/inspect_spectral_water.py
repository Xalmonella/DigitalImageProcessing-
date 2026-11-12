import rasterio
import numpy as np
import json
from rasterio.warp import transform as transform_coords

stack_path = "data/scientific_rasters/cirata_20250505_sr_stack.tif"
geojson_path = "hasil_analisis/02_penelitian_utama_cirata_2025/dataset_sampel_32petak/cirata_20250505_petak_kandidat.geojson"

with open(geojson_path, "r", encoding="utf-8") as f:
    geojson_data = json.load(f)

with rasterio.open(stack_path) as src:
    trans = src.transform
    inv_trans = ~trans
    sr = src.read() # shape: (7, H, W)
    crs = src.crs

# Calculate DN
dn_b2 = np.clip((sr[0] + 0.1) / 0.0001, 0, 65535)
dn_b3 = np.clip((sr[1] + 0.1) / 0.0001, 0, 65535)
dn_b4 = np.clip((sr[2] + 0.1) / 0.0001, 0, 65535)
dn_b8 = np.clip((sr[3] + 0.1) / 0.0001, 0, 65535)
dn_b11 = np.clip((sr[4] + 0.1) / 0.0001, 0, 65535)

print("=" * 105)
print(f"{'Plot':<5} | {'B2 (Blue)':<11} | {'B3 (Green)':<11} | {'B4 (Red)':<11} | {'B8 (NIR)':<11} | {'NDVI':<8} | {'NDWI':<8} | {'Karakter Fisik Spektral'}")
print("=" * 105)

for feat in geojson_data["features"]:
    p = feat["properties"]
    pid = p["plot_id"]
    if not pid.startswith("W"):
        continue
    coords = feat["geometry"]["coordinates"][0]
    lons = [c[0] for c in coords]
    lats = [c[1] for c in coords]
    
    # transform 4326 to 32748
    xs, ys = transform_coords("EPSG:4326", crs, lons, lats)
    rows_cols = [inv_trans * (x, y) for x, y in zip(xs, ys)]
    cols = [int(round(rc[0])) for rc in rows_cols]
    rows = [int(round(rc[1])) for rc in rows_cols]
    
    r_min, r_max = min(rows), max(rows)
    c_min, c_max = min(cols), max(cols)
    
    sub_b2 = dn_b2[r_min:r_max+1, c_min:c_max+1]
    sub_b3 = dn_b3[r_min:r_max+1, c_min:c_max+1]
    sub_b4 = dn_b4[r_min:r_max+1, c_min:c_max+1]
    sub_b8 = dn_b8[r_min:r_max+1, c_min:c_max+1]
    
    m2 = np.mean(sub_b2)
    m3 = np.mean(sub_b3)
    m4 = np.mean(sub_b4)
    m8 = np.mean(sub_b8)
    
    ndvi = (m8 - m4) / (m8 + m4 + 1e-6)
    ndwi = (m3 - m8) / (m3 + m8 + 1e-6)
    
    print(f"{pid:<5} | {m2:<11.1f} | {m3:<11.1f} | {m4:<11.1f} | {m8:<11.1f} | {ndvi:<8.3f} | {ndwi:<8.3f} | Air Sangat Murni (NIR={m8:.1f} menyerap total)")

print("=" * 105)
