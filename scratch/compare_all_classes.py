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
    sr = src.read()
    crs = src.crs

dn_b2 = np.clip((sr[0] + 0.1) / 0.0001, 0, 65535)
dn_b3 = np.clip((sr[1] + 0.1) / 0.0001, 0, 65535)
dn_b4 = np.clip((sr[2] + 0.1) / 0.0001, 0, 65535)
dn_b8 = np.clip((sr[3] + 0.1) / 0.0001, 0, 65535)

classes = {"Air Bersih": [], "Air Keruh": [], "Alga/Gulma": [], "Keramba KJA": []}

for feat in geojson_data["features"]:
    p = feat["properties"]
    cname = p["class_name"]
    coords = feat["geometry"]["coordinates"][0]
    lons = [c[0] for c in coords]
    lats = [c[1] for c in coords]
    xs, ys = transform_coords("EPSG:4326", crs, lons, lats)
    rows_cols = [inv_trans * (x, y) for x, y in zip(xs, ys)]
    cols = [int(round(rc[0])) for rc in rows_cols]
    rows = [int(round(rc[1])) for rc in rows_cols]
    r_min, r_max = min(rows), max(rows)
    c_min, c_max = min(cols), max(cols)
    
    m2 = np.mean(dn_b2[r_min:r_max+1, c_min:c_max+1])
    m3 = np.mean(dn_b3[r_min:r_max+1, c_min:c_max+1])
    m4 = np.mean(dn_b4[r_min:r_max+1, c_min:c_max+1])
    m8 = np.mean(dn_b8[r_min:r_max+1, c_min:c_max+1])
    ndvi = (m8 - m4) / (m8 + m4 + 1e-6)
    
    classes[cname].append((m2, m3, m4, m8, ndvi))

print("PERBANDINGAN 4 KELAS (Rata-rata):")
for cname, vals in classes.items():
    arr = np.array(vals)
    print(f"{cname:<12}: B2={arr[:,0].mean():.1f}, B3={arr[:,1].mean():.1f}, B4={arr[:,2].mean():.1f}, B8={arr[:,3].mean():.1f}, NDVI={arr[:,4].mean():.3f}")

