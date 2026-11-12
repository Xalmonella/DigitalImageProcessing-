import json

geojson_path = "hasil_analisis/02_penelitian_utama_cirata_2025/dataset_sampel_32petak/cirata_20250505_petak_kandidat.geojson"
with open(geojson_path, "r", encoding="utf-8") as f:
    data = json.load(f)

print(f"Total features: {len(data['features'])}")
for f in data["features"]:
    p = f["properties"]
    print(f"{p.get('plot_id')}: class='{p.get('class_name')}' | NDVI={p.get('mean_ndvi')} | FAI={p.get('mean_fai')} | lon={p.get('lon'):.5f}, lat={p.get('lat'):.5f} | area={p.get('area_m2')}m2")
