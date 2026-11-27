import urllib.request
import json

stac_url = 'https://earth-search.aws.element84.com/v1/search'
targets = {
    'Cirata': {'bbox': [107.25, -6.83, 107.38, -6.68], 'date': '2025-05-05'},
    'Saguling': {'bbox': [107.33, -6.97, 107.47, -6.86], 'date': '2025-07-24'},
    'Jatiluhur': {'bbox': [107.32, -6.60, 107.46, -6.48], 'date': '2025-09-05'},
}

for w_name, info in targets.items():
    payload = json.dumps({
        'collections': ['sentinel-2-l2a'],
        'bbox': info['bbox'],
        'datetime': f"{info['date']}T00:00:00Z/{info['date']}T23:59:59Z",
    }).encode('utf-8')
    req = urllib.request.Request(stac_url, data=payload, headers={'Content-Type': 'application/json', 'User-Agent': 'Mozilla/5.0'})
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            res = json.loads(resp.read().decode('utf-8'))
        features = res.get('features', [])
        print(f"{w_name} ({info['date']}): Found {len(features)} STAC items")
        for feat in features:
            print("  Product ID:", feat['id'])
            assets = feat['assets']
            b_avail = [k for k in ['blue', 'green', 'red', 'nir', 'swir16', 'swir22', 'scl'] if k in assets]
            print(f"  Available bands ({len(b_avail)}/7):", b_avail)
    except Exception as e:
        print(f"{w_name} error:", e)

