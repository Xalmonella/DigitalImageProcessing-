"""Verifikasi domain, cakupan, zona tepian dan penerapan label ambigu. Tanpa ML."""
import json
from pathlib import Path

import numpy as np
import rasterio
from shapely.geometry import shape, box
from rasterio.warp import transform_geom
from pipeline_pcd import rasterize_labels_from_geojson
from scripts.domain_waduk import ROOT, GEOMETRY_PATH, load_boundary, domain_on_grid
from scripts.olah_pra_tubes import save_json
from scripts.tinjau_label_campuran import label_identity


def main():
    boundaries=json.loads(GEOMETRY_PATH.read_text(encoding="utf-8"))
    assert len(boundaries["features"])==3
    results=[]
    for path in sorted((ROOT / "dataset/citra_satelit").glob("*_multiband.tif")):
        prefix=path.name.removesuffix("_multiband.tif")
        meta=json.loads(path.with_name(prefix+"_metadata.json").read_text(encoding="utf-8"))
        feature=load_boundary(meta["reservoir"])
        assert shape(feature["geometry"]).is_valid
        with rasterio.open(path) as src:
            expected,geometry=domain_on_grid(feature,src)
            assert geometry.intersection(box(*src.bounds)).area/geometry.area >= 1-1e-10
            grid=(src.shape,src.transform,src.crs)
        with rasterio.open(ROOT / f"hasil/mask_waduk/{prefix}_mask_waduk.tif") as domain:
            assert grid==(domain.shape,domain.transform,domain.crs)
            actual=domain.read()
            assert actual.shape[0]==3 and np.array_equal(actual,expected)
            inside,interior,edge=actual.astype(bool)
            assert not np.any(interior & ~inside)
            assert not np.any((inside & ~interior) & ~edge)
        overlap=meta["overlap_grid_validation"]
        assert overlap["SCL_overlap_unchanged"] and overlap["ten_m_band_max_abs_error_sr"]<=2e-7
        results.append({"prefix":prefix,"status":"pass","shape":list(grid[0]),
                        "cartographic_polygon_fully_in_roi":True,
                        "mask_and_edge_consistent":True,"overlap_original_10m_SCL":"pass"})
    label_path=ROOT / "dataset/label_sampel/cirata_20250505_label_sementara_32petak.geojson"
    labels=json.loads(label_path.read_text(encoding="utf-8"))
    review=json.loads((ROOT / "hasil/pemeriksaan_data/peninjauan_label_campuran.json").read_text(encoding="utf-8"))
    assert label_identity(labels)==review["original_class_geometry_sha256"]
    assert labels["label_provenance"]["confirmed_by"]=="user"
    reference=ROOT / "dataset/citra_satelit/cirata_20250505_multiband.tif"
    y,blocks,metadata=rasterize_labels_from_geojson(str(label_path),str(reference))
    in_sample=blocks>0
    assert int(in_sample.sum())==800
    assert metadata["pixel_review_overrides"]==75
    assert int(((y==99)&in_sample).sum())==review["n_pixels_held_ambiguous"]
    effective={str(k):int(((y==k)&in_sample).sum()) for k in (0,1,2,3,99)}
    report={"domain_integrity":results,"proposed_label_geometry_and_confirmation":"preserved",
            "pixel_review_applied":metadata["pixel_review_overrides"],
            "effective_label_counts_before_domain_quality":effective,
            "scope":"integrity and ambiguity handling; not four-class accuracy or final ground truth"}
    save_json(ROOT / "hasil/pemeriksaan_data/verifikasi_domain_label.json",report)
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
