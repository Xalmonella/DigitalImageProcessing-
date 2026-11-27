"""Eksperimen eksploratif B/C. Tidak mengesahkan label atau garis air.

python -m scripts.eksperimen_ml_tubes [--tanpa-peta]
Fold spasial dan parameter tetap ditulis sebelum skor dihitung.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import Window
from PIL import Image, ImageDraw

from pipeline_pcd import (MultinomialLogisticL2, compute_glcm_b8_no_nodata_fill,
                          extract_features_b, evaluate_4class,
                          rasterize_labels_from_geojson)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "hasil/ml_tubes"
PREFIX = "cirata_20250505"
FEATURES_B = ["B2_sr", "B3_sr", "B4_sr", "B8_sr", "B11_sr", "B12_sr", "NDVI", "FAI"]
FEATURES_C = FEATURES_B + ["contrast", "dissimilarity", "homogeneity", "std_local_quantized_B8"]
COLORS = np.full((256, 3), 210, dtype=np.uint8)
COLORS[:4] = [[30, 95, 190], [190, 140, 60], [45, 180, 70], [185, 65, 175]]


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, np.generic):
        return clean(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(clean(obj), indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_scene(prefix):
    path = ROOT / f"dataset/citra_satelit/{prefix}_multiband.tif"
    with rasterio.open(path) as src:
        sr = src.read(range(1, 7)).transpose(1, 2, 0)
        profile = src.profile
    with rasterio.open(ROOT / f"hasil/mask_kualitas/{prefix}_mask_kualitas.tif") as src:
        assert (src.shape, src.transform, src.crs) == ((profile["height"], profile["width"]), profile["transform"], profile["crs"])
        quality = src.read(1).astype(bool)
    with rasterio.open(ROOT / f"hasil/mask_waduk/{prefix}_mask_waduk.tif") as src:
        assert (src.shape, src.transform, src.crs) == (quality.shape, profile["transform"], profile["crs"])
        domain = src.read(1).astype(bool)
    return sr, quality, domain, profile


def spatial_groups(rows, cols, plots, transform):
    """Gabung petak dalam sel 1 km dan petak yang jaraknya <=100 m.

    Jarak dihitung antarpusat piksel, bukan hanya centroid petak. Union lintas
    sel menjaga lingkungan 5x5 dari petak berdekatan tetap satu kelompok.
    """
    ids = np.unique(plots)
    parent = {int(i): int(i) for i in ids}
    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    x, y = rasterio.transform.xy(transform, rows, cols)
    xy = np.column_stack([x, y])
    cells = {int(i): set(map(tuple, np.floor(xy[plots == i] / 1000).astype(int))) for i in ids}
    for index, a in enumerate(ids):
        for b in ids[index + 1:]:
            pa, pb = xy[plots == a], xy[plots == b]
            dist2 = ((pa[:, None] - pb[None]) ** 2).sum(axis=2).min()
            if cells[int(a)] & cells[int(b)] or dist2 <= 100 ** 2:
                parent[find(int(b))] = find(int(a))
    groups = np.array([find(int(i)) for i in plots])
    # Balance label counts only. No feature values or predictions enter assignment.
    return groups, xy


def assign_folds(groups, labels):
    ids = np.unique(groups)
    rng = np.random.default_rng(42)
    ids = rng.permutation(ids)
    counts = {int(g): np.bincount(labels[groups == g], minlength=4) for g in ids}
    ids = sorted(ids, key=lambda g: -counts[int(g)].sum())
    total = np.maximum(np.bincount(labels, minlength=4), 1)
    tally = np.zeros((4, 4), dtype=float)
    allocation = {}
    for i, g in enumerate(ids):
        delta = counts[int(g)] / total
        cost = ((tally + delta) ** 2 - tally ** 2).sum(axis=1)
        fold = i if i < 4 else int(np.argmin(cost))
        allocation[int(g)] = fold
        tally[fold] += delta
    return np.array([allocation[int(g)] for g in groups]), allocation


def texture_samples(b8, valid, rows, cols, lo, hi):
    """Fenster 5x5 asli tiap sampel; hasil identik dengan raster penuh."""
    result = np.full((len(rows), 4), np.nan)
    for i, (r, c) in enumerate(zip(rows, cols)):
        if r < 2 or c < 2 or r + 2 >= b8.shape[0] or c + 2 >= b8.shape[1]:
            continue
        patch = np.s_[r - 2:r + 3, c - 2:c + 3]
        f, ok = compute_glcm_b8_no_nodata_fill(b8[patch], valid[patch], lo, hi)
        if ok[2, 2]:
            result[i] = f[2, 2]
    return result


def model_state(model):
    return {"mean": model.mean_, "std": model.std_, "weights": model.W_, "intercept": model.b_,
            "l2_lambda": model.l2_lambda, "learning_rate": model.lr,
            "max_iterations": model.max_iter,"iterations":model.n_iter_,"solver":model.solver, "class_weight": "balanced_from_training_only",
            "gradient_max_abs":model.gradient_max_abs_,"converged_at_gradient_1e-4":model.converged_}


def fit_model(x, y):
    model = MultinomialLogisticL2(l2_lambda=1.0, max_iter=100, solver="newton").fit(x, y)
    if not model.converged_:
        raise RuntimeError("Model belum konvergen; jangan lanjutkan skor/peta.")
    return model


def other_object_review_flag(prefix, profile):
    """Zona konservatif pola persegi besar; bukan delineasi panel terverifikasi.

    Mencakup air sela. Tidak dipakai mengubah skor atau memilih parameter.
    """
    flag=np.zeros((profile["height"],profile["width"]),dtype=bool)
    if prefix=="cirata_20250505":
        if flag.shape!=(1683,1578):
            raise ValueError("Zona review objek perlu dipetakan ulang jika grid berubah.")
        flag[168:390,1000:1120]=True
    return flag


def scene_maps(prefix, models, lo, hi, revision_runtime=None):
    """Prediksi per ubin dengan halo dua piksel agar tidak kehabisan memori."""
    sr, quality, domain, profile = read_scene(prefix)
    # ROI model menyediakan usulan di konflik batas; domain OSM menjadi flag.
    xb, valid_b = extract_features_b(sr, quality)
    h, w = domain.shape
    output = np.full((8 if revision_runtime else 2, h, w), 99, dtype=np.uint8)
    if revision_runtime:
        output[6:]=32
        from scripts.model_tubes import predict_revision
    for r in range(0, h, 128):
        for c in range(0, w, 128):
            r1, c1 = min(h, r + 128), min(w, c + 128)
            a, b, d, e = max(0, r - 2), max(0, c - 2), min(h, r1 + 2), min(w, c1 + 2)
            patch = np.s_[a:d, b:e]
            core = np.s_[r - a:r1 - a, c - b:c1 - b]
            tex, vc = compute_glcm_b8_no_nodata_fill(sr[patch][..., 3], valid_b[patch], lo, hi)
            v_b = valid_b[r:r1, c:c1]
            v_c = vc[core]
            base = xb[r:r1, c:c1]
            augmented = np.concatenate([base, tex[core]], axis=-1)
            if v_b.any():
                output[0, r:r1, c:c1][v_b] = models["B"].predict(base[v_b])
            if v_c.any():
                output[1, r:r1, c:c1][v_c] = models["C"].predict(augmented[v_c])
                if revision_runtime:
                    raw,accepted,flags=predict_revision(revision_runtime,base[v_c],augmented[v_c])
                    for j,name in enumerate(['B','C']):
                        output[2+j,r:r1,c:c1][v_c]=raw[name]
                        output[4+j,r:r1,c:c1][v_c]=accepted[name]
                        output[6+j,r:r1,c:c1][v_c]=flags[name]
    other_flag=other_object_review_flag(prefix,profile)
    output[:6,other_flag]=99
    if revision_runtime:output[6:,other_flag]|=16
    path = OUT / f"{prefix}_prediksi_eksploratif.tif"
    profile.update(count=10 if revision_runtime else 4, dtype="uint8", nodata=99, compress="deflate")
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(output[:2], indexes=[1, 2])
        dst.write(domain.astype("uint8"), 3)
        dst.write(other_flag.astype("uint8"), 4)
        dst.set_band_description(1, "B_spectral_exploratory")
        dst.set_band_description(2, "C_spectral_texture_exploratory")
        dst.set_band_description(3, "candidate_OSM_domain_0_1")
        dst.set_band_description(4, "other_object_review_zone_0_1_not_exhaustive")
        if revision_runtime:
            dst.write(output[2:],indexes=list(range(5,11)))
            for index,name in enumerate(['selected_B_raw','selected_C_raw','selected_B_accepted_else99','selected_C_accepted_else99','B_review_bits_1score_2gap_4envelope_8disagree_16object_32invalid','C_review_bits_1score_2gap_4envelope_8disagree_16object_32invalid'],5):
                dst.set_band_description(index,name)
        dst.update_tags(status="unverified_exploratory_not_ground_truth", training="roi_diagnostic_provisional_labels", domain="OSM_candidate_flag_only_not_dated_shoreline", glint="not_verified_or_corrected")
        dst.update_tags(model_sha256=sha(OUT/'model_eksploratif.json'),
                        class_codes='0=jernih_optik,1=keruh,2=alga_gulma,3=keramba,99=review_invalid',
                        output_scope='candidate_and_review_outputs_not_independent_reference')
    panels = Image.new("RGB", (1680 if revision_runtime else 1080, 690), "white")
    draw = ImageDraw.Draw(panels)
    draw.text((15, 12), prefix + " | USULAN ML - BELUM DIVERIFIKASI", fill="black")
    views=[(0,'Baseline LR B'),(1,'Baseline LR C')]
    if revision_runtime:
        family=revision_runtime['bundle']['selected']['C']
        views += [(3,'Revisi C kandidat ('+family+')'),(5,'Revisi C diterima / abu=review')]
    for j,(band,name) in enumerate(views):
        masked = output[band].copy()
        masked[~domain] = 99
        pic = Image.fromarray(COLORS[masked])
        width=390 if revision_runtime else 510
        pic.thumbnail((width, 570), Image.Resampling.NEAREST)
        panels.paste(pic, (15 + j * (420 if revision_runtime else 540), 60))
        draw.text((15 + j * (420 if revision_runtime else 540), 40), name, fill="black")
    draw.text((15, 640), "Biru=jernih optik | coklat=keruh | hijau=alga/gulma | ungu=keramba | abu=99/luar domain", fill="black")
    draw.text((15, 660), "OSM kandidat; zona objek persegi Cirata 2025 diberi 99. Prediksi antarwaduk belum tervalidasi.", fill="black")
    panels.save(OUT / f"{prefix}_perbandingan_B_C.png")
    both = (output[0] != 99) & (output[1] != 99)
    # Luas berikut hanya hitungan piksel prediksi dalam domain kandidat.
    both &= domain
    result={"prefix": prefix, "candidate_domain_pixels": int(domain.sum()),
            "other_object_review_flag_pixels":int(other_flag.sum()),
            "B_valid_in_candidate_domain": int(((output[0] != 99) & domain).sum()), "C_valid_in_candidate_domain": int(((output[1] != 99) & domain).sum()),
            "shared_valid_in_candidate_domain": int(both.sum()), "disagreement_shared": int(((output[0] != output[1]) & both).sum()),
            "predicted_counts_B_in_candidate_domain": np.bincount(output[0][(output[0] != 99) & domain], minlength=4),
            "predicted_counts_C_in_candidate_domain": np.bincount(output[1][(output[1] != 99) & domain], minlength=4),
            "accuracy": None, "accuracy_reason": "No independent accepted evaluation labels"}
    if revision_runtime:
        valid=(output[3]!=99)&domain
        accepted=(output[5]!=99)&domain
        result['revision']={"selected_families":revision_runtime['bundle']['selected'],
            "C_candidate_pixels_in_domain":int(valid.sum()),"C_accepted_pixels_in_domain":int(accepted.sum()),
            "C_review_pixels_in_domain":int((valid&~accepted).sum()),
            "C_raw_counts_in_domain":{str(k):int(((output[3]==k)&domain).sum()) for k in range(4)},
            "C_accepted_counts_in_domain":{str(k):int(((output[5]==k)&domain).sum()) for k in range(4)},
            "C_review_bit_counts_in_domain":{str(bit):int((valid&((output[7]&bit)>0)).sum()) for bit in [1,2,4,8,16,32]}}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tanpa-peta", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    path = ROOT / f"dataset/citra_satelit/{PREFIX}_multiband.tif"
    labels_path = ROOT / "dataset/label_sampel/cirata_20250505_label_sementara_32petak.geojson"
    ymap, pmap, label_meta = rasterize_labels_from_geojson(str(labels_path), str(path))
    rows, cols = np.where((pmap > 0) & (ymap != 99))
    sr, quality, domain, profile = read_scene(PREFIX)
    labels, plots = ymap[rows, cols], pmap[rows, cols]
    groups, xy = spatial_groups(rows, cols, plots, profile["transform"])
    folds, allocation = assign_folds(groups, labels)
    config = {"status": "exploratory_provisional_index_selected_labels", "seed": 42,
              "model": "NumPy multinomial softmax logistic regression, balanced weights, L2",
              "lambda": 1.0, "solver":"damped_Newton_Armijo", "max_iter": 100,
              "gradient_stopping_tolerance":1e-7,"parameter_search": False,
              "B": FEATURES_B, "C": FEATURES_C, "window_pixels": 5, "window_m": 50,
              "levels": 16, "directions": ["horizontal", "vertical"], "distance_pixels": 1,
              "quantization": "training_B8_percentile_1_99_each_fold",
              "split": "4 folds; connected 1km cells and plots <=100m; same split for both domain scenarios",
              "minimum_cross_group_center_distance_m": 100,
              "domain_scenarios": ["roi_diagnostic", "candidate_domain"],
              "map_training_scenario": "roi_diagnostic",
              "map_scenario_reason": "candidate-domain 5x5 support leaves only one turbid pixel and an untrainable fold; changed on feasibility, not score ranking",
              "label_sha256": sha(labels_path), "source_tiff_sha256": sha(path),
              "numpy_version":np.__version__,"rasterio_version":rasterio.__version__,
              "pipeline_code_sha256":sha(ROOT / "pipeline_pcd.py"),"experiment_code_sha256":sha(Path(__file__)),
              "quality_sha256": sha(ROOT / f"hasil/mask_kualitas/{PREFIX}_mask_kualitas.tif"),
              "domain_sha256": sha(ROOT / f"hasil/mask_waduk/{PREFIX}_mask_waduk.tif"),
              "limitations": ["labels selected with spectral rules", "independent dated reference absent",
                              "OSM domain provisional", "glint not verified/corrected",
                              "spatial CV is development diagnosis, not final accuracy",
                              "no verified transfer accuracy or water safety claim",
                              "Cirata2025 large-rectangle review zone masked99 after map inspection; does not alter CV scores; other-object screening not exhaustive"]}
    from scripts.model_tubes import POLICY,run_revision
    config['revision_policy']=POLICY
    config['model_module_sha256']=sha(ROOT/'scripts/model_tubes.py')
    samples = [{"row": int(r), "col": int(c), "proposed_class": int(y), "plot": int(p),
                "spatial_group": int(g), "fold": int(f)}
               for r,c,y,p,g,f in zip(rows, cols, labels, plots, groups, folds)]
    split_path=OUT/'pembagian_spasial.json'
    if split_path.exists():
        previous=json.loads(split_path.read_text(encoding='utf-8'))
        if previous['samples']!=samples:
            raise ValueError('Revisi ini harus mempertahankan sampel dan pembagian spasial sebelumnya.')
    save(OUT / "konfigurasi_sebelum_skor.json", config)
    save(OUT / "pembagian_spasial.json", {"plot_mapping": label_meta["block_mapping"], "allocation": allocation, "samples": samples})
    report = {"configuration": config, "scenarios": {}, "maps": []}
    final_models = None
    for scenario, domain_mask in [("roi_diagnostic", np.ones_like(domain)), ("candidate_domain", domain)]:
        xb, vb = extract_features_b(sr, quality & domain_mask)
        sample_x = xb[rows, cols]
        probe = texture_samples(sr[...,3], vb, rows, cols, 0.0, 1.0)
        eligible = vb[rows, cols] & np.isfinite(probe).all(axis=1)
        predictions = {name: np.full(len(rows), 99, dtype=int) for name in ("B", "C")}
        results = []
        for fold in range(4):
            train = eligible & (folds != fold)
            val = eligible & (folds == fold)
            if not val.any() or set(labels[train]) != {0,1,2,3}:
                results.append({"fold": fold, "status": "not_estimable", "reason": "Empty validation or missing training class"})
                continue
            distances = np.sqrt(((xy[train,None] - xy[None,val])**2).sum(axis=2))
            min_distance = float(distances.min())
            assert min_distance > 100, "Kelompok spasial terlalu berdekatan"
            lo, hi = np.percentile(sample_x[train,3], [1,99])
            tex = texture_samples(sr[...,3], vb, rows, cols, float(lo), float(hi))
            xc = np.column_stack([sample_x, tex])
            record = {"fold": fold, "status": "ok", "train_pixels": int(train.sum()),
                      "val_pixels": int(val.sum()), "train_groups": len(np.unique(groups[train])),
                      "val_groups": len(np.unique(groups[val])), "min_train_val_center_distance_m": min_distance,
                      "quantization_range": [lo,hi], "metrics": {}, "optimizer":{}}
            for name, features in [("B",sample_x), ("C",xc)]:
                model = fit_model(features[train], labels[train])
                predictions[name][val] = model.predict(features[val])
                record["metrics"][name] = evaluate_4class(labels[val], predictions[name][val])
                record["optimizer"][name] = {"gradient_max_abs":model.gradient_max_abs_,"converged_at_1e-4":model.converged_}
            results.append(record)
            print(scenario, "fold", fold, "train", train.sum(), "val", val.sum(), flush=True)
        scored = eligible & (predictions["B"] != 99) & (predictions["C"] != 99)
        report["scenarios"][scenario] = {"before_masks_proposed_pixels": len(rows),
            "quality_domain_valid_B": int(vb[rows,cols].sum()), "shared_valid_B_C": int(eligible.sum()),
            "excluded_for_texture": int((vb[rows,cols] & ~eligible).sum()),
            "scored_pixels": int(scored.sum()), "group_count": len(np.unique(groups[eligible])),
            "class_counts_shared": np.bincount(labels[eligible],minlength=4), "folds": results,
            "oof_metrics": {name: evaluate_4class(labels[scored],predictions[name][scored]) for name in predictions}}
        report["scenarios"][scenario]["four_class_CV_complete"] = bool(scored.sum()==eligible.sum() and set(labels[scored])=={0,1,2,3})
        report["scenarios"][scenario]["spatial_group_metrics"] = [
            {"group":int(g),"pixels":int((scored & (groups==g)).sum()),
             "metrics":{name:evaluate_4class(labels[scored & (groups==g)],predictions[name][scored & (groups==g)]) for name in predictions}}
            for g in np.unique(groups[scored])]
        save(OUT / f"{scenario}_prediksi_validasi.json", [dict(sample, eligible=bool(ok), B=int(b), C=int(c))
             for sample,ok,b,c in zip(samples,eligible,predictions["B"],predictions["C"])])
        if scenario == "roi_diagnostic":
            roi_eligible=eligible.copy()
            lo,hi = np.percentile(sample_x[eligible,3], [1,99])
            tex = texture_samples(sr[...,3],vb,rows,cols,float(lo),float(hi))
            xc = np.column_stack([sample_x,tex])
            final_models = {name: fit_model(features[eligible],labels[eligible]) for name,features in [("B",sample_x),("C",xc)]}
            final_range = (float(lo), float(hi))
            save(OUT / "model_eksploratif.json", {"status":"not_validated_final_model", "configuration": config,
                 "quantization_range":final_range, "models":{name:model_state(m) for name,m in final_models.items()}})
    revision,bundle,runtime=run_revision(sr,quality,rows,cols,labels,groups,folds,roi_eligible,final_models)
    np.testing.assert_allclose(bundle['quantization_range'],final_range,atol=0,rtol=0)
    report['revision']=revision
    model_path=OUT/'model_eksploratif.json'
    state=json.loads(model_path.read_text(encoding='utf-8'));state['revision']=bundle
    save(model_path,state)
    report['revision']['frozen_model_sha256']=sha(model_path)
    save(OUT / "hasil_validasi_spasial.json",report)
    del sr, xb
    if not args.tanpa_peta:
        for path in sorted((ROOT / "dataset/citra_satelit").glob("*_multiband.tif")):
            prefix=path.name.removesuffix("_multiband.tif")
            print("Mapping",prefix,flush=True)
            report["maps"].append(scene_maps(prefix, final_models,*final_range,revision_runtime=runtime))
            save(OUT / "hasil_validasi_spasial.json",report)
    else:
        report['map_status']='not_regenerated; existing maps may reference an earlier model; compare GeoTIFF model_sha256'
        save(OUT/'hasil_validasi_spasial.json',report)
    print(json.dumps(clean({s:d["oof_metrics"] for s,d in report["scenarios"].items()}),indent=2))


if __name__ == "__main__":
    main()
