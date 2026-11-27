"""Pemeriksaan numerik dan integritas eksperimen; bukan validasi label."""
import json
import unittest
import numpy as np
import rasterio

from pipeline_pcd import MultinomialLogisticL2, compute_glcm_b8_no_nodata_fill, evaluate_4class
from scripts.eksperimen_ml_tubes import OUT, ROOT, save, sha, texture_samples


class MLChecks(unittest.TestCase):
    def test_newton_convergence_and_independent_gradient_solution(self):
        x=np.random.default_rng(7).normal(size=(80,3))
        y=np.tile(np.arange(4),20)
        newton=MultinomialLogisticL2(l2_lambda=3,max_iter=100,solver="newton").fit(x,y)
        gradient=MultinomialLogisticL2(l2_lambda=3,max_iter=10000).fit(x,y)
        self.assertLess(newton.gradient_max_abs_,1e-7)
        self.assertTrue(all(b<=a for a,b in zip(newton.loss_history_,newton.loss_history_[1:])))
        np.testing.assert_allclose(newton.predict_proba(x),gradient.predict_proba(x),atol=1e-6)

    def test_softmax_fit_and_scaling_training_only(self):
        x=np.array([[-3,-3],[-3,3],[3,-3],[3,3]],dtype=float)
        y=np.arange(4)
        model=MultinomialLogisticL2(l2_lambda=.01,max_iter=1500).fit(x,y)
        np.testing.assert_array_equal(model.predict(x),y)
        np.testing.assert_allclose(model.predict_proba(x).sum(axis=1),1)
        expected=model.mean_.copy()
        model.predict_proba(np.array([[1000.,-1000.]]))
        np.testing.assert_array_equal(model.mean_,expected)
        # Round-trip saved coefficients give exactly the same probabilities.
        restored=MultinomialLogisticL2()
        restored.mean_,restored.std_,restored.W_,restored.b_=[a.copy() for a in [model.mean_,model.std_,model.W_,model.b_]]
        np.testing.assert_allclose(restored.predict_proba(x),model.predict_proba(x),atol=0,rtol=0)

    def test_unusable_training_is_rejected(self):
        for x,y in [(np.ones((4,2)),np.array([0,1,2,99])),
                    (np.array([[np.nan,1]]*4),np.arange(4)),
                    (np.empty((0,2)),np.array([]))]:
            with self.assertRaises(ValueError):MultinomialLogisticL2().fit(x,y)

    def test_pair_statistics_against_explicit_glcm(self):
        patch=np.arange(25,dtype=float).reshape(5,5)/25
        tex,valid=compute_glcm_b8_no_nodata_fill(patch,np.ones((5,5),bool),0,1,levels=4)
        q=np.floor(patch*4).astype(int)
        matrix=np.zeros((4,4))
        for i,j in list(zip(q[:,:-1].ravel(),q[:,1:].ravel()))+list(zip(q[:-1,:].ravel(),q[1:,:].ravel())):
            matrix[i,j]+=1
        matrix/=matrix.sum()
        diff=np.arange(4)[:,None]-np.arange(4)[None,:]
        expected=[(matrix*diff**2).sum(),(matrix*np.abs(diff)).sum(),(matrix/(1+diff**2)).sum(),q.std()]
        np.testing.assert_allclose(tex[2,2],expected)
        self.assertEqual(int(valid.sum()),1)

    def test_invalid_environment_and_tiled_equivalence(self):
        data=np.random.default_rng(42).uniform(size=(21,23))
        valid=np.ones(data.shape,bool);valid[8,9]=False
        full,ok=compute_glcm_b8_no_nodata_fill(data,valid,0,1)
        rows=np.array([2,8,10,16]);cols=np.array([2,9,12,18])
        sample=texture_samples(data,valid,rows,cols,0,1)
        np.testing.assert_allclose(sample,full[rows,cols],equal_nan=True)
        self.assertFalse(ok[8,9])
        for a,b,c,d in [(0,10,0,11),(8,21,9,23)]:
            tile,tok=compute_glcm_b8_no_nodata_fill(data[a:b,c:d],valid[a:b,c:d],0,1)
            np.testing.assert_allclose(tile[2:-2,2:-2],full[a+2:b-2,c+2:d-2],equal_nan=True)
            np.testing.assert_array_equal(tok[2:-2,2:-2],ok[a+2:b-2,c+2:d-2])

    def test_macro_four_classes_requires_four_reference_classes(self):
        metrics=evaluate_4class(np.array([0,2,3]),np.array([0,2,3]))
        self.assertTrue(np.isnan(metrics["macro_f1"]))
        self.assertEqual(metrics["macro_f1_available_classes"],1.)

    def test_saved_spatial_experiment(self):
        report=json.loads((OUT/"hasil_validasi_spasial.json").read_text(encoding="utf-8"))
        cfg=report["configuration"]
        self.assertEqual(cfg["label_sha256"],sha(ROOT/"dataset/label_sampel/cirata_20250505_label_sementara_32petak.geojson"))
        for scenario,data in report["scenarios"].items():
            predictions=json.loads((OUT/f"{scenario}_prediksi_validasi.json").read_text(encoding="utf-8"))
            self.assertTrue(all(p["proposed_class"] in range(4) for p in predictions))
            group_folds={}
            for p in predictions:
                self.assertEqual(group_folds.setdefault(p["spatial_group"],p["fold"]),p["fold"])
            for fold in data["folds"]:
                if fold["status"]=="ok":
                    self.assertTrue(all(v["converged_at_1e-4"] for v in fold["optimizer"].values()))
                    self.assertGreater(fold["min_train_val_center_distance_m"],100)
                    self.assertEqual(fold["metrics"]["B"]["per_class"]["2"]["support"],fold["metrics"]["C"]["per_class"]["2"]["support"])
            self.assertEqual(data["scored_pixels"],sum(1 for p in predictions if p["B"]!=99 and p["C"]!=99))

    def test_saved_maps_and_review_flag(self):
        import rasterio
        state=json.loads((OUT/"model_eksploratif.json").read_text(encoding="utf-8"))
        from scripts.eksperimen_ml_tubes import read_scene, other_object_review_flag
        from pipeline_pcd import extract_features_b
        for path in sorted(OUT.glob("*_prediksi_eksploratif.tif")):
            prefix=path.name.removesuffix("_prediksi_eksploratif.tif")
            sr,quality,domain,profile=read_scene(prefix)
            with rasterio.open(path) as src:
                self.assertEqual(src.count,10)
                self.assertEqual(src.tags()['model_sha256'],sha(OUT/'model_eksploratif.json'))
                self.assertEqual(src.transform,profile["transform"])
                arrays=src.read()
            np.testing.assert_array_equal(arrays[2],domain)
            flag=other_object_review_flag(prefix,profile)
            np.testing.assert_array_equal(arrays[3],flag)
            self.assertTrue(np.all(arrays[:2,flag]==99))
            self.assertTrue(set(np.unique(arrays[:2])).issubset({0,1,2,3,99}))
            self.assertTrue(np.all(arrays[:2,~quality]==99))
            self.assertTrue(np.all(arrays[4:8,~quality]==99))
            for raw_index,accepted_index,flag_index in [(4,6,8),(5,7,9)]:
                keep=arrays[accepted_index]!=99
                self.assertTrue(np.all(arrays[flag_index][keep]==0))
                np.testing.assert_array_equal(arrays[accepted_index][keep],arrays[raw_index][keep])
            # Sample map B predictions against the independently restored model.
            rows,cols=np.where((arrays[0]!=99))
            select=np.linspace(0,len(rows)-1,min(17,len(rows)),dtype=int)
            x,_=extract_features_b(sr[rows[select],cols[select]][None,:,:],np.ones((1,len(select)),bool))
            model=MultinomialLogisticL2()
            model.mean_,model.std_,model.W_,model.b_=[np.array(state["models"]["B"][k]) for k in ("mean","std","weights","intercept")]
            np.testing.assert_array_equal(model.predict(x[0]),arrays[0,rows[select],cols[select]])

    def test_forest_JSON_against_library_on_unseen_points(self):
        from scripts.model_tubes import fit_classifier,forest_state,ForestJSON
        rng=np.random.default_rng(16)
        x=rng.normal(size=(100,8));y=np.tile(np.arange(4),25)
        forest=fit_classifier('RF',x,y);restored=ForestJSON(forest_state(forest))
        points=rng.normal(size=(41,8)).astype('float32')
        root=forest.estimators_[0].tree_
        points[0,root.feature[0]]=root.threshold[0]
        np.testing.assert_allclose(restored.predict_proba(points),forest.predict_proba(points),atol=1e-12,rtol=0)

    def test_rule_learning_strict_threshold_and_no_label_promotion(self):
        from scripts.model_tubes import fit_rule,rule_positive
        x=np.zeros((8,8));x[:,6]=[.01,.02,.1,.2,.3,.3,.6,.7];x[:,7]=.03
        y=np.array([0,1,0,1,3,3,2,2])
        rule=fit_rule(x,y)
        self.assertEqual(rule['NDVI_gt'],.3)
        np.testing.assert_array_equal(rule_positive(x,rule),y==2)
        # A weak positive index is not automatically a weed or clear-water label.
        new=np.zeros((1,8));new[0,6]=.01;new[0,7]=.006
        self.assertFalse(bool(rule_positive(new,rule)[0]))

    def test_review_does_not_hide_algae_abstention(self):
        from scripts.model_tubes import review_flags,selective_metrics
        p=np.array([[.01,.01,.97,.01],[.05,.05,.85,.05]])
        x=np.array([[100]*8,[.5]*8])
        envelope=[{'class':0,'low':[0]*8,'high':[1]*8}]
        flags=review_flags(p,x,envelope,np.array([2,3]))
        self.assertTrue(flags[0]&4)
        self.assertTrue(flags[1]&8)
        metric=selective_metrics(np.array([2,2]),np.array([2,2]),np.array([2,99]))
        self.assertEqual(metric['coverage'],.5)
        self.assertEqual(metric['algae_recall_all_reference'],.5)
        self.assertEqual(metric['algae_abstained'],1)

    def test_nested_training_and_quantization_exclude_outer_validation(self):
        r=json.loads((OUT/'hasil_validasi_spasial.json').read_text(encoding='utf-8'))
        samples=r['revision']['samples']
        groups=np.array([s['group'] for s in samples]);labels=np.array([s['label'] for s in samples])
        rows=np.array([s['row'] for s in samples]);cols=np.array([s['col'] for s in samples])
        with rasterio.open(ROOT/'dataset/citra_satelit/cirata_20250505_multiband.tif') as src:b8=src.read(4)[rows,cols]
        for record in r['revision']['folds']:
            train=np.array(record['train_indices']);val=np.array(record['val_indices'])
            self.assertFalse(set(train)&set(val))
            self.assertFalse(set(groups[train])&set(groups[val]))
            np.testing.assert_allclose(record['quantization_range'],np.percentile(b8[train],[1,99]),atol=0,rtol=0)
            self.assertEqual(record['learned_rule']['training_metrics']['tp']+record['learned_rule']['training_metrics']['fn'],int((labels[train]==2).sum()))
            for inner in record['inner_selection']['splits']:
                self.assertTrue(set(inner['train_indices']).issubset(set(train)))
                self.assertTrue(set(inner['val_indices']).issubset(set(train)))
                if inner['status']=='ok':
                    sub=np.array(inner['train_indices'])
                    np.testing.assert_allclose(inner['quantization_range'],np.percentile(b8[sub],[1,99]),atol=0,rtol=0)
            if not record['inner_selection']['complete_inner_four_class_training']:
                self.assertEqual(record['inner_selection']['selected'],{'B':'LR','C':'LR'})
        self.assertEqual(r['configuration']['model_module_sha256'],sha(ROOT/'scripts/model_tubes.py'))
        self.assertEqual(r['revision']['frozen_model_sha256'],sha(OUT/'model_eksploratif.json'))

    def test_rule_report_metrics_count_same_OOF_pixels(self):
        from scripts.model_tubes import binary_metrics
        r=json.loads((OUT/'hasil_validasi_spasial.json').read_text(encoding='utf-8'))['revision']
        samples=r['samples'];y=np.array([s['label'] for s in samples])
        for field,key in [('old_rule','old'),('learned_rule','learned')]:
            pred=np.array([s[field] for s in samples])
            self.assertEqual(binary_metrics(y,pred),r['rule_OOF'][key])
        old=json.loads((OUT/'roi_diagnostic_prediksi_validasi.json').read_text(encoding='utf-8'))
        expected=[(s['row'],s['col'],s['proposed_class'],s['fold']) for s in old if s['eligible']]
        actual=[(s['row'],s['col'],s['label'],s['fold']) for s in samples]
        self.assertEqual(actual,expected)

    def test_supported_alert_keeps_unknown_as_nodata(self):
        for path in sorted((ROOT/'hasil/review_tubes').glob('*_usulan_pcd.tif')):
            prefix=path.name.removesuffix('_usulan_pcd.tif')
            with rasterio.open(path) as src:
                self.assertEqual(src.count,7);alert=src.read(7);learned=src.read(5)
            with rasterio.open(OUT/f'{prefix}_prediksi_eksploratif.tif') as src:accepted=src.read(8);domain=src.read(3).astype(bool)
            self.assertTrue(np.all(alert[(accepted==99)|~domain]==255))
            self.assertTrue(np.all((accepted[alert==1]==2)&(learned[alert==1]==1)))

    def test_casebook_sources_and_pixel_coordinates(self):
        from shapely.geometry import shape
        from rasterio.warp import transform_geom
        from collections import Counter
        path=ROOT/'hasil/analisis_kesalahan/ringkasan_analisis.json'
        audit=json.loads(path.read_text(encoding='utf-8'))
        self.assertEqual(audit['inputs_before'],audit['inputs_after'])
        for relative,digest in audit['inputs_after'].items():self.assertEqual(digest,sha(ROOT/relative))
        with rasterio.open(ROOT/'dataset/citra_satelit/cirata_20250505_multiband.tif') as src:
            affine,crs=src.transform,src.crs
        self.assertEqual(len({c['case_id'] for c in audit['cases']}),len(audit['cases']))
        self.assertEqual(dict(Counter(c['kind'] for c in audit['cases'])),audit['case_counts'])
        for c in audit['cases']:
            expected=affine*(c['col_0based']+.5,c['row_0based']+.5)
            np.testing.assert_allclose(expected,[c['x_utm'],c['y_utm']],atol=1e-7,rtol=0)
            centre=transform_geom('EPSG:4326',crs,{'type':'Point','coordinates':[c['longitude'],c['latitude']]})['coordinates']
            np.testing.assert_allclose(centre,expected,atol=1e-4,rtol=0)
            geom=shape(transform_geom('EPSG:4326',crs,c['pixel_geometry_WGS84']))
            self.assertAlmostEqual(geom.area,100,delta=.001)

    def test_casebook_stage_separation_and_oof_scores(self):
        audit=json.loads((ROOT/'hasil/analisis_kesalahan/ringkasan_analisis.json').read_text(encoding='utf-8'))
        report=json.loads((OUT/'hasil_validasi_spasial.json').read_text(encoding='utf-8'))
        samples=report['revision']['samples']
        expected={(p['row'],p['col']) for p in samples if (p['label']==3 and p['learned_rule']) or (p['label']==2 and not p['learned_rule'])}
        self.assertEqual(expected,{(c['row_0based'],c['col_0based']) for c in audit['cases']})
        for c in audit['cases']:
            sample=samples[c['sample_index']]
            self.assertEqual((c['row_0based'],c['col_0based'],c['proposed_label'],c['outer_fold']),
                             (sample['row'],sample['col'],sample['label'],sample['fold']))
            self.assertNotIn(c['sample_index'],report['revision']['folds'][c['outer_fold']]['train_indices'])
            for name in ['B','C']:
                score=np.array(c[f'{name}_uncalibrated_scores'])
                np.testing.assert_allclose(score.sum(),1,atol=1e-12)
                self.assertEqual(int(score.argmax()),sample['selected'][name])
            self.assertEqual(c['learned_oof_rule_positive'],bool(c['NDVI']>c['NDVI_threshold_oof'] and c['FAI']>c['FAI_threshold_oof']))
        fp=[c for c in audit['cases'] if c['kind']=='index_FP_cage']
        self.assertEqual(sum(c['C_oof_predicted']==3 for c in fp),audit['OOF_C_cage_predictions_in_index_FP'])
        fn=[c for c in audit['cases'] if c['kind']=='index_FN_weed']
        self.assertTrue(all(c['C_oof_review_output']==99 for c in fn))
        self.assertEqual(sum(c['full_development_rule_positive']!=c['learned_oof_rule_positive'] for c in audit['cases']),audit['C_full_development_rule_differs_from_OOF_case_count'])

    def test_casebook_exports_do_not_promote_reference_labels(self):
        import csv
        folder=ROOT/'hasil/analisis_kesalahan'
        audit=json.loads((folder/'ringkasan_analisis.json').read_text(encoding='utf-8'))
        gj=json.loads((folder/'kasus_indeks.geojson').read_text(encoding='utf-8'))
        with (folder/'kasus_indeks.csv').open(encoding='utf-8-sig',newline='') as stream:rows=list(csv.DictReader(stream))
        self.assertEqual({r['case_id'] for r in rows},{c['case_id'] for c in audit['cases']})
        self.assertEqual({f['properties']['case_id'] for f in gj['features']},{c['case_id'] for c in audit['cases']})
        self.assertFalse(audit['final_evaluation_ready'])
        self.assertEqual(audit['new_reference_labels_accepted'],0)
        for feature in gj['features']:
            props=feature['properties']
            self.assertNotIn('class_id',props)
            self.assertIsNone(props['review_label'])
            self.assertIsNone(props['reference_source'])
            self.assertIsNone(props['reference_acquisition_date'])
            self.assertEqual(props['review_status'],'needs_independent_reference')

    def test_case_catalog_scope_and_completeness(self):
        from shapely.geometry import box,shape
        folder=ROOT/'hasil/analisis_kesalahan'
        catalog=json.loads((folder/'katalog_rujukan.json').read_text(encoding='utf-8'))
        audit=json.loads((folder/'ringkasan_analisis.json').read_text(encoding='utf-8'))
        if catalog['status']=='metadata_checked':
            self.assertTrue(catalog['complete'])
            self.assertGreaterEqual(len(catalog['pages']),1)
            self.assertEqual(sum(p['returned'] for p in catalog['pages']),len(catalog['items']))
            bbox=box(*catalog['search_bbox_WGS84'])
            self.assertTrue(all(bbox.covers(shape(c['pixel_geometry_WGS84'])) for c in audit['cases']))
        self.assertEqual(catalog['accepted_reference_labels'],0)
        self.assertTrue(all(not item['accepted_as_reference'] for item in catalog['items']))
        for item in catalog['items']:
            if item['collection']=='cop-dem-glo-30':self.assertEqual(item['decision'],'elevation_not_optical_reference')


def main():
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(MLChecks)
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    save(OUT/"pemeriksaan_ml.json",{"scope":"numerics, mask handling, split integrity; not independent class accuracy",
         "tests_run":result.testsRun,"failures":len(result.failures),"errors":len(result.errors),"passed":result.wasSuccessful()})
    if (ROOT/"hasil/review_tubes/manifest_review.json").exists():
        from scripts.siapkan_review_tubes import write_report
        write_report()
    if not result.wasSuccessful():raise SystemExit(1)


if __name__=="__main__":main()
