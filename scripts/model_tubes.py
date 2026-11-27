"""Pembanding nonlinear, pemilihan tersarang, aturan indeks dan flag review.

Semua pembelajaran memakai Cirata 2025 sementara. Tidak membaca label, skor,
atau anotasi pengamatan lain untuk memilih parameter. Model RF disimpan sebagai
JSON pohon sehingga pemuatan tidak memerlukan pickle.
"""
import numpy as np
import sklearn
from sklearn.ensemble import RandomForestClassifier

from pipeline_pcd import MultinomialLogisticL2, evaluate_4class


POLICY = {
    "families": ["LR", "RF"],
    "RF": {"n_estimators": 64, "max_depth": 6, "min_samples_leaf": 5,
           "max_features": "sqrt", "class_weight": "balanced", "random_state": 42, "n_jobs": 1},
    "LR": {"l2_lambda": 1.0, "solver": "newton", "max_iter": 100},
    "selection": "inner grouped OOF algae F1, then lower mean keruh/keramba FP, then LR simplicity",
    "minimum_inner_recall": 0.90,
    "incomplete_inner_policy": "fixed LR fallback if any inner training split misses a class",
    "rule_NDVI_candidates": [0.0, 0.05, 0.1, 0.2, 0.3, 0.4],
    "rule_FAI_candidates": [0.003, 0.005, 0.01, 0.02],
    "rule_minimum_training_recall": 0.95,
    "rule_selection": "fit thresholds on outer-training labels only; F1 then lower cage FP then smaller thresholds",
    "review_minimum_max_score": 0.70,
    "review_minimum_score_gap": 0.15,
    "review_spectral_envelope_margin": 0.25,
    "review_requires_B_C_agreement": True,
    "review_caution": "Scores are uncalibrated; flags and envelopes do not guarantee correctness or detect every unknown object",
    "test_use": "other observations application/known diagnostic cases only; no independent transfer accuracy",
    "sklearn_version": sklearn.__version__,
}


def binary_metrics(y, positive):
    y=np.asarray(y);positive=np.asarray(positive,dtype=bool)
    target=y==2
    tp=int((target&positive).sum());fp=int((~target&positive).sum());fn=int((target&~positive).sum())
    return {"precision":tp/(tp+fp) if tp+fp else None,
            "recall":tp/(tp+fn) if tp+fn else None,
            "f1":2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,
            "tp":tp,"fp":fp,"fn":fn,
            "keruh_fp":int(((y==1)&positive).sum()),"keruh_support":int((y==1).sum()),
            "keramba_fp":int(((y==3)&positive).sum()),"keramba_support":int((y==3).sum())}


def fit_rule(x, y):
    """Pembelajaran threshold biner; bukan definisi label atau metode Pu A."""
    records=[]
    for ndvi in POLICY['rule_NDVI_candidates']:
        for fai in POLICY['rule_FAI_candidates']:
            m=binary_metrics(y,(x[:,6]>ndvi)&(x[:,7]>fai))
            records.append({"NDVI_gt":ndvi,"FAI_gt":fai,"training_metrics":m})
    eligible=[r for r in records if r['training_metrics']['recall'] is not None
              and r['training_metrics']['recall']>=POLICY['rule_minimum_training_recall']]
    if not eligible:raise ValueError('Tidak ada aturan dengan recall latih minimum; jangan mengunci threshold.')
    winner=max(eligible,key=lambda r:(r['training_metrics']['f1'], -r['training_metrics']['keramba_fp'],
                                       -r['NDVI_gt'],-r['FAI_gt']))
    return dict(winner,scope="training-fitted demonstration, not independent ground truth",candidates=records)


def rule_positive(x, rule):
    return (x[...,6]>rule['NDVI_gt'])&(x[...,7]>rule['FAI_gt'])


def fit_classifier(family,x,y):
    if set(np.unique(y))!={0,1,2,3}:raise ValueError('Semua kelas harus ada di data latih.')
    if not np.isfinite(x).all():raise ValueError('Fitur tidak finite.')
    if family=='LR':
        model=MultinomialLogisticL2(**POLICY['LR']).fit(x,y)
        if not model.converged_:raise RuntimeError('LR belum konvergen.')
        return model
    return RandomForestClassifier(**POLICY['RF']).fit(x,y)


def forest_state(model):
    if not np.array_equal(model.classes_,np.arange(4)):raise ValueError('Urutan kelas RF tidak sesuai.')
    return {"family":"RF","n_features":model.n_features_in_,"parameters":POLICY['RF'],
            "trees":[{"left":tree.tree_.children_left.tolist(),"right":tree.tree_.children_right.tolist(),
                      "feature":tree.tree_.feature.tolist(),"threshold":tree.tree_.threshold.tolist(),
                      "value":tree.tree_.value[:,0,:].tolist()}
                     for tree in model.estimators_]}


class ForestJSON:
    """Inferensi pohon JSON dengan aturan <= pada input float32 scikit-learn."""
    def __init__(self,state):
        self.n_features=state['n_features']
        self.trees=[{k:np.array(v) for k,v in tree.items()} for tree in state['trees']]

    def predict_proba(self,x):
        x=np.asarray(x,dtype=np.float32)
        if x.ndim!=2 or x.shape[1]!=self.n_features or not np.isfinite(x).all():
            raise ValueError('Masukan RF JSON tidak valid.')
        probabilities=np.zeros((len(x),4))
        for tree in self.trees:
            nodes=np.zeros(len(x),dtype=int)
            active=tree['left'][nodes]>=0
            while active.any():
                index=np.where(active)[0];n=nodes[index];f=tree['feature'][n].astype(int)
                nodes[index]=np.where(x[index,f]<=tree['threshold'][n],tree['left'][n],tree['right'][n])
                active=tree['left'][nodes]>=0
            leaf=tree['value'][nodes]
            probabilities+=leaf/leaf.sum(axis=1,keepdims=True)
        return probabilities/len(self.trees)

    def predict(self,x):return self.predict_proba(x).argmax(axis=1)


def fit_envelope(x,y):
    bounds=[]
    for c in range(4):
        values=x[y==c];lo=values.min(axis=0);hi=values.max(axis=0)
        margin=np.maximum(hi-lo,1e-6)*POLICY['review_spectral_envelope_margin']
        bounds.append({"class":c,"low":(lo-margin).tolist(),"high":(hi+margin).tolist()})
    return bounds


def review_flags(probabilities, x_spectral, envelope, other_prediction):
    """1=skor rendah, 2=selisih rendah, 4=di luar envelope, 8=B/C berbeda."""
    p=np.asarray(probabilities)
    order=np.sort(p,axis=1)
    flags=np.zeros(len(p),dtype=np.uint8)
    flags[order[:,-1]<POLICY['review_minimum_max_score']]|=1
    flags[(order[:,-1]-order[:,-2])<POLICY['review_minimum_score_gap']]|=2
    supported=np.zeros(len(p),dtype=bool)
    for item in envelope:
        supported |= np.all((x_spectral>=item['low'])&(x_spectral<=item['high']),axis=1)
    flags[~supported]|=4
    if POLICY['review_requires_B_C_agreement']:
        flags[p.argmax(axis=1)!=other_prediction]|=8
    return flags


def selective_metrics(y,predicted,accepted):
    keep=accepted!=99
    target=y==2
    true_positive=int((target&(accepted==2)).sum())
    return {"all_pixels":len(y),"accepted_pixels":int(keep.sum()),"coverage":float(keep.mean()),
            "accepted_metrics":evaluate_4class(y[keep],accepted[keep]),
            "algae_recall_all_reference":true_positive/int(target.sum()) if target.any() else None,
            "algae_abstained":int((target&~keep).sum()),
            "counts_by_reference":{str(c):{"total":int((y==c).sum()),"accepted":int(((y==c)&keep).sum())} for c in range(4)},
            "raw_metrics":evaluate_4class(y,predicted)}


def run_revision(sr,quality,rows,cols,labels,groups,folds,eligible,baseline_models):
    from scripts.eksperimen_ml_tubes import texture_samples, model_state
    from pipeline_pcd import extract_features_b
    xb,vb=extract_features_b(sr,quality)
    rows,cols,y,g,f=[a[eligible] for a in (rows,cols,labels,groups,folds)]
    x=xb[rows,cols]
    n=len(y);all_mask=np.ones(n,dtype=bool);cache={}
    def features(train):
        key=tuple(np.where(train)[0])
        if key not in cache:
            lo,hi=np.percentile(x[train,3],[1,99])
            tex=texture_samples(sr[...,3],vb,rows,cols,float(lo),float(hi))
            if not np.isfinite(tex).all():raise ValueError('Sampel bersama kehilangan dukungan tekstur.')
            cache[key]=({"B":x,"C":np.column_stack([x,tex])},[float(lo),float(hi)])
        return cache[key]
    def select(train):
        scores={f'{family}_{name}':np.full(n,99,dtype=int) for family in POLICY['families'] for name in ['B','C']}
        splits=[];complete=True
        for inner in np.unique(f[train]):
            fit=train&(f!=inner);val=train&(f==inner)
            record={"inner_fold":int(inner),"train_groups":np.unique(g[fit]).tolist(),"val_groups":np.unique(g[val]).tolist(),
                    "train_indices":np.where(fit)[0].tolist(),"val_indices":np.where(val)[0].tolist()}
            assert not set(g[fit])&set(g[val])
            if set(y[fit])!={0,1,2,3}:
                record.update(status="not_estimable_missing_training_class",training_counts=np.bincount(y[fit],minlength=4).tolist())
                complete=False;splits.append(record);continue
            xx,quant=features(fit);record.update(status="ok",quantization_range=quant)
            for family in POLICY['families']:
                for name in ['B','C']:
                    model=fit_classifier(family,xx[name][fit],y[fit])
                    scores[f'{family}_{name}'][val]=model.predict(xx[name][val])
            splits.append(record)
        metrics={key:evaluate_4class(y[train&(p!=99)],p[train&(p!=99)]) for key,p in scores.items()}
        chosen={}
        for name in ['B','C']:
            if not complete:
                chosen[name]='LR';continue
            candidates=[]
            for family in POLICY['families']:
                m=metrics[f'{family}_{name}']
                if m['algae_recall']<POLICY['minimum_inner_recall']:continue
                fp=(m['turbid_to_algae_rate']+m['cage_to_algae_rate'])/2
                candidates.append((round(m['algae_f1'],6),-round(fp,6),family=='LR',family))
            chosen[name]=max(candidates)[-1] if candidates else 'LR'
        return chosen,{"complete_inner_four_class_training":complete,"selected":chosen,"splits":splits,"metrics":metrics,
                       "fallback_reason":None if complete else 'At least one inner training split lacks a class; fixed LR fallback, not score-based choice'}
    predictions={f'{family}_{name}':np.full(n,99,dtype=int) for family in POLICY['families'] for name in ['B','C']}
    selected={name:np.full(n,99,dtype=int) for name in ['B','C']}
    accepted={name:np.full(n,99,dtype=int) for name in ['B','C']}
    flag_array={name:np.full(n,32,dtype=np.uint8) for name in ['B','C']}
    rule_old=np.zeros(n,dtype=bool);rule_new=np.zeros(n,dtype=bool);records=[]
    for fold in range(4):
        train=f!=fold;val=f==fold
        choice,selection=select(train);xx,quant=features(train)
        models={f'{family}_{name}':fit_classifier(family,xx[name][train],y[train]) for family in POLICY['families'] for name in ['B','C']}
        for key,model in models.items():
            name=key.split('_')[1];predictions[key][val]=model.predict(xx[name][val])
        probs={name:models[f'{choice[name]}_{name}'].predict_proba(xx[name][val]) for name in ['B','C']}
        envelope=fit_envelope(x[train],y[train])
        for name,other in [('B','C'),('C','B')]:
            pred=probs[name].argmax(axis=1);selected[name][val]=pred
            flags=review_flags(probs[name],x[val],envelope,probs[other].argmax(axis=1))
            flag_array[name][val]=flags;accepted[name][val]=np.where(flags==0,pred,99)
        rule=fit_rule(x[train],y[train])
        rule_new[val]=rule_positive(x[val],rule)
        rule_old[val]=(x[val,6]>0)&(x[val,7]>.003)
        records.append({"outer_fold":fold,"train_indices":np.where(train)[0].tolist(),"val_indices":np.where(val)[0].tolist(),
                        "inner_selection":selection,"quantization_range":quant,"learned_rule":rule,
                        "training_envelope":envelope})
        print('Revision outer fold',fold,'selected',choice,flush=True)
    final_choice,final_selection=select(all_mask)
    xx,quant=features(all_mask)
    rf={name:fit_classifier('RF',xx[name],y) for name in ['B','C']}
    forest={name:forest_state(model) for name,model in rf.items()}
    for name in ['B','C']:
        np.testing.assert_allclose(ForestJSON(forest[name]).predict_proba(xx[name]),rf[name].predict_proba(xx[name]),atol=1e-12,rtol=0)
    bundle={"policy":POLICY,"selected":final_choice,"RF_models":forest,
            "training_envelope":fit_envelope(x,y),"learned_rule":fit_rule(x,y),"quantization_range":quant,
            "frozen_before_other_observations":True}
    runtime={"models":{name:baseline_models[name] if final_choice[name]=='LR' else rf[name] for name in ['B','C']},
             "bundle":bundle}
    revision={"policy":POLICY,"scope":"nested development comparison on provisional labels; not independent accuracy",
              "folds":records,"final_selection":final_selection,"selected_for_maps":final_choice,
              "candidate_metrics":{key:evaluate_4class(y,p) for key,p in predictions.items()},
              "nested_selected_metrics":{name:evaluate_4class(y,p) for name,p in selected.items()},
              "selective_metrics":{name:selective_metrics(y,selected[name],accepted[name]) for name in ['B','C']},
              "rule_OOF":{"old":binary_metrics(y,rule_old),"learned":binary_metrics(y,rule_new)},
              "final_rule":bundle['learned_rule'],"class_groups":{str(c):np.unique(g[y==c]).tolist() for c in range(4)},
              "samples":[{"row":int(r),"col":int(c),"label":int(t),"group":int(gg),"fold":int(ff),
                           "predictions":{k:int(v[i]) for k,v in predictions.items()},
                           "selected":{k:int(v[i]) for k,v in selected.items()},
                           "accepted":{k:int(v[i]) for k,v in accepted.items()},
                           "review_flags":{k:int(v[i]) for k,v in flag_array.items()},
                           "old_rule":bool(rule_old[i]),"learned_rule":bool(rule_new[i])}
                         for i,(r,c,t,gg,ff) in enumerate(zip(rows,cols,y,g,f))]}
    return revision,bundle,runtime


def restore_revision(state,baseline_models):
    return {"bundle":state,"models":{name:baseline_models[name] if family=='LR' else ForestJSON(state['RF_models'][name])
                                      for name,family in state['selected'].items()}}


def predict_revision(runtime,base,augmented):
    models=runtime['models'];bundle=runtime['bundle']
    probs={"B":models['B'].predict_proba(base),"C":models['C'].predict_proba(augmented)}
    raw={name:p.argmax(axis=1).astype('uint8') for name,p in probs.items()}
    flags={name:review_flags(probs[name],base,bundle['training_envelope'],raw[other])
           for name,other in [('B','C'),('C','B')]}
    accepted={name:np.where(flags[name]==0,raw[name],99).astype('uint8') for name in ['B','C']}
    return raw,accepted,flags
