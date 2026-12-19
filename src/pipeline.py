"""Seeded, stage-resumable experiment pipeline. Only measured outputs are saved."""
import json
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from config import ROOT,DATASETS,SEED,VALIDATION_FRACTION,CF_ATTEMPTS,CF_MAX_ITER,CF_STEP_SIZE,CF_TAU,CF_TARGET_COUNTS,CF_CALIBRATION_RESTARTS,CF_MAX_ATTEMPTS_PER_SAMPLE,CF_SEARCH_TOP_K,CF_SEARCH_NOISE,CF_SEARCH_TARGET,CF_ATTEMPTS_BY_CLASS,CF_TOP_K_BY_CLASS
from .preprocessing import seed_everything,split_scale
from .train import train_model
from .tuning import tune
from .attacks import generate
from .counterfactuals import Feasibility,generate_counterfactuals,calibrate_attempt_budgets
from .evaluate import evaluate
from .explain_dalex import explain
from .pca_analysis import project
from .plots import metric_bars,pca_grid
from .plots import importance_heatmap
from .stability import stability
from .report import generate_report

def run_dataset(name,loader,force=False,regenerate_cf=False):
    seed_everything(SEED); x,y,xt,yt,features,loader_metadata=loader(); cfg=DATASETS[name]
    # Normalize dataframe-backed loader results before any NumPy indexing/math.
    x=np.asarray(x,dtype=np.float32); xt=np.asarray(xt,dtype=np.float32)
    y=np.asarray(y,dtype=np.int64); yt=np.asarray(yt,dtype=np.int64)
    if len(x)!=cfg['train_size'] or len(xt)!=cfg['test_size']:
        raise ValueError(f"{name}: expected {cfg['train_size']}/{cfg['test_size']} rows, got {len(x)}/{len(xt)}")
    counts=np.bincount(y,minlength=len(cfg['classes']))
    if counts.tolist()!=cfg['train_counts']:
        raise ValueError(f"{name} training labels differ from Table 4 baseline counts: {counts.tolist()}")
    xtr,xv,ytr,yv,scaler,imputer=split_scale(x,y,VALIDATION_FRACTION,SEED,return_imputer=True)
    xt=scaler.transform(imputer.transform(xt)).astype('float32').clip(0,1)
    n_classes=len(cfg['classes']); out=ROOT/'artifacts'/name; out.mkdir(parents=True,exist_ok=True)
    import tensorflow as tf

    cfg_file=out/'best_config.json'
    if cfg_file.exists() and not force: params=json.loads(cfg_file.read_text())
    else:
        print(f'[{name}] Hyperopt TPE: 30 trials')
        params=tune(xtr,ytr,xv,yv,n_classes,SEED,30)
        temp=cfg_file.with_suffix('.json.tmp'); temp.write_text(json.dumps(params,indent=2)); temp.replace(cfg_file)
    np.savez_compressed(out/'scaler.npz',scale=scaler.scale_,min=scaler.min_)
    (out/'features.json').write_text(json.dumps(features,indent=2))
    (out/'data_cleaning.json').write_text(json.dumps(loader_metadata,indent=2))
    binary_names={'land','logged_in','root_shell','su_attempted','is_host_login','is_guest_login'}
    binary=[]; integer_transforms=[]; groups={}
    for i,feature in enumerate(features):
        if any(feature.startswith(p) for p in ('protocol_type_','service_','flag_')):
            group=feature.split('_',1)[0]; groups.setdefault(group,[]).append(i)
        else:
            raw_values=x[:,i][np.isfinite(x[:,i])]
            if feature in binary_names or (len(raw_values)>0 and set(np.unique(raw_values)).issubset({0.,1.})):
                binary.append(i)
            elif len(raw_values)>2 and np.allclose(raw_values,np.rint(raw_values)):
                integer_transforms.append([i,float(scaler.scale_[i]),float(scaler.min_[i])])
    immutable=[i for i,feature in enumerate(features) if feature.startswith('protocol_type_')]
    feature_types={feature:'continuous' for feature in features}
    for i in binary: feature_types[features[i]]='binary'
    for i,_,_ in integer_transforms: feature_types[features[int(i)]]='integer/count'
    for group,indices in groups.items():
        for i in indices: feature_types[features[i]]=f'one-hot categorical ({group})'
    constraints={'feature_types':feature_types,'bounds':{feature:[0.0,1.0] for feature in features},
                 'binary':binary,'integer_transforms':integer_transforms,'onehot_groups':list(groups.values()),
                 'immutable':immutable,'invariants':['non-negative','min-max [0,1] bounds','valid one-hot groups'],
                 'immutable_protocol_columns':[features[i] for i in immutable],'tau':CF_TAU}
    (out/'feature_constraints.json').write_text(json.dumps(constraints,indent=2))
    np.savez_compressed(out/'test_samples.npz',X=xt,y=yt)
    histories={}; metrics={}; models={}; augsets={}; synthetic={}

    def train_or_load(key,tx,ty,force_stage=False):
        path=out/f'{key}.keras'
        if path.exists() and not (force or force_stage):
            print(f'[{name}] Reusing completed stage {key}'); return tf.keras.models.load_model(path),{}
        print(f'[{name}] Training {key} (max 150 epochs; early stopping patience 10)')
        model,hist=train_model(tx,ty,xv,yv,n_classes,params,seed=SEED,backup_dir=out/'checkpoints'/key)
        model.save(path); return model,hist.history

    baseline,h=train_or_load('baseline',xtr,ytr); models['Baseline']=baseline; histories['Baseline']=h
    metrics['Baseline']=evaluate(baseline,xt,yt,cfg['classes'])
    for model_name,kind,stage in [('AT-FGSM','FGSM','fgsm'),('AT-PGD','PGD','pgd')]:
        cache=out/f'{stage}_augmented.npz'
        if cache.exists() and not force: adv=np.load(cache)['x']
        else:
            print(f'[{name}] Generating {kind} training set')
            adv=generate(baseline,xtr,ytr,kind); np.savez_compressed(cache,x=adv,y=ytr)
        synthetic[kind]=adv; xx=np.concatenate((xtr,adv)); yy=np.concatenate((ytr,ytr)); augsets[model_name]=(xx,yy)
        np.savez_compressed(out/f'{stage}_train.npz',X=xx,y=yy)
        model,h=train_or_load(stage,xx,yy); models[model_name]=model; histories[model_name]=h
        metrics[model_name]=evaluate(model,xt,yt,cfg['classes'])

    # Feasibility metadata for each dataset must be specified by its source columns.
    # Encoded categorical/integer features cannot be called feasible until mapped.
    f=Feasibility(binary=tuple(binary),integer_transforms=tuple(tuple(v) for v in integer_transforms),
                  onehot_groups=tuple(tuple(g) for g in groups.values()),immutable=tuple(immutable),tau=CF_TAU)
    cf_cache=out/'counterfactuals.npz'; cf_source=[]; cf_y=[]
    if cf_cache.exists() and not (force or regenerate_cf):
        saved=np.load(cf_cache); cf=saved['x']; cf_y=saved['y']; cf_source=saved['source']
    else:
        if name in CF_TARGET_COUNTS:
            budget_path=out/'cf_attempt_budgets.json'
            if name in CF_ATTEMPTS_BY_CLASS:
                budgets=CF_ATTEMPTS_BY_CLASS[name]
                budget_path.write_text(json.dumps(budgets,indent=2))
            elif budget_path.exists() and not (force or regenerate_cf): budgets=json.loads(budget_path.read_text())
            else:
                train_counts=np.bincount(ytr,minlength=n_classes)
                budgets=calibrate_attempt_budgets(baseline,xv,yv,train_counts,CF_TARGET_COUNTS[name],f,n_classes,
                    CF_CALIBRATION_RESTARTS,CF_MAX_ATTEMPTS_PER_SAMPLE,CF_MAX_ITER,CF_STEP_SIZE,SEED)
                budget_path.write_text(json.dumps(budgets,indent=2))
        else: budgets={str(c):CF_ATTEMPTS for c in range(n_classes)}
        print(f'[{name}] Generating constrained counterfactual candidates with validation-calibrated class budgets: {budgets}',flush=True)
        settings={'tau':CF_TAU,'step_size':CF_STEP_SIZE,'iterations':CF_MAX_ITER,'top_k':CF_SEARCH_TOP_K,
                  'selection_noise':CF_SEARCH_NOISE,'target_strategy':CF_SEARCH_TARGET,
                  'per_class_attempts':budgets,'per_class_top_k':CF_TOP_K_BY_CLASS.get(name,{}),
                  'calibration_source':'validation split only'}
        (out/'cf_search_settings.json').write_text(json.dumps(settings,indent=2))
        settings_signature=json.dumps(settings,sort_keys=True)
        signature_id=hashlib.sha256(settings_signature.encode('utf-8')).hexdigest()[:12]
        partial=out/f'counterfactuals.partial.{signature_id}.npz'; start_i=0
        if partial.exists():
            saved=np.load(partial)
            if 'settings_signature' in saved and str(saved['settings_signature'].item())==settings_signature:
                cf=list(saved['x']); cf_y=list(saved['y']); cf_source=list(saved['source']); start_i=int(saved['next_index'])
                print(f'[{name}] Resuming CF search at row {start_i}/{len(xtr)}',flush=True)
            else:
                raise ValueError(f'{name}: settings-specific partial checkpoint signature mismatch: {partial}')
        else: cf=[]; cf_y=[]; cf_source=[]
        generated_counts=np.bincount(np.asarray(cf_y,dtype=np.int64),minlength=n_classes); fit_counts=np.bincount(ytr,minlength=n_classes)
        for i in range(start_i,len(xtr)):
            row,label=xtr[i],ytr[i]
            if int(label)==0 and (i%20)!=0: continue
            if i%250==0: print(f'[{name}] CF search {i}/{len(xtr)}; generated={generated_counts.tolist()}',flush=True)
            budget=int(budgets[str(int(label))]); target=CF_TARGET_COUNTS.get(name)
            remaining=(target[int(label)]-int(fit_counts[int(label)])-generated_counts[int(label)]) if target else budget
            if remaining<=0: continue
            top_k=int(CF_TOP_K_BY_CLASS.get(name,{}).get(str(int(label)),CF_SEARCH_TOP_K))
            candidates=generate_counterfactuals(baseline,row,f,count=min(budget,remaining),iterations=CF_MAX_ITER,
                step_size=CF_STEP_SIZE,seed=SEED+i,top_k=top_k,selection_noise=CF_SEARCH_NOISE,
                target_strategy=CF_SEARCH_TARGET)
            for candidate in candidates: cf.append(candidate); cf_y.append(label); cf_source.append(row)
            generated_counts[int(label)]+=len(candidates)
            if (i+1)%250==0:
                np.savez(partial,x=np.asarray(cf,dtype='float32').reshape((-1,xtr.shape[1])),
                    y=np.asarray(cf_y,dtype=ytr.dtype),source=np.asarray(cf_source,dtype='float32').reshape((-1,xtr.shape[1])),
                    next_index=np.array(i+1),settings_signature=np.array(settings_signature))
        cf=np.asarray(cf,dtype='float32').reshape((-1,xtr.shape[1])); cf_y=np.asarray(cf_y,dtype=ytr.dtype)
        cf_source=np.asarray(cf_source,dtype='float32').reshape((-1,xtr.shape[1])); np.savez_compressed(cf_cache,x=cf,y=cf_y,source=cf_source)
        if partial.exists(): partial.unlink()
    synthetic['CF']=(cf_source,cf); xc=np.concatenate((xtr,cf)); yc=np.concatenate((ytr,cf_y)); augsets['CF-Aug']=(xc,yc)
    np.savez_compressed(out/'cf_aug_train.npz',X=xc,y=yc)
    model,h=train_or_load('cf_aug',xc,yc,force_stage=regenerate_cf); models['CF-Aug']=model; histories['CF-Aug']=h
    metrics['CF-Aug']=evaluate(model,xt,yt,cfg['classes'])

    (out/'metrics.json').write_text(json.dumps(metrics,indent=2)); (out/'learning_curves.json').write_text(json.dumps(histories))
    count_rows=[]
    for mname,(xx,yy) in [('Baseline',(xtr,ytr)),*augsets.items()]:
        n=np.bincount(yy,minlength=n_classes)
        count_rows += [{'model':mname,'class':c,'count':int(n[i])} for i,c in enumerate(cfg['classes'])]
    pd.DataFrame(count_rows).to_csv(out/'augmentation_counts.csv',index=False)
    tables={}
    for modelname,model in models.items():
        dest=out/f'importance_{modelname.lower().replace("-","_")}.csv'
        if not dest.exists() or force or (regenerate_cf and modelname=='CF-Aug'):
            xx,yy=augsets.get(modelname,(xtr,ytr)); print(f'[{name}] DALEX importance: {modelname}')
            explain(model,xx,yy,features,cfg['classes']).to_csv(dest,index=False)
        tables[modelname]=pd.read_csv(dest)
    importance_heatmap(tables,out/'fig4_importance.png')
    stability(tables).to_csv(out/'importance_stability.csv',index=False)
    print(f'[{name}] PCA projections and displacement')
    pca=project(xtr,synthetic,SEED); metric_bars(metrics,out/'fig2_metrics.png')
    np.savez_compressed(out/'pca.npz',original=pca[1],**pca[2]); (out/'pca_displacement.json').write_text(json.dumps(pca[3],indent=2))
    pca_grid({name:pca},out/'fig3_pca.png')
    generate_report()
    return metrics
