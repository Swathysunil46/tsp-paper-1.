"""Small, deterministic CF-search setting comparison on NSL validation rows only."""
import json
import numpy as np
import pandas as pd
import tensorflow as tf
from config import ROOT, SEED, VALIDATION_FRACTION
from src.data_nslkdd import load_nslkdd
from src.preprocessing import split_scale
from src.counterfactuals import Feasibility, generate_counterfactuals

SETTINGS = [
    dict(tau=3.0, step_size=.10, iterations=80, top_k=1, restarts=16, selection_noise=.20, target_strategy='restart'),
]

def main():
    raw=ROOT/'data'/'raw'
    x,y,_,_,_,_=load_nslkdd(raw/'KDDTrain+_20Percent.txt',raw/'KDDTest+.txt')
    _,xv,_,yv,_,_=split_scale(np.asarray(x,dtype='float32'),np.asarray(y,dtype='int64'),
                                VALIDATION_FRACTION,SEED,return_imputer=True)
    art=ROOT/'artifacts'/'nslkdd'; model=tf.keras.models.load_model(art/'baseline.keras')
    meta=json.loads((art/'feature_constraints.json').read_text())
    names=['Normal','DoS','Probe','R2L','U2R']; rows=[]
    for si,s in enumerate(SETTINGS,1):
        f=Feasibility(binary=tuple(meta['binary']),integer_transforms=tuple(tuple(v) for v in meta['integer_transforms']),
                      onehot_groups=tuple(tuple(g) for g in meta['onehot_groups']),immutable=tuple(meta['immutable']),tau=s['tau'])
        rng=np.random.default_rng(SEED); picked=[]
        # Fixed cap keeps tuning small; include all validation U2R rows (only two).
        for cls in range(5):
            ids=np.flatnonzero(yv==cls); picked.extend(rng.choice(ids,size=min(20,len(ids)),replace=False).tolist())
        per={i:dict(seeds=0,attempts=0,unique=0,dist=[]) for i in range(5)}
        for j,index in enumerate(picked):
            cls=int(yv[index]); q=per[cls]; q['seeds']+=1; q['attempts']+=s['restarts']
            candidates=generate_counterfactuals(model,xv[index],f,count=s['restarts'],iterations=s['iterations'],
                step_size=s['step_size'],seed=SEED+si*10000+j,top_k=s['top_k'],selection_noise=s['selection_noise'],
                target_strategy=s['target_strategy'])
            q['unique']+=len(candidates); q['dist'].extend(float(np.abs(cf-xv[index]).sum()) for cf in candidates)
        for cls,q in per.items():
            ds=q.pop('dist'); rows.append({'setting':si,**s,'class':names[cls],**{k:v for k,v in q.items()},
                'yield_per_restart':q['unique']/q['attempts'] if q['attempts'] else 0,
                'median_l1':float(np.median(ds)) if ds else None,'p95_l1':float(np.percentile(ds,95)) if ds else None})
        print(f"setting {si}: {s}; generated per class: " + ', '.join(f"{names[c]}={per[c]['unique']}" for c in per),flush=True)
    table=pd.DataFrame(rows); out=art/'cf_validation_tuning.csv'; table.to_csv(out,index=False)
    print(table.to_string(index=False)); print(f'Saved: {out}')

if __name__=='__main__': main()
