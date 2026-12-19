"""U2R restart/yield check on the two validation U2R rows; never reads test data."""
import json
import numpy as np
import tensorflow as tf
from config import ROOT, SEED, VALIDATION_FRACTION
from src.data_nslkdd import load_nslkdd
from src.preprocessing import split_scale
from src.counterfactuals import Feasibility, generate_counterfactuals

SETTINGS = [
    dict(tau=3., step=.1, iterations=80, top_k=1, restarts=256, noise=.2),
    dict(tau=3., step=.1, iterations=80, top_k=1, restarts=512, noise=.2),
    dict(tau=3., step=.1, iterations=80, top_k=1, restarts=1024, noise=.2),
    dict(tau=5., step=.1, iterations=80, top_k=1, restarts=1024, noise=.2),
    dict(tau=3., step=.1, iterations=80, top_k=4, restarts=1024, noise=.2),
    dict(tau=3., step=.1, iterations=80, top_k=1, restarts=1024, noise=.5),
]

def main():
    raw=ROOT/'data'/'raw'; x,y,*_=load_nslkdd(raw/'KDDTrain+_20Percent.txt',raw/'KDDTest+.txt')
    _,xv,_,yv,_,_=split_scale(np.asarray(x,dtype='float32'),np.asarray(y,dtype='int64'),VALIDATION_FRACTION,SEED,return_imputer=True)
    art=ROOT/'artifacts'/'nslkdd'; model=tf.keras.models.load_model(art/'baseline.keras')
    m=json.loads((art/'feature_constraints.json').read_text()); results=[]
    ids=np.flatnonzero(yv==4)
    fmeta={'binary':tuple(m['binary']),'integer_transforms':tuple(tuple(v) for v in m['integer_transforms']),
           'onehot_groups':tuple(tuple(g) for g in m['onehot_groups']),'immutable':tuple(m['immutable'])}
    for si,s in enumerate(SETTINGS,1):
        f=Feasibility(**fmeta,tau=s['tau']); per_seed=[]; ds=[]
        for j,idx in enumerate(ids):
            c=generate_counterfactuals(model,xv[idx],f,count=s['restarts'],iterations=s['iterations'],step_size=s['step'],
                seed=SEED+si*1000+j,top_k=s['top_k'],selection_noise=s['noise'],target_strategy='restart')
            per_seed.append(len(c)); ds.extend(float(np.abs(v-xv[idx]).sum()) for v in c)
        row={'setting':si,**s,'validation_u2r_seeds':len(ids),'unique_total':sum(per_seed),
             'per_seed':per_seed,'yield_per_restart':sum(per_seed)/(len(ids)*s['restarts']),
             'median_l1':float(np.median(ds)) if ds else None,'p95_l1':float(np.percentile(ds,95)) if ds else None}
        results.append(row); print(row,flush=True)
    (art/'cf_u2r_validation_tuning.json').write_text(json.dumps(results,indent=2))

if __name__=='__main__':main()
