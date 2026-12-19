"""Fast synthetic smoke run of downstream stages; outputs live only in artifacts/smoke."""
import json
from pathlib import Path
import sys
import numpy as np
import tensorflow as tf
PROJECT_ROOT=Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path: sys.path.insert(0,str(PROJECT_ROOT))
from config import ROOT,SEED
from src.preprocessing import seed_everything
from src.train import train_model
from src.attacks import generate
from src.counterfactuals import Feasibility,generate_counterfactual
from src.evaluate import evaluate
from src.explain_dalex import explain
from src.pca_analysis import project
from src.plots import metric_bars,pca_grid,importance_heatmap
from src.stability import stability

class ThresholdModel:
    """Differentiable tiny fixture that guarantees a known CF flip."""
    input_shape=(None,4); output_shape=(None,2)
    def __call__(self,x,training=False):
        x=tf.convert_to_tensor(x,dtype=tf.float32)
        return tf.nn.softmax(tf.concat([.5-x[:,0:1],x[:,0:1]-.5],axis=1),axis=1)

def main():
    seed_everything(SEED); out=ROOT/'artifacts'/'smoke'; out.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(SEED)
    x=rng.uniform(.05,.95,size=(80,4)).astype('float32'); y=(x[:,0]>=.5).astype('int64')
    xtr,xv,xt=x[:48],x[48:64],x[64:]; ytr,yv,yt=y[:48],y[48:64],y[64:]
    params={'batch':16,'lr':1e-3,'dropout':.05,'neurons':8}
    names=['Class 0','Class 1']; models={}; histories={}

    baseline,h=train_model(xtr,ytr,xv,yv,2,params,epochs=2,patience=10,seed=SEED)
    models['Baseline']=baseline; histories['Baseline']=h.history; baseline.save(out/'baseline.keras')
    fgsm=generate(baseline,xtr,ytr,'FGSM',eps=.01)
    pgd=generate(baseline,xtr,ytr,'PGD',eps=.01,step_size=10,max_iter=10)
    for label,adv in [('FGSM',fgsm),('PGD',pgd)]:
        assert np.max(np.abs(adv-xtr))<=.010001
        np.save(out/f'{label.lower()}_samples.npy',adv)

    for label,adv,key in [('AT-FGSM',fgsm,'at_fgsm'),('AT-PGD',pgd,'at_pgd')]:
        xx=np.concatenate([xtr,adv]); yy=np.concatenate([ytr,ytr])
        model,h=train_model(xx,yy,xv,yv,2,params,epochs=2,patience=10,seed=SEED)
        model.save(out/f'{key}.keras'); models[label]=model; histories[label]=h.history

    cf_model=ThresholdModel(); source=np.array([.1,.25,.45,.75],dtype='float32')
    cf=generate_counterfactual(cf_model,source,Feasibility(tau=1.),iterations=30,step_size=.05,seed=SEED)
    assert cf is not None and np.argmax(cf_model(cf[None]).numpy()[0])!=np.argmax(cf_model(source[None]).numpy()[0])
    assert np.abs(cf-source).sum()<=1.
    np.savez_compressed(out/'cf_sample.npz',source=source,counterfactual=cf,label=np.array([0]))
    xx=np.concatenate([xtr,cf[None]]); yy=np.concatenate([ytr,np.array([0],dtype='int64')])
    model,h=train_model(xx,yy,xv,yv,2,params,epochs=2,patience=10,seed=SEED)
    model.save(out/'cf_aug.keras'); models['CF-Aug']=model; histories['CF-Aug']=h.history

    metrics={name:evaluate(model,xt,yt,names) for name,model in models.items()}
    (out/'metrics.json').write_text(json.dumps(metrics,indent=2)); (out/'learning_curves.json').write_text(json.dumps(histories))
    tables={}
    for name,model in models.items():
        table=explain(model,np.concatenate([xtr,fgsm]) if name=='AT-FGSM' else np.concatenate([xtr,pgd]) if name=='AT-PGD' else xx if name=='CF-Aug' else xtr,
                      np.concatenate([ytr,ytr]) if name in ('AT-FGSM','AT-PGD') else yy if name=='CF-Aug' else ytr,
                      ['f0','f1','f2','f3'],names)
        table.to_csv(out/f'importance_{name.lower().replace("-","_")}.csv',index=False); tables[name]=table
    importance_heatmap(tables,out/'fig4_importance.png'); stability(tables).to_csv(out/'importance_stability.csv',index=False)
    pca=project(xtr,{'CF':(source[None],cf[None]),'FGSM':fgsm,'PGD':pgd},SEED)
    np.savez_compressed(out/'pca.npz',original=pca[1],**pca[2]); (out/'pca_displacement.json').write_text(json.dumps(pca[3],indent=2))
    metric_bars(metrics,out/'fig2_metrics.png'); pca_grid({'nslkdd':pca},out/'fig3_pca.png')
    summary={'status':'PASS','scope':'synthetic smoke only','train_rows':len(xtr),'validation_rows':len(xv),'test_rows':len(xt),
             'stages':['baseline training','FGSM','PGD','AT training','counterfactual generation and feasibility','CF-Aug training','evaluation','DALEX','stability','PCA','plots'],
             'artifacts':'artifacts/smoke/','used_for_real_metrics':False}
    (out/'smoke_report.json').write_text(json.dumps(summary,indent=2)); print(json.dumps(summary,indent=2))

if __name__=='__main__': main()
