from hyperopt import fmin, tpe, hp, Trials, STATUS_OK
from .model import build_model
import numpy as np
def tune(x,y,xv,yv,n_classes,seed=42,max_evals=30):
    from tensorflow.keras.utils import to_categorical
    space={'batch':hp.choice('batch',[32,64,128,256,512]),'lr':hp.loguniform('lr',np.log(1e-4),np.log(1e-3)),
           'dropout':hp.uniform('dropout',0,.95),'neurons':hp.choice('neurons',[32,64,128,256,512,1024])}
    trials=Trials()
    trial_no={'n':0}
    def objective(p):
        trial_no['n']+=1; print(f'Hyperopt trial {trial_no["n"]}/{max_evals}: batch={p["batch"]}, neurons={p["neurons"]}, dropout={p["dropout"]:.3f}, lr={p["lr"]:.6g}',flush=True)
        m=build_model(x.shape[1],n_classes,[p['neurons']]*3,p['dropout'],p['lr'])
        cb=[__import__('tensorflow').keras.callbacks.EarlyStopping(monitor='val_loss',patience=10,restore_best_weights=True)]
        h=m.fit(x,to_categorical(y,n_classes),validation_data=(xv,to_categorical(yv,n_classes)),epochs=150,batch_size=p['batch'],verbose=0,callbacks=cb)
        score=float(min(h.history['val_loss'])); print(f'  best validation loss={score:.6f}',flush=True)
        return {'loss':score,'status':STATUS_OK}
    idx=fmin(objective,space,algo=tpe.suggest,max_evals=max_evals,trials=trials,rstate=np.random.default_rng(seed),show_progressbar=False)
    from hyperopt import space_eval
    return space_eval(space,idx)
