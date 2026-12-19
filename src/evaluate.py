import numpy as np
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
def evaluate(model,x,y,names):
    x=np.asarray(x,dtype='float32'); y=np.asarray(y)
    pred=np.argmax(model.predict(x,verbose=0),axis=1)
    return {'OA':float(accuracy_score(y,pred)),'WeightedF1':float(f1_score(y,pred,average='weighted',zero_division=0)),
            'MacroF1':float(f1_score(y,pred,average='macro',zero_division=0)),
            'per_class_f1':dict(zip(names,map(float,f1_score(y,pred,average=None,labels=np.arange(len(names)),zero_division=0)))),
            'confusion_matrix':confusion_matrix(y,pred,labels=np.arange(len(names))).tolist()}
