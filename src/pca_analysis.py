import numpy as np
from sklearn.decomposition import PCA
def project(original,synthetics,seed=42):
    original=np.asarray(original,dtype='float32')
    p=PCA(n_components=2,random_state=seed).fit(original)
    z=p.transform(original)
    projected={}; distances={}
    for k,value in synthetics.items():
        if isinstance(value,tuple): source,samples=value; source=np.asarray(source,dtype='float32'); samples=np.asarray(samples,dtype='float32'); zs=p.transform(source)
        else: samples=np.asarray(value,dtype='float32'); zs=z[:len(samples)]
        zm=p.transform(samples) if len(samples) else np.empty((0,2)); projected[k]=zm
        distances[k]=float(np.linalg.norm(zm-zs,axis=1).mean()) if len(zm) else float('nan')
    return p,z,projected,distances
