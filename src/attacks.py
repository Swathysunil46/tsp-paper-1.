import numpy as np
def generate(model,x,y,kind,eps=.01,step_size=10.,max_iter=10):
    """ART l-infinity attack, retaining source labels. Requires TensorFlow ART backend."""
    x=np.asarray(x,dtype='float32'); y=np.asarray(y,dtype='int64')
    from art.estimators.classification import TensorFlowV2Classifier
    from art.attacks.evasion import FastGradientMethod, ProjectedGradientDescent
    import tensorflow as tf
    classifier=TensorFlowV2Classifier(model=model,nb_classes=model.output_shape[-1],input_shape=(x.shape[1],),loss_object=tf.keras.losses.CategoricalCrossentropy(),clip_values=(0.,1.))
    if kind.upper()=='FGSM': attack=FastGradientMethod(estimator=classifier,eps=eps,norm=np.inf)
    elif kind.upper()=='PGD': attack=ProjectedGradientDescent(estimator=classifier,norm=np.inf,eps=eps,eps_step=step_size,max_iter=max_iter,verbose=False)
    else: raise ValueError(kind)
    z=attack.generate(x=x.astype('float32'),y=np.eye(model.output_shape[-1],dtype='float32')[y])
    if np.max(np.abs(z-x))>eps+1e-6: raise AssertionError('ART attack exceeded epsilon')
    return np.clip(z,0,1)
