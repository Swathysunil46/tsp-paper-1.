from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import train_test_split
from src.preprocessing import split_scale
from src.counterfactuals import Feasibility, generate_counterfactual

def test_scaler_fits_training_only():
    x=np.arange(40,dtype=float).reshape(20,2); y=np.array([0,1]*10)
    xtr,_,_,_=train_test_split(x,y,test_size=.2,random_state=42,stratify=y)
    tr,val,_,_,scaler=split_scale(x,y,.2,42)
    assert np.allclose(scaler.data_min_,xtr.min(axis=0))
    assert np.allclose(scaler.data_max_,xtr.max(axis=0))
    assert np.allclose(tr,scaler.transform(xtr))

def test_attack_epsilon_bound_and_doubled_training_size():
    tf=pytest.importorskip('tensorflow'); art=pytest.importorskip('art')
    from art.estimators.classification import TensorFlowV2Classifier
    from art.attacks.evasion import FastGradientMethod,ProjectedGradientDescent
    rng=np.random.default_rng(42); x=rng.random((16,4),dtype=np.float32); y=np.eye(2,dtype='float32')[np.arange(16)%2]
    model=tf.keras.Sequential([tf.keras.layers.Input((4,)),tf.keras.layers.Dense(8,activation='relu'),tf.keras.layers.Dense(2,activation='softmax')])
    model.compile(optimizer='adam',loss='categorical_crossentropy'); model.fit(x,y,epochs=1,verbose=0)
    clf=TensorFlowV2Classifier(model=model,nb_classes=2,input_shape=(4,),loss_object=tf.keras.losses.CategoricalCrossentropy(),clip_values=(0.,1.))
    for attack in (FastGradientMethod(estimator=clf,eps=.01,norm=np.inf),ProjectedGradientDescent(estimator=clf,norm=np.inf,eps=.01,eps_step=10.,max_iter=10,verbose=False)):
        adv=attack.generate(x=x,y=y)
        assert np.max(np.abs(adv-x))<=.010001
        augmented=np.concatenate([x,adv])
        assert len(augmented)==2*len(x)

def test_counterfactual_flips_and_obeys_tau_and_feasibility():
    tf=pytest.importorskip('tensorflow')
    class ThresholdModel:
        input_shape=(1,); output_shape=(None,2)
        def __call__(self,x,training=False):
            x=tf.convert_to_tensor(x,dtype=tf.float32)
            return tf.nn.softmax(tf.concat([.5-x,x-.5],axis=1))
    model=ThresholdModel(); f=Feasibility(binary=(0,),tau=1.)
    # Latent updates accumulate across projections, then the projected binary flip is rechecked.
    x=np.array([0.],dtype='float32')
    binary_cf=generate_counterfactual(model,x,f,iterations=5,step_size=.1)
    assert binary_cf is not None and f.valid(binary_cf,x)
    assert binary_cf[0] == 1. and np.argmax(model(tf.constant(x[None])).numpy()[0]) != np.argmax(model(tf.constant(binary_cf[None])).numpy()[0])
    # Continuous case flips within the L1 budget.
    f=Feasibility(tau=.8); x=np.array([.1],dtype='float32')
    cf=generate_counterfactual(model,x,f,iterations=20,step_size=.05)
    assert cf is not None and f.valid(cf,x)
    assert np.argmax(model(tf.constant(x[None])).numpy()[0]) != np.argmax(model(tf.constant(cf[None])).numpy()[0])
    assert np.abs(cf-x).sum()<=f.tau

@pytest.mark.parametrize('train_file,test_file,expected_train,expected_test',[
    ('KDDTrain+_20Percent.txt','KDDTest+.txt',25192,22544)])
def test_nsl_dataset_sizes_and_table4_baseline_counts(train_file,test_file,expected_train,expected_test):
    root=Path(__file__).resolve().parents[1]/'data'/'raw'
    a,b=root/train_file,root/test_file
    if not (a.exists() and b.exists()): pytest.skip('NSL-KDD files absent; run python scripts/download_nslkdd.py')
    from scripts.download_nslkdd import _normalize,_verify
    train=_normalize(pd.read_csv(a,header=None)); test=_normalize(pd.read_csv(b,header=None)); _verify(train,test)
    assert len(train)==expected_train and len(test)==expected_test

def test_cicids_sizes_and_baseline_counts():
    root=Path(__file__).resolve().parents[1]/'data'/'raw'/'cicids17'
    files=list(root.glob('*.csv'))
    if not files: pytest.skip('Refined WTMC CICIDS2017 data absent; see README.md manual download instructions')
    from src.data_cicids17 import load_cicids17,CIC_TRAIN_COUNTS
    x,y,xt,yt,_,_=load_cicids17(files)
    assert len(x)==len(xt)==100000 and x.shape[1]==72
    assert np.bincount(y,minlength=9).tolist()==CIC_TRAIN_COUNTS
