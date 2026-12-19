import random
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.impute import SimpleImputer

def seed_everything(seed=42):
    random.seed(seed); np.random.seed(seed)
    try:
        import tensorflow as tf
        tf.keras.utils.set_random_seed(seed)
    except ImportError:
        pass

def split_scale(X, y, validation_fraction=.2, seed=42, return_imputer=False):
    """Stratified split; imputer and scaler learn from training rows only."""
    X = np.asarray(X, dtype=np.float32); y = np.asarray(y)
    xtr, xval, ytr, yval = train_test_split(X,y,test_size=validation_fraction,
        random_state=seed,stratify=y)
    imputer=SimpleImputer(strategy='median').fit(xtr)
    xtr=imputer.transform(xtr); xval=imputer.transform(xval)
    scaler=MinMaxScaler().fit(xtr)
    result=(scaler.transform(xtr).astype('float32'), scaler.transform(xval).astype('float32'), ytr, yval, scaler)
    return result+(imputer,) if return_imputer else result

def clean_numeric(frame):
    """Replace infinities with missing, then impute numeric columns by train medians upstream."""
    return frame.replace([np.inf,-np.inf],np.nan)
