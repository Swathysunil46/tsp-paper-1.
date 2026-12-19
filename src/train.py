from .model import build_model
def train_model(x,y,xv,yv,n_classes,params,epochs=150,patience=10,seed=42,backup_dir=None):
    import tensorflow as tf
    from tensorflow.keras.utils import to_categorical
    tf.keras.utils.set_random_seed(seed)
    m=build_model(x.shape[1],n_classes,[params['neurons']]*3,params['dropout'],params['lr'])
    cb=[tf.keras.callbacks.EarlyStopping(monitor='val_loss',patience=patience,restore_best_weights=True)]
    if backup_dir:
        cb.insert(0,tf.keras.callbacks.BackupAndRestore(backup_dir=str(backup_dir),save_freq='epoch'))
    hist=m.fit(x,to_categorical(y,n_classes),validation_data=(xv,to_categorical(yv,n_classes)),epochs=epochs,batch_size=params['batch'],callbacks=cb,verbose=2)
    return m,hist
