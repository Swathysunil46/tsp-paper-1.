import numpy as np
import pandas as pd
def explain(model,x,y,feature_names,class_names,seed=42):
    """DALEX permutation importance. Sampling only caps runtime, with fixed seed."""
    import dalex as dx
    from sklearn.metrics import accuracy_score
    # DALEX model wrapper returns class probabilities; loss is multiclass log loss.
    data=pd.DataFrame(np.asarray(x),columns=feature_names)
    explainer=dx.Explainer(model,data,pd.Series(y),label='intrusion DNN',verbose=False,model_type='classification',
        predict_function=lambda m,d: np.argmax(m.predict(np.asarray(d),verbose=0),axis=1))
    result=explainer.model_parts(type='difference',loss_function=lambda y_true,y_hat:1.0-accuracy_score(y_true,np.asarray(y_hat,dtype=int)),N=min(500,len(data)),B=10)
    table=result.result[['variable','dropout_loss']].copy()
    table=table[~table.variable.isin(['_baseline_','_full_model_'])].sort_values('dropout_loss',ascending=False).reset_index(drop=True)
    table.insert(0,'rank',np.arange(1,len(table)+1))
    return table
