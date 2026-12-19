from pathlib import Path
import json
import hashlib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from config import DATASETS,MODEL_NAMES,ATTACK_EPS,PGD_STEP_SIZE,PGD_MAX_ITER
from src.report import TARGETS

ROOT=Path(__file__).resolve().parents[1]
PAGES=['Overview / Pipeline','Datasets','Training Data Augmentation','Performance Results','Geometry (PCA)','Explainability (DALEX)','Live Detection Demo','Reproduction Report']
st.set_page_config(page_title='Hardening to Understanding',layout='wide')
st.title('From Hardening to Understanding')
st.caption('Adversarial training vs. counterfactual augmentation for explainable cyber-threat detection')
page=st.sidebar.radio('Page',PAGES)
ds=st.sidebar.selectbox('Dataset',['nslkdd','cicids17'])
folder=ROOT/'artifacts'/ds

def message(file):
    st.info(f"Artifact missing: `artifacts/{ds}/{file}`. Add the dataset files and run `python run_all.py --dataset {ds}`.")
def read_json(path): return json.loads(path.read_text()) if path.exists() else None

@st.cache_resource
def load_demo_models(dataset_name):
    import tensorflow as tf
    dataset_folder=ROOT/'artifacts'/dataset_name
    model_keys=('baseline','fgsm','pgd','cf_aug')
    return {name:tf.keras.models.load_model(dataset_folder/f'{key}.keras')
            for name,key in zip(MODEL_NAMES,model_keys)}

if page=='Overview / Pipeline':
    st.subheader('Paper workflow')
    st.write('The paper compares a baseline detector, two adversarially trained detectors, and a counterfactual augmented detector. Global explanations compare their feature reliance.')
    st.graphviz_chart('digraph { T [label="Training data T"]; T -> Mtheta [label="train baseline"]; Mtheta -> FGSM; Mtheta -> PGD; FGSM -> TAF; PGD -> TAP; T -> TAF; T -> TAP; Mtheta -> CF [label="feasible flips"]; T -> TC; CF -> TC; TC -> MCF [label="train CF-Aug"]; TAF -> DALEX; TAP -> DALEX; MCF -> DALEX; Mtheta -> DALEX }')
    st.markdown('**Algorithm 1:** train baseline → generate FGSM, PGD, and constrained prediction-flipping counterfactuals → train augmented models with original labels → compare DALEX permutation importance.')
elif page=='Datasets':
    st.subheader('Dataset design')
    d=DATASETS[ds]
    st.dataframe(pd.DataFrame([{'Dataset':ds,'Training rows':d['train_size'],'Test rows':d['test_size'],'Source features':d['features'],'Classes':len(d['classes'])}]),hide_index=True)
    counts=d['train_counts']; dist=pd.DataFrame({'Class':d['classes'],'Baseline train count':counts})
    st.plotly_chart(px.bar(dist,x='Class',y='Baseline train count',log_y=st.toggle('Log count scale',False)),use_container_width=True)
    st.caption('NSL-KDD retains the 20% training file and the distinct KDDTest+ distribution, including unseen attack subtypes. CICIDS17 uses the refined Engelen WTMC release, selected into disjoint stratified subsets.')
    st.dataframe(dist,hide_index=True)
elif page=='Training Data Augmentation':
    st.subheader('Training-set sizes')
    path=folder/'augmentation_counts.csv'
    if path.exists():
        table=pd.read_csv(path); st.dataframe(table.pivot(index='class',columns='model',values='count').fillna(0),use_container_width=True)
        st.plotly_chart(px.bar(table,x='class',y='count',color='model',barmode='group'),use_container_width=True)
        paper=TARGETS[ds]; target_rows=[]
        for model,counts in [('Baseline',paper['baseline_counts']),('AT-FGSM',[2*n for n in paper['baseline_counts']]),('AT-PGD',[2*n for n in paper['baseline_counts']]),('CF-Aug',paper['cf_counts'])]:
            for cls,count in zip(paper['classes'],counts):
                found=table[(table.model==model)&(table['class']==cls)]
                ours=int(found.iloc[0]['count']) if len(found) else None
                target_rows.append({'Model':model,'Class':cls,'Measured':ours,'Paper target':count,'Difference':None if ours is None else ours-count})
        st.write('Measured vs. Table 4 targets'); st.dataframe(pd.DataFrame(target_rows),hide_index=True)
        if ds=='cicids17': st.caption('The paper’s per-class CF-Aug target counts sum to 147,323; its printed total says 147,296.')
    else: message('augmentation_counts.csv')
elif page=='Performance Results':
    st.subheader('Held-out test performance')
    results=read_json(folder/'metrics.json')
    if results:
        paper=TARGETS[ds]
        rows=[]
        for model in MODEL_NAMES:
            if model not in results: continue
            for metric,targets in paper['metrics'].items():
                ours=results[model][metric]; expected=targets[MODEL_NAMES.index(model)]
                rows.append({'Model':model,'Metric':metric,'Ours':ours,'Paper':expected,'Difference':ours-expected})
        st.dataframe(pd.DataFrame(rows),hide_index=True,use_container_width=True)
        if (folder/'fig2_metrics.png').exists(): st.image(str(folder/'fig2_metrics.png'))
        model=st.selectbox('Confusion matrix model',list(results))
        st.dataframe(pd.DataFrame(results[model]['confusion_matrix'],index=DATASETS[ds]['classes'],columns=DATASETS[ds]['classes']),use_container_width=True)
        cls=st.selectbox('Per-class F1 class',DATASETS[ds]['classes']); ci=DATASETS[ds]['classes'].index(cls)
        st.dataframe(pd.DataFrame([{'Model':m,'Measured F1':v.get('per_class_f1',{}).get(cls),'Paper F1':paper['f1'][ci][MODEL_NAMES.index(m)],'Difference':v.get('per_class_f1',{}).get(cls)-paper['f1'][ci][MODEL_NAMES.index(m)]} for m,v in results.items()]),hide_index=True)
    else: message('metrics.json')
elif page=='Geometry (PCA)':
    st.subheader('PCA perturbation geometry')
    pca_file=folder/'pca.npz'; d=read_json(folder/'pca_displacement.json')
    if pca_file.exists() and d is not None:
        data=np.load(pca_file); original=data['original']; variant=st.selectbox('Synthetic sample type',['CF','FGSM','PGD']); synth=data[variant]
        fig=go.Figure(); fig.add_trace(go.Histogram2dContour(x=original[:,0],y=original[:,1],colorscale='Viridis',contours={'coloring':'heatmap'},name='Original density'))
        fig.add_trace(go.Scattergl(x=synth[:,0],y=synth[:,1],mode='markers',marker={'size':4,'opacity':.45,'color':'#e63946'},name=variant))
        fig.update_layout(xaxis_title='PC1',yaxis_title='PC2'); st.plotly_chart(fig,use_container_width=True)
        st.dataframe(pd.DataFrame([{'Perturbation':k,'Mean PCA displacement':v} for k,v in d.items()]),hide_index=True)
        st.write('Ordering `d_CF < d_FGSM < d_PGD`:',d.get('CF',np.inf)<d.get('FGSM',-np.inf)<d.get('PGD',-np.inf))
    else: message('pca.npz')
elif page=='Explainability (DALEX)':
    st.subheader('Global permutation importance')
    paths=list(folder.glob('importance_*.csv'))
    if paths:
        tables={p.stem.removeprefix('importance_').replace('_','-'):pd.read_csv(p) for p in paths}
        model=st.selectbox('Model',list(tables)); t=tables[model].head(20)
        st.plotly_chart(px.bar(t.sort_values('rank',ascending=True),x='dropout_loss',y='variable',orientation='h',title=f'{model}: top features'),use_container_width=True)
        st.dataframe(t,hide_index=True)
        heat=folder/'fig4_importance.png'
        if heat.exists(): st.image(str(heat))
        stability=folder/'importance_stability.csv'
        if stability.exists(): st.dataframe(pd.read_csv(stability),hide_index=True)
        st.caption('Permutation importance is the loss increase when one feature is shuffled; higher rank means larger measured impact.')
    else: message('importance_*.csv')
elif page=='Live Detection Demo':
    st.subheader('Compare detector predictions')
    model_paths={n:folder/f'{k}.keras' for n,k in zip(MODEL_NAMES,['baseline','fgsm','pgd','cf_aug'])}
    missing=[str(p.name) for p in model_paths.values() if not p.exists()]
    sample_path=folder/'test_samples.npz'; feature_path=folder/'features.json'; constraints_path=folder/'feature_constraints.json'
    if missing or not sample_path.exists() or not feature_path.exists():
        message('four saved models and test_samples.npz'); st.caption('Missing models: '+', '.join(missing) if missing else '');
    else:
        from src.counterfactuals import Feasibility,generate_counterfactual
        from src.attacks import generate as attack_generate
        names=json.loads(feature_path.read_text()); saved=np.load(sample_path); samples=saved['X']; labels=saved['y']
        upload=st.file_uploader('Optional one-row CSV (already encoded and scaled)',type=['csv'])
        idx=st.number_input('Test sample index',0,max(0,len(samples)-1),0)
        row=samples[int(idx)].copy(); true_label=int(labels[int(idx)])
        sample_id=f'test-{int(idx)}'
        if upload is not None:
            candidate=pd.read_csv(upload).select_dtypes(include=[np.number]).to_numpy(dtype='float32')
            if candidate.shape!=(1,len(names)):
                st.error(f'CSV must contain one numeric row with exactly {len(names)} features.')
                st.stop()
            row=np.clip(candidate[0],0,1)
            true_label=None
            sample_id='upload-'+hashlib.sha256(upload.getvalue()).hexdigest()[:12]
        with st.expander('Edit first 10 normalized features'):
            for i,name in enumerate(names[:10]): row[i]=st.slider(name,0.0,1.0,float(row[i]),key=f'feature_{sample_id}_{i}')
        models=load_demo_models(ds)
        class_names=DATASETS[ds]['classes']
        st.markdown(f"**True class: {class_names[true_label] if true_label is not None else 'unknown (uploaded row)'}**")
        cols=st.columns(4); predictions={}
        for col,(name,model) in zip(cols,models.items()):
            prob=model.predict(row[None],verbose=0)[0]; pred=int(np.argmax(prob)); predictions[name]=(pred,prob)
            col.metric(name,DATASETS[ds]['classes'][pred],f'{float(prob[pred]):.3f}')
        st.dataframe(pd.DataFrame([{'Model':n,'Predicted class':class_names[p],
            'Probabilities':json.dumps({class_names[i]:round(float(v),4) for i,v in enumerate(prob)})}
            for n,(p,prob) in predictions.items()]),hide_index=True)
        probability_rows=[{'model':n,'predicted':class_names[p],
            **{class_names[i]:float(v) for i,v in enumerate(prob)}} for n,(p,prob) in predictions.items()]
        st.download_button('Download probabilities CSV',pd.DataFrame(probability_rows).to_csv(index=False),file_name='predictions.csv')
        left,right=st.columns(2)
        with left:
            selected=st.selectbox('Model for counterfactual',list(models));
            if st.button('Generate counterfactual'):
                if not constraints_path.exists(): st.warning('Feature feasibility metadata is missing. Run the full pipeline first.')
                else:
                    c=json.loads(constraints_path.read_text()); f=Feasibility(binary=tuple(c['binary']),integer_transforms=tuple(tuple(v) for v in c['integer_transforms']),onehot_groups=tuple(tuple(g) for g in c['onehot_groups']),immutable=tuple(c['immutable']),tau=c['tau'])
                    demo_cf_iterations=100; demo_cf_step_size=.01; demo_cf_restarts=1
                    cf=generate_counterfactual(models[selected],row,f,iterations=demo_cf_iterations,
                        step_size=demo_cf_step_size,seed=42,restart=0)
                    if cf is None:
                        st.warning('No feasible prediction-flipping candidate found. Settings used: '
                            f'iterations={demo_cf_iterations}, step size={demo_cf_step_size}, '
                            f'restarts={demo_cf_restarts}, tau={f.tau}.')
                        st.caption('The demo uses single-candidate defaults, not cf_search_settings.json.')
                    else:
                        changed=np.flatnonzero(np.abs(cf-row)>1e-7); old=int(np.argmax(models[selected].predict(row[None],verbose=0)[0])); new=int(np.argmax(models[selected].predict(cf[None],verbose=0)[0]))
                        st.write({'original_prediction':class_names[old],'counterfactual_prediction':class_names[new],'L1_distance':float(np.abs(cf-row).sum()),'feasible':f.valid(cf,row)})
                        st.dataframe(pd.DataFrame({'feature':[names[i] for i in changed],'original':row[changed],'counterfactual':cf[changed]}),hide_index=True)
        with right:
            kind=st.selectbox('Attack',['FGSM','PGD']); eps=st.slider('Epsilon',.001,.05,ATTACK_EPS,.001)
            st.caption('Attacks are generated against the Baseline model only; other models are evaluated on the same perturbed row (transfer attack).')
            if st.button('Attack it'):
                source_pred=int(np.argmax(models['Baseline'].predict(row[None],verbose=0)[0])); y=np.array([true_label if upload is None else source_pred])
                adversarial=attack_generate(models['Baseline'],row[None],y,kind,eps=eps,step_size=PGD_STEP_SIZE,max_iter=PGD_MAX_ITER)[0]
                outcomes=[]
                for name,model in models.items():
                    post_prob=model.predict(adversarial[None],verbose=0)[0]
                    pred=int(np.argmax(post_prob)); original_pred=predictions[name][0]
                    flipped=pred!=original_pred
                    if true_label is None:
                        correct_before='n/a'; correct_after='n/a'; outcome='n/a'
                    else:
                        before_correct=original_pred==true_label; after_correct=pred==true_label
                        correct_before='Yes' if before_correct else 'No'
                        correct_after='Yes' if after_correct else 'No'
                        if before_correct and not after_correct: outcome='Attack succeeded'
                        elif before_correct and after_correct and not flipped: outcome='Held'
                        elif not before_correct and after_correct: outcome='Corrected'
                        else: outcome='Still wrong'
                    outcomes.append({'Model':name,'Prediction after attack':class_names[pred],
                        'Flipped from its original':flipped,
                        'Original prediction':class_names[original_pred],
                        'Correct before?':correct_before,'Correct after?':correct_after,
                        'Outcome':outcome,'Post-attack confidence':f'{float(post_prob[pred]):.3f}'})
                st.dataframe(pd.DataFrame(outcomes),hide_index=True)
                st.caption("Flipped compares to each model's own original prediction, not to the true label.")
elif page=='Reproduction Report':
    report=ROOT/'docs'/'REPRODUCTION_REPORT.md'
    if report.exists(): st.markdown(report.read_text(encoding='utf-8'))
    else: st.info('The report is generated after a dataset run.')
    if (folder/'metrics.json').exists(): st.download_button('Download measured metrics', (folder/'metrics.json').read_bytes(),file_name=f'{ds}_metrics.json')
