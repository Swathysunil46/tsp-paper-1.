from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
def metric_bars(values,path):
    names=list(values); metrics=['OA','WeightedF1','MacroF1']; x=np.arange(len(names)); w=.24
    fig,ax=plt.subplots(figsize=(9,5))
    for j,m in enumerate(metrics):
        b=ax.bar(x+(j-1)*w,[values[n][m] for n in names],w,label=m)
        ax.bar_label(b,fmt='%.2f',fontsize=8)
    ax.set_xticks(x,names); ax.set_ylim(0,1); ax.legend(); fig.tight_layout(); fig.savefig(path,dpi=160); plt.close(fig)
def pca_grid(projected,path):
    fig,axes=plt.subplots(2,3,figsize=(14,8))
    for row,ds in enumerate(('nslkdd','cicids17')):
        data=projected.get(ds)
        for col,kind in enumerate(('CF','FGSM','PGD')):
            ax=axes[row,col]
            if data:
                _,z,synth,_=data; ax.hexbin(z[:,0],z[:,1],gridsize=40,mincnt=1,cmap='viridis'); q=synth.get(kind)
                if q is not None: ax.scatter(q[:,0],q[:,1],s=2,alpha=.3)
            ax.set_title(f'{ds}: Original vs {kind}'); ax.set_xlabel('PC1'); ax.set_ylabel('PC2')
    fig.tight_layout(); fig.savefig(path,dpi=160); plt.close(fig)

def importance_heatmap(tables,path):
    top_tables={name:t.sort_values('rank').head(20) for name,t in tables.items()}
    features=sorted(set().union(*(set(t.variable) for t in top_tables.values())))
    models=list(top_tables); rank=pd.DataFrame(index=features,columns=models,dtype=float)
    for name,t in top_tables.items():
        for row in t.itertuples(): rank.loc[row.variable,name]=row.rank
    fig,ax=plt.subplots(figsize=(9,max(5,len(features)*.23)))
    cmap=plt.get_cmap('viridis_r').copy(); cmap.set_bad('#111111')
    matrix=rank.to_numpy(dtype=float); im=ax.imshow(matrix,aspect='auto',cmap=cmap,vmin=1,vmax=20)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            if np.isfinite(matrix[i,j]): ax.text(j,i,f'{int(matrix[i,j])}',ha='center',va='center',fontsize=6,color='white' if matrix[i,j]>10 else 'black')
    ax.set_yticks(np.arange(len(features)),features,fontsize=7); ax.set_xticks(np.arange(len(models)),models)
    ax.set_title('DALEX global permutation importance ranks'); fig.colorbar(im,ax=ax,label='Rank (1 = most important)')
    fig.tight_layout(); fig.savefig(path,dpi=160); plt.close(fig)
