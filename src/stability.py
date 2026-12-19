import pandas as pd
from scipy.stats import spearmanr
def stability(tables,baseline='Baseline',top_k=10):
    base=tables[baseline].set_index('variable').drop(columns=['rank'],errors='ignore')['dropout_loss']
    rows=[]; base_top=set(tables[baseline].sort_values('rank').head(top_k).variable)
    for name,table in tables.items():
        vec=table.set_index('variable').drop(columns=['rank'],errors='ignore')['dropout_loss'].reindex(base.index).fillna(0)
        rho=float(spearmanr(base,vec).statistic) if len(base)>1 else float('nan')
        top=set(table.sort_values('rank').head(top_k).variable)
        rows.append({'model':name,'spearman_vs_baseline':rho,'top_k':top_k,'top_k_overlap':len(base_top&top),'top_k_jaccard':len(base_top&top)/max(1,len(base_top|top))})
    return pd.DataFrame(rows)
