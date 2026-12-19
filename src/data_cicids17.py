from pathlib import Path
import pandas as pd, numpy as np
LABELS=['Normal','DoS Hulk','PortScan','DDoS','DoS GoldenEye','FTP-Patator','SSH-Patator','DoS Slowloris','DoS Slowhttptest']
CIC_TRAIN_COUNTS=[79288,7582,7609,4551,362,191,143,191,83]
def load_cicids17(paths, label_col='Label', seed=42):
    """Read cleaned WTMC CSVs; sample disjoint stratified 100k train/test rows."""
    frames=[pd.read_csv(p,low_memory=False) for p in paths]
    df=pd.concat(frames,ignore_index=True); df.columns=[str(c).strip() for c in df.columns]
    label_col=next(c for c in df.columns if c.lower()==label_col.lower())
    aliases={'BENIGN':'Normal','Portscan':'PortScan','DoS SlowHttpTest':'DoS Slowhttptest','DoS Slowhttptest':'DoS Slowhttptest','DoS slowloris':'DoS Slowloris'}
    lookup={k.casefold():v for k,v in aliases.items()}
    lookup.update({k.casefold():k for k in LABELS})
    df[label_col]=df[label_col].astype(str).str.strip().map(lambda value:lookup.get(value.casefold(),value))
    df=df[df[label_col].isin(LABELS)].copy()
    X=df.drop(columns=label_col).select_dtypes(include=[np.number]).replace([np.inf,-np.inf],np.nan).astype('float32')
    # Exact paper train quotas, then proportional disjoint test quotas from leftovers.
    rng=np.random.RandomState(seed); train=[]; pools=[]
    labels=df[label_col].to_numpy()
    for label,needed in zip(LABELS,CIC_TRAIN_COUNTS):
        ids=np.flatnonzero(labels==label); rng.shuffle(ids)
        if len(ids)<needed: raise ValueError(f'{label}: {len(ids)} rows available, {needed} required for paper train counts')
        train.extend(ids[:needed]); pools.append(ids[needed:])
    remaining=np.array([len(p) for p in pools],dtype=float)
    if remaining.sum()<100000: raise ValueError('Not enough remaining rows for disjoint 100,000-row CICIDS17 test subset')
    raw=100000*remaining/remaining.sum(); test_quota=np.floor(raw).astype(int)
    for i in np.argsort(-(raw-test_quota))[:100000-int(test_quota.sum())]: test_quota[i]+=1
    test=[]
    for pool,n in zip(pools,test_quota): test.extend(pool[:n])
    # Constant and exact-duplicate feature removal is fitted on train only.
    train_features=X.iloc[train]
    keep=train_features.nunique(dropna=False)>1
    nonconstant=train_features.loc[:,keep]
    duplicate=nonconstant.T.duplicated()
    unique=~duplicate
    keep_columns=list(nonconstant.columns[unique])
    # Numeric source/destination port identifiers are the two remaining high-cardinality
    # transport identifiers and are excluded to match the paper's 72-column matrix.
    for identifier in ('Src Port','Dst Port'):
        if identifier in keep_columns: keep_columns.remove(identifier)
    X=X.loc[:,keep_columns]
    if X.shape[1]!=72:
        raise ValueError(f'Expected 72 cleaned features after train-only constant/duplicate removal, found {X.shape[1]} from {len(keep)} nonconstant numeric columns; exact paper exclusions are unspecified, refusing to drop arbitrary columns.')
    mapping={v:i for i,v in enumerate(LABELS)}
    excluded=[c for c in ('Src Port','Dst Port') if c in nonconstant.columns]
    metadata={'constant_features':train_features.columns[~keep].tolist(),
              'duplicate_features':nonconstant.columns[duplicate].tolist(),
              'excluded_port_identifiers':excluded,'seed':seed,
              'train_quota_per_class':dict(zip(LABELS,CIC_TRAIN_COUNTS)),
              'test_quota_per_class':dict(zip(LABELS,test_quota.astype(int).tolist()))}
    return X.iloc[train].reset_index(drop=True),df.iloc[train][label_col].map(mapping).to_numpy(),X.iloc[test].reset_index(drop=True),df.iloc[test][label_col].map(mapping).to_numpy(),list(X.columns),metadata
