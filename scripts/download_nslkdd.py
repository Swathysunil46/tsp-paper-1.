"""Fetch the exact 20% NSL-KDD train split and KDDTest+ via nidsdata."""
from pathlib import Path
import sys
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'data'/'raw'
ATTACKS={**dict.fromkeys('back land neptune pod smurf teardrop apache2 udpstorm processtable worm'.split(),'DoS'),
 **dict.fromkeys('satan ipsweep nmap portsweep mscan saint'.split(),'Probe'),
 **dict.fromkeys('guess_passwd ftp_write imap phf multihop warezmaster warezclient spy xlock xsnoop snmpguess snmpgetattack httptunnel sendmail named'.split(),'R2L'),
 **dict.fromkeys('buffer_overflow loadmodule rootkit perl sqlattack xterm ps'.split(),'U2R')}
EXPECTED={'Normal':13449,'DoS':9234,'Probe':2289,'R2L':209,'U2R':11}
def _normalize(df):
    if not isinstance(df,pd.DataFrame): df=pd.DataFrame(df)
    df=df.copy()
    while df.shape[1]>43 and str(df.columns[0]).lower().startswith(('unnamed','index')): df=df.iloc[:,1:]
    if df.shape[1]!=43: raise ValueError(f'Expected original NSL-KDD 43 columns, got {df.shape[1]}')
    # Re-emit raw comma separated rows without DataFrame headers or indexes.
    return df
def _verify(train,test):
    labels=train.iloc[:,41].astype(str).str.strip().str.rstrip('.').str.lower()
    classes=labels.map(lambda v:'Normal' if v=='normal' else ATTACKS.get(v,'UNKNOWN'))
    if (classes=='UNKNOWN').any(): raise ValueError(f'Unmapped attack names: {sorted(labels[classes=="UNKNOWN"].unique())}')
    counts=classes.value_counts().to_dict()
    if counts!=EXPECTED or len(train)!=25192: raise ValueError(f'Wrong KDDTrain+_20Percent split: {counts}; expected {EXPECTED} and 25,192 rows')
    if len(test)!=22544: raise ValueError(f'KDDTest+ must contain 22,544 rows, found {len(test)}')
def _zenodo_fallback():
    import requests
    api=requests.get('https://zenodo.org/api/records/17424143',timeout=30); api.raise_for_status()
    files=api.json().get('files',[])
    by_name={item['key']:item for item in files}
    exact='KDDTrain+_20Percent.txt'
    if exact not in by_name:
        present=', '.join(sorted(by_name)) or '(none found)'
        raise FileNotFoundError(f'Zenodo record 17424143 contains {present}, but not {exact}. It only has the full training file; refusing to substitute it.')
    train_item=by_name[exact]; test_item=by_name.get('KDDTest+.txt')
    if test_item is None: raise FileNotFoundError('Zenodo record does not provide KDDTest+.txt')
    train=pd.read_csv(train_item['links']['self'],header=None); test=pd.read_csv(test_item['links']['self'],header=None)
    return _normalize(train),_normalize(test)
def main():
    OUT.mkdir(parents=True,exist_ok=True)
    try:
        from nidsdata import load_naslkdd_data
        try: train=_normalize(load_naslkdd_data(3)); test=_normalize(load_naslkdd_data(0))
        except Exception as download_error:
            print(f'nidsdata download failed ({download_error}); checking the specified Zenodo fallback.',file=sys.stderr)
            try: train,test=_zenodo_fallback()
            except Exception as fallback_error:
                print(f'NSL-KDD fallback unavailable: {fallback_error}',file=sys.stderr)
                print('No full KDDTrain+ file will be substituted for KDDTrain+_20Percent.',file=sys.stderr)
                raise SystemExit(1)
        _verify(train,test)
        train.to_csv(OUT/'KDDTrain+_20Percent.txt',header=False,index=False)
        test.to_csv(OUT/'KDDTest+.txt',header=False,index=False)
        print('Verified and saved the exact 20% train split and test split.')
    except SystemExit: raise
    except Exception as e:
        print(f'NSL-KDD verification stopped: {e}',file=sys.stderr)
        print('No full KDDTrain+ file will be substituted for KDDTrain+_20Percent.',file=sys.stderr)
        raise SystemExit(1)
if __name__=='__main__': main()
