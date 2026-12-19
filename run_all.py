from pathlib import Path
import argparse
from src.data_nslkdd import load_nslkdd
from src.data_cicids17 import load_cicids17
from config import ROOT

def main():
    parser=argparse.ArgumentParser(description='Run the IDS augmentation reproduction')
    parser.add_argument('--dataset',choices=['all','nslkdd','cicids17'],default='all')
    parser.add_argument('--force',action='store_true',help='Recompute completed dataset outputs')
    parser.add_argument('--regenerate-cf',action='store_true',help='Regenerate CFs and CF-Aug outputs while reusing baseline and AT artifacts')
    args=parser.parse_args()
    raw=ROOT/'data'/'raw'
    nsltr=raw/'KDDTrain+_20Percent.txt'; nslte=raw/'KDDTest+.txt'
    cic=sorted(set(raw.glob('cicids17/**/*.csv')) | set(raw.glob('cicids17/*.csv')))
    missing=[]
    if args.dataset in ('all','nslkdd') and (not nsltr.exists() or not nslte.exists()):
        raise SystemExit('NSL-KDD files missing. Run `python scripts/download_nslkdd.py` (network required) or place KDDTrain+_20Percent.txt and KDDTest+.txt in data/raw/. The full KDDTrain+ file is not a substitute.')
    if args.dataset=='cicids17' and not cic:
        raise SystemExit('Refined WTMC CICIDS2017 CSV files missing. Download the regenerated 72-feature CSV files from https://downloads.distrinet-research.be/WTMC2021 and place them in data/raw/cicids17/. Do not substitute the original uncleaned CSVs.')
    from src.pipeline import run_dataset
    results={}
    if args.dataset in ('all','nslkdd'):
        results['nslkdd']=run_dataset('nslkdd',lambda:load_nslkdd(nsltr,nslte),force=args.force,regenerate_cf=args.regenerate_cf)
    if args.dataset in ('all','cicids17'):
        if not cic:
            print('CICIDS17 not evaluated yet: refined WTMC CSVs are absent. Download them from https://downloads.distrinet-research.be/WTMC2021 and place them in data/raw/cicids17/.')
        else:
            results['cicids17']=run_dataset('cicids17',lambda:load_cicids17(cic),force=args.force)
    print('Completed. Measured results are in artifacts/.')
if __name__=='__main__': main()
