"""Fixed course driver. Run with no arguments for the public development check."""
from pathlib import Path
import sys
import pandas as pd
import numpy as np
import solution

def replay(train, cases, naive=False):
    model = None if naive else solution.fit(train.copy())
    results=[]
    for cid, h, f in cases:
        pred = h.power_mw.to_numpy()[-96:] if naive else solution.predict(model,h.copy(),f.copy())
        pred = np.asarray(pred,dtype=float)
        if pred.shape != (96,) or not np.isfinite(pred).all():
            raise ValueError('Expected exactly 96 finite values')
        results.append(pd.DataFrame(dict(case_id=cid,time=f.time.to_numpy(),prediction_mw=pred)))
    return pd.concat(results,ignore_index=True)

def load(path):
    return pd.read_csv(path,parse_dates=['time'])

def main():
    train = load('train.csv')
    cases=[]
    if len(sys.argv)==1:
        cutoff=train.time.min()+pd.Timedelta(days=365-32)
        labels=[]
        for site,d in train[train.time>=cutoff].groupby('site'):
            for i in range(4):
                c = d.iloc[i*768:(i+1)*768]
                cid=f'{site}{i+1:02d}'
                cases.append((cid,c.iloc[:-96],c.iloc[-96:,:5]))
                labels.append(c.iloc[-96:])
        truth = pd.concat(labels,ignore_index=True)
        for naive in (True,False):
            p=replay(train[train.time<cutoff],cases,naive)
            loss=((p.prediction_mw-truth.power_mw).abs()/truth.capacity_mw).mean()*100
            print('SeasonalNaive' if naive else 'solution', 'validation nMAE = %.4f%%'%loss)
    else:
        folder=Path(sys.argv[1])
        h,f=load(folder/'history.csv'),load(folder/'forecast.csv')
        for cid,fc in f.groupby('case_id'):
            cases.append((cid,h[h.case_id==cid].drop(columns='case_id'),fc.drop(columns='case_id')))
        replay(train,cases,'--naive' in sys.argv[3:]).to_csv(sys.argv[2],index=False)
if __name__=='__main__':
    main()
