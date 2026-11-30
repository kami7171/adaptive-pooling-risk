"""Refit the two fixed conditional calibration laws in Appendix AA."""
import argparse, csv, hashlib, io, json, os, sys, zipfile
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
ROOT=Path(__file__).resolve().parent
def worker(rep):
    sys.path.insert(0,str(ROOT/'code/rv'))
    from calibration_fit import worker as frozen_worker
    return frozen_worker(rep)
def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--volare',type=Path,required=True);ap.add_argument('--vix',type=Path,required=True)
    ap.add_argument('--scope',choices=['one-per-law','all'],required=True);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--workers',type=int,default=2)
    a=ap.parse_args();dest=a.out.resolve();dest.mkdir(parents=True,exist_ok=False)
    protocol=json.loads((ROOT/'saved/calibration/protocol.json').read_text())
    stocks=protocol['receivers'];ss=set(stocks);lookup={}
    low,high='2018-01-02','2020-01-02'
    with zipfile.ZipFile(a.volare) as z:
        n,=[n for n in z.namelist() if Path(n).name.startswith('realized_variance_stocks_') and n.endswith('.csv')]
        with z.open(n) as f:
            for r in csv.DictReader(io.TextIOWrapper(f,encoding='utf-8-sig')):
                k=r['symbol'],r['date']
                if k[0] in ss and low <= k[1] <= high:
                    if k in lookup:raise ValueError(k)
                    lookup[k]=float(r['rv1'])
    from datetime import datetime
    with a.vix.open(encoding='utf-8-sig',newline='') as f:
        vi={datetime.strptime(r['DATE'],'%m/%d/%Y').date().isoformat():float(r['CLOSE']) for r in csv.DictReader(f)}
    dates=sorted(d for s,d in lookup if s==stocks[0])
    if len(dates)!=504 or dates[0]!=low or dates[-1]!=high or len(lookup)!=504*len(stocks):
        raise ValueError('Stock coverage differs from the frozen 504-date calibration.')
    raw=np.array([[lookup[s,d] for d in dates] for s in stocks])
    vix_variance=(np.array([vi[d] for d in dates])/100.)**2
    sc=np.r_[raw.mean(axis=1),vix_variance.mean()]
    y=raw/sc[:6,None]
    src=(vix_variance/sc[6])[:-1]
    os.environ['GAPD_CAL_OUT']=str(dest)
    sys.path.insert(0,str(ROOT/'code/rv'))
    from calibration_endpoints import fit_endpoints
    Q,U=fit_endpoints(y,src,stocks,dest)
    arrays=dict(source=src,observed_initial_y=y[:,0],reference_scales=sc,dates=np.array(dates),receivers=np.array(stocks),T=412,n0=91,observed_q=Q,observed_U=U)
    for law,alpha in [('anchor',0.),('half_unpool',.5)]:
        pars=((1-alpha)*Q+alpha*U)[:,[0,1,3]]
        lam=np.empty((6,len(src)))
        for i,(b,g,d) in enumerate(pars):
            h=1.
            for t,ft in enumerate(src):
                h=1-b-g-d+b*h+g*y[i,t]+d*ft
                lam[i,t]=h
        innovation=y[:,92:]/lam[:,91:]
        means=innovation.mean(axis=1);pool=(innovation/means[:,None]).T.copy()
        arrays[law+'_pool']=pool;arrays[law+'_raw_innovation_means']=means;arrays[law+'_eta']=np.column_stack([pars[:,:2],np.log(pool).mean(axis=0),pars[:,2]])
    gold=json.loads((ROOT/'checks/cal_input_hashes.json').read_text())
    bad=[k for k in gold if hashlib.sha256(np.ascontiguousarray(arrays[k]).tobytes()).hexdigest()!=gold[k]]
    if bad:raise ValueError('Frozen calibration inputs differ: '+str(bad))
    print('Verified provider-path, six starting values, fitted endpoints and both 412-row innovation supports.',flush=True)
    np.savez_compressed(dest/'calibration_inputs.npz',**arrays)
    checks=[]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for outcomes in pool.map(worker,range(1 if a.scope=='one-per-law' else 128)):
            for result in outcomes:
                law=result['configuration'];rep=result['replication']
                checks.append(dict(rep=rep,law=law,status=result['status'],has_output=result['has_output'],admitted=result['admitted']))
                (dest/'verification.json').write_text(json.dumps(checks,indent=2))
    if not all(v['has_output'] for v in checks):raise RuntimeError('Incomplete grid. All panel statuses are retained in verification.json.')
    from calibration_tables import tables
    tables(dest,arrays,checks)
    print(json.dumps({'checked':len(checks),'admitted':sum(v['admitted'] for v in checks)}))
if __name__=='__main__':main()
