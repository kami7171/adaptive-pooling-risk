"""Fit the published six-receiver RV experiment from licensed provider files."""
import argparse, csv, datetime, hashlib, io, json, os, shutil, subprocess, sys, zipfile
from pathlib import Path
import numpy as np
pkg=Path(__file__).resolve().parent
def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--volare',type=Path,required=True);p.add_argument('--vix',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--scope',choices=['prepare','first-month','all'],required=True)
    p.add_argument('--reference-fits',type=Path,help='Optional authorized monthly parameter ledger for regression checks')
    a=p.parse_args();out=a.out.resolve();out.mkdir(parents=True,exist_ok=False)
    spec=json.loads((pkg/'saved/rv/protocol.json').read_text());tickers=spec['receivers']
    low,high=spec['formation'][0],spec['evaluation'][1]; series={s:{} for s in tickers}
    with zipfile.ZipFile(a.volare) as archive:
        name,=[n for n in archive.namelist() if Path(n).name.startswith('realized_variance_stocks_') and n.endswith('.csv')]
        with archive.open(name) as stream:
            for row in csv.DictReader(io.TextIOWrapper(stream,encoding='utf-8-sig')):
                s,d=row['symbol'],row['date']
                if s in series and low<=d<=high:
                    if d in series[s]:raise ValueError((s,d))
                    series[s][d]=float(row['rv1'])
    dates=sorted(series[tickers[0]]);nf=sum(d<=spec['formation'][1] for d in dates)
    if len(dates)!=503 or nf!=251 or any(set(v)!=set(dates) for v in series.values()):raise ValueError('Stock dates do not match design')
    vix={}
    with a.vix.open(encoding='utf-8-sig',newline='') as stream:
        for row in csv.DictReader(stream):
            d=datetime.datetime.strptime(row['DATE'],'%m/%d/%Y').date().isoformat()
            if low<=d<=high:
                if d in vix:raise ValueError(d)
                vix[d]=float(row['CLOSE'])
    raw=np.array([[series[s][d] for d in dates] for s in tickers])
    fs=np.array([(vix[d]/100.)**2 for d in dates])
    scales=raw[:,:nf].mean(axis=1);scale=fs[:nf].mean();y=raw/scales[:,None];f=fs/scale
    arrays=dict(dates=np.array(dates),symbols=np.array(tickers),raw_rv1=raw,y=y,f=f,raw_source=fs,scales=scales,source_scale=scale,formation_n=nf)
    gold=json.loads((pkg/'checks/rv_input_hashes.json').read_text())
    mismatch=[k for k in gold if digest(arrays[k])!=gold[k]]
    if mismatch:raise ValueError('Different vintage or transform: '+str(mismatch))
    np.savez_compressed(out/'data.npz',**arrays)
    shutil.copyfile(pkg/'saved/rv/protocol.json',out/'protocol.json')
    shutil.copyfile(pkg/'saved/rv/calendar.csv',out/'calendar.csv')
    code=pkg/'code/rv';os.environ['GAPD_RV_OUT']=str(out);sys.path.insert(0,str(code))
    from common import csvwrite,sha
    csvwrite(out/'scales.csv',[dict(symbol=s,formation_start=dates[0],formation_end=dates[nf-1],days=nf,rv1_scale=scales[i],source_scale=scale) for i,s in enumerate(tickers)])
    for m in spec['calendar']:
        start=m['start_index'];end=m['first_target_index'];assert dates[start]==m['train_start'] and dates[end-1]==m['train_end'] and end-start==251
        dest=out/'months'/m['month'];dest.mkdir(parents=True)
        np.savez_compressed(dest/'training_inputs.npz',y=y[:,start:end],f=f[start:end-1],dates=np.array(dates[start:end]),symbols=np.array(tickers),T=198,n0=52,global_start=start,global_cutoff=end-1)
    files=[out/'data.npz',out/'scales.csv',out/'calendar.csv',*sorted((out/'months').glob('*/training_inputs.npz'))]
    portable_lock=dict(protocol_sha256=sha(out/'protocol.json'),input_hashes={v.relative_to(out).as_posix():sha(v) for v in files},code_hashes={v.relative_to(code).as_posix():sha(v) for v in code.rglob('*.py')},kind='Portable-run file lock. Published input array hashes checked before this lock.')
    (out/'PROTOCOL_LOCK.json').write_text(json.dumps(portable_lock,indent=2))
    print('Verified nine frozen input arrays and all twelve training windows.',flush=True)
    if a.scope=='first-month':
        from run import worker
        r=worker(spec['calendar'][0]['month']);print(r['status'],flush=True)
        if not r['has_output']:raise RuntimeError(r['status'])
    if a.scope=='all':
        for script in ['run','forecast','analyze','describe']:subprocess.run([sys.executable,str(code/(script+'.py'))],check=True)
        from common import read
        if read(out/'forecast_status.json')['available_group_dates']!=252:raise RuntimeError('Incomplete reports. See failure ledger.')
        for m in spec['calendar']:
            if not (out/'months'/m['month']/'outputs.npz').is_file():
                raise RuntimeError(f"Missing full output for {m['month']}. See run_status.json.")
        subprocess.run([sys.executable,str(code/'rv_saved_tables.py'),str(out),'--data',str(out)],check=True)
        from archive_groups import observed_tables
        observed_tables(out)
        if a.reference_fits:
            expected_months=json.loads(a.reference_fits.read_text())
            if set(expected_months)!={m['month'] for m in spec['calendar']}:
                raise ValueError('Monthly parameter ledger does not cover the frozen calendar.')
            maxerr={k:0. for k in ['joint','P','U','M','mu','tau']}
            for m,expected in expected_months.items():
                with np.load(out/'months'/m/'outputs.npz') as v:
                    for k in maxerr:maxerr[k]=max(maxerr[k],float(np.max(abs(v[k]-expected[k]))))
            (out/'fit_comparison.json').write_text(json.dumps(maxerr,indent=2))
            if max(maxerr.values())>1e-8:raise ValueError(maxerr)
if __name__=='__main__':main()
