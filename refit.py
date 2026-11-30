"""Run the two full dynamic estimators on the protocol's raw generated panels."""
import argparse, csv, json, pathlib, shutil, statistics, sys, traceback
from concurrent.futures import ProcessPoolExecutor
ROOT=pathlib.Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'code/dynamic'))
def run(job):
    import run_validation as joint
    import comparator
    dest,N,T,r=job
    joint.HERE=dest/'joint'
    comparator.D=joint.HERE
    comparator.R=dest/'slice'
    try:
        ret=joint.worker((N,T,r,False))
        if ret['status']!='PASS':
            raise RuntimeError(str(ret))
        return comparator.panel(N,T,r), None
    except Exception:
        return None, traceback.format_exc()


def write_table(path, rows):
    with path.open('x', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def risks_from_refits(rows):
    table = []
    for N, T in sorted({(r['N'], r['T']) for r in rows}):
        cell = [r for r in rows if (r['N'], r['T']) == (N, T)]
        for loss in ('ind', 'grp'):
            j, p = ([r[f'{loss}_{rule}'] for r in cell] for rule in ('joint', 'P'))
            paired = [v-w for v, w in zip(j,p,strict=True)]
            difference = statistics.mean(paired)
            se = statistics.stdev(paired) / len(cell)**.5
            table.append(dict(N=N,T=T,loss=loss,joint=statistics.mean(j),P=statistics.mean(p),
                              difference=difference,mcse=se,
                              simultaneous_lower=difference-2.745753*se,
                              simultaneous_upper=difference+2.745753*se))
    return table
def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out',type=pathlib.Path,required=True)
    ap.add_argument('--scope',choices=['one-per-cell','all'],required=True);ap.add_argument('--workers',type=int,default=1)
    a=ap.parse_args();dest=a.out.resolve();dest.mkdir(parents=True,exist_ok=False)
    for d in ['joint','slice']: (dest/d).mkdir()
    saved=ROOT/'saved/dynamic'
    for f in ['protocol.json','population_certificate.json']:shutil.copyfile(saved/f,dest/'joint'/f)
    protocol=json.loads((saved/'protocol.json').read_text())
    jobs=[(dest,N,T,r) for N in protocol['N'] for T in protocol['T'] for r in range(1 if a.scope=='one-per-cell' else protocol['replications'])]
    def keys(row):return tuple(int(row[k]) for k in ['N','T','rep'])
    def index(f):
        with (saved/f).open(encoding='utf-8-sig',newline='') as stream:return {keys(row):row for row in csv.DictReader(stream)}
    baseline=index('panel_results.csv');ledger=index('panel_decomposition.csv')
    reports=[];panels=[]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for job,(row,error) in zip(jobs,pool.map(run,jobs),strict=True):
            _,N,T,r=job;key=(N,T,r)
            if error:
                reports.append(dict(N=N,T=T,rep=r,passed=False,error=error))
                (dest/'verification.json').write_text(json.dumps(reports,indent=2))
                print(f'Failed input N={N}, T={T}, replication {r}; see verification.json.',flush=True)
                continue
            meta=json.loads((dest/'joint/results'/f'N{N}_T{T}_r{r:04d}.json').read_text())
            digest=all(meta[k]==ledger[key][k] for k in ['raw_y_sha256','source_sha256'])
            err={k:abs(row[k]-float(baseline[key][k])) for k in ['ind_joint','ind_P','grp_joint','grp_P','ind_delta','grp_delta']}
            checks={'N':N,'T':T,'rep':r,'raw_hash_match':digest,'risk_max_abs':max(err.values()),'pilot_failures':meta['row']['pilot_failure'],'clipped':row['clip_rows'],'slice_violation':row['P_outward_max_violation']}
            checks['passed']=digest and max(err.values())<=2e-6 and checks['slice_violation']<=0
            panels.append(row)
            reports.append(checks);print(json.dumps(checks),flush=True)
            (dest/'verification.json').write_text(json.dumps(reports,indent=2))
    if panels:
        write_table(dest/'panel_results_refitted.csv',panels)
    if not all(r['passed'] for r in reports):
        raise RuntimeError('At least one frozen panel failed a reproduction check. See verification.json.')
    if a.scope=='all':
        write_table(dest/'table2.csv',risks_from_refits(panels))
if __name__=='__main__':main()
