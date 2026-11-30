"""Regenerate the rational population enclosures and both seeded Gaussian reference cells."""
from pathlib import Path
import argparse, csv, json, shutil, subprocess, sys, math
ROOT=Path(__file__).resolve().parent
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    dest=a.out.resolve();dest.mkdir(parents=True,exist_ok=False)
    saved=ROOT/'saved/dynamic'
    for f in ['population.py','gaussian_reference.py']:shutil.copy2(ROOT/'code/dynamic'/f,dest/f)
    shutil.copy2(saved/'protocol.json',dest/'protocol.json')
    for name in ['population.py','gaussian_reference.py']:subprocess.run([sys.executable,str(dest/name)],cwd=dest,check=True)
    def js(p):return json.loads(p.read_text()) 
    def csvrows(p):
        with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
    orig=js(saved/'population_certificate.json')['cases'];new=js(dest/'population_certificate.json')['cases']
    for x,y in zip(orig,new,strict=True):
        for k in ['v','omega','chi','sigma2','covariance_intervals']:
            if x[k]!=y[k]:raise ValueError(k)
    diffs=[abs(float(r[k])-float(d[k])) for r,d in zip(csvrows(saved/'gaussian_reference.csv'),csvrows(dest/'gaussian_reference.csv'),strict=True) for k in r]
    if max(diffs)>1e-10:raise ValueError(max(diffs))
    for k,v in js(saved/'theory_constants.json').items():
        if not math.isclose(v,js(dest/'theory_constants.json')[k],rel_tol=1e-12,abs_tol=1e-12):raise ValueError(k)
    print(json.dumps({'population_enclosures_equal':True,'max_gaussian_difference':max(diffs),'large_N_constants_checked':True}))

