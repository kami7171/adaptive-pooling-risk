from pathlib import Path
import os,sys,json,math,hashlib,csv
HERE=Path(__file__).resolve().parent
OUT=Path(os.environ['GAPD_RV_OUT'])
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS']:os.environ[k]='1'
sys.path.insert(0,str(HERE/'runtime'))
import numpy as np
def native(x):
    if isinstance(x,dict):return {str(k):native(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [native(v) for v in x]
    if isinstance(x,np.ndarray):return native(x.tolist())
    if isinstance(x,np.generic):return native(x.item())
    if isinstance(x,float) and not math.isfinite(x):return None
    return x
def save(p,x):Path(p).write_text(json.dumps(native(x),ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def csvread(p):
    with Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def csvwrite(p,rows):
    if not rows:return
    with Path(p).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(native(rows))
def reset(g,context):
    g.STATE={'context':context,'calls':0,'repairs':0,'blocked':0,'max_raw_violation':0.,'max_repair':0.,'min_lambda':float('inf'),'filter_steps':0,'project_certificates':[]}
def verify_lock():
    lock=read(OUT/'PROTOCOL_LOCK.json')
    assert sha(OUT/'protocol.json')==lock['protocol_sha256']
    for rel,h in lock['input_hashes'].items():assert sha(OUT/rel)==h,rel
    for rel,h in lock['code_hashes'].items():assert sha(HERE/rel)==h,rel
    return read(OUT/'protocol.json')
