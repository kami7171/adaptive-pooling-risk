"""Additional analysis of frozen carriers only; no upstream estimation or RNG."""
from pathlib import Path
import sys,os,json,hashlib,itertools,csv,time,traceback,math
for name in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[name]='1'
import numpy as np
from scipy.stats import t as student
from fractions import Fraction
R=Path(__file__).resolve().parent
D=R.parent/'two_type_dynamic_20261113'
LOW=np.array([.04,.04,-4.,.12]);HIGH=np.array([.64,.60,1.5,.66])
AT=np.vstack([np.eye(4),-np.eye(4),[1.,1.,0.,0.],[1.,1.,0.,.45],[1.,1.,0.,1.]])
BT=np.r_[HIGH,-LOW,.88,.92,1.]
AP=AT[:,:3];NZ=np.flatnonzero(np.any(AP!=0,axis=1));A=AP[NZ]
ANCHOR=np.array([.12,.12,0.])
L=.18 if Fraction.from_float(.18)>=Fraction('.18') else np.nextafter(.18,np.inf)
H=.58 if Fraction.from_float(.58)<=Fraction('.58') else np.nextafter(.58,-np.inf)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def save(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def upper_violations(x):
    """Outward dot-product bounds include exact decimal coefficient/RHS constants."""
    lo=np.nextafter(AT,-np.inf);hi=np.nextafter(AT,np.inf)
    prod=np.nextafter(np.maximum(lo*x,hi*x),np.inf)
    sums=np.zeros(len(BT))
    for j in range(4):sums=np.nextafter(sums+prod[:,j],np.inf)
    return np.nextafter(sums-np.nextafter(BT,-np.inf),np.inf)
def project_slice(p0,C,d):
    rhs=(BT-AT[:,3]*d)[NZ]
    violation=A@p0-rhs
    support=();lamb=np.empty(0);raw=None;mode='free'
    if violation.max()<=0:raw=p0.copy()
    else:
        for j in np.flatnonzero(violation>0):
            v=C@A[j];den=float(A[j]@v)
            lam=float(violation[j]/den);x=p0-v*lam
            if np.max(A@x-rhs)<=2e-12:
                raw=x;support=(int(j),);lamb=np.array([lam]);mode='one_face';break
    if raw is None:
        mode='enumerated'
        for k in range(1,4):
            for ss in itertools.combinations(range(len(A)),k):
                G=A[list(ss)]
                if np.linalg.matrix_rank(G,tol=1e-12)<k:continue
                v=C@G.T
                lam=np.linalg.solve(G@v,G@p0-rhs[list(ss)])
                x=p0-v@lam
                if lam.min()>=-1e-12 and np.max(A@x-rhs)<=2e-12:
                    raw=x;support=ss;lamb=lam;break
            if raw is not None:break
    if raw is None:raise RuntimeError('No active-set solution')
    # Repair nuisance roundoff only, keeping the declared target unchanged.
    x=np.r_[raw,d];repair=0.
    for iteration in range(8):
        vu=upper_violations(x)
        if vu.max()<=0:break
        anc=np.r_[ANCHOR,d];slack=-upper_violations(anc)
        if slack.min()<=0:raise RuntimeError('Invalid fixed feasible anchor')
        eps=max(0.,float(np.max((vu+2e-14)/(slack+np.maximum(vu,0.)))))
        eps=min(1.,eps)
        new=(1-eps)*x[:3]+eps*ANCHOR
        x[:3]=new
    else:raise RuntimeError('Outward feasibility repair failed')
    repair=float(np.linalg.norm(x[:3]-raw))
    station=np.linalg.solve(C,x[:3]-p0)
    if support:station+=A[list(support)].T@lamb
    kkt=float(np.linalg.norm(station)/(1+np.linalg.norm(np.linalg.solve(C,p0-raw))))
    return x,dict(mode=mode,support=[int(NZ[j]) for j in support],kkt=kkt,repair=repair,
                  max_violation=float(np.max(AT@x-BT)),upper_violation=float(upper_violations(x).max()),
                  min_multiplier=float(lamb.min()) if len(lamb) else 0.)
def row_comparator(u,M,qD):
    mat=(M+M.T)/2
    v=mat[3,3];b=mat[:3,3]/v
    C=mat[:3,:3]-v*np.outer(b,b)
    np.linalg.cholesky(C)
    d=min(H,max(L,float(qD)))
    p0=u[:3]+b*(d-u[3])
    x,diag=project_slice(p0,C,d)
    diag['clip']=int(float(qD)<.18 or float(qD)>.58)
    diag['boundary_rounding']=int(d!=float(qD) and not diag['clip'])
    return x,diag,C,b
def quadratic(x,u,Om,b,qD,tau):
    e=x[:3]-u[:3]-b*(x[3]-u[3])
    nuisance=float(e@np.linalg.solve(Om,e)/2)
    if tau==0:
        if abs(x[3]-qD)>2e-14:raise RuntimeError('Zero strength target discrepancy')
        return nuisance
    return nuisance+(x[3]-qD)**2/(2*tau)
def risk(x,truth,N,T):
    e=x[:,3]-truth[:,3]
    return N*T*float(np.mean(e*e)),N*T*float(np.mean(e)**2)
def panel(N,T,rep):
    name=f'N{N}_T{T}_r{rep:04d}'
    with np.load(D/'results'/f'{name}.npz') as z:z={k:z[k].copy() for k in z.files}
    U,M,q,joint,truth=z['U'],z['M'],z['q'],z['post'],z['truth']
    mu=float(z['mu']);rawtau=float(z['tau']);b=T*rawtau/(M[:,3,3]+T*rawtau) if rawtau>0 else np.zeros(N)
    recon=mu+b*(U[:,3]-mu)
    if np.max(abs(recon-q[:,3]))>2e-14:raise RuntimeError('q reconstruction mismatch')
    out=np.empty_like(U);diags=[];critdiff=[]
    for i in range(N):
        out[i],dd,Om,B=row_comparator(U[i],M[i],q[i,3]);diags.append(dd)
        ti=b[i]*M[i,3,3]
        critdiff.append(T*(quadratic(out[i],U[i],Om,B,q[i,3],ti)-quadratic(joint[i],U[i],Om,B,q[i,3],ti)))
    jp,jg=risk(joint,truth,N,T);pp,pg=risk(out,truth,N,T);qp,qg=risk(q,truth,N,T)
    row={'N':N,'T':T,'rep':rep,'ind_joint':jp,'ind_P':pp,'ind_q':qp,'ind_delta':jp-pp,
         'grp_joint':jg,'grp_P':pg,'grp_q':qg,'grp_delta':jg-pg,
         'clip_rows':sum(d['clip'] for d in diags),'boundary_rounding':sum(d['boundary_rounding'] for d in diags),
         'zero':int(rawtau==0),'q_reconstruction_error':float(np.max(abs(recon-q[:,3]))),
         'target_q_difference':float(np.max(abs(out[:,3]-q[:,3]))),
         'zero_vector_difference':float(np.max(abs(out-joint))) if rawtau==0 else 0.,
         'P_max_violation':max(0.,max(d['max_violation'] for d in diags)),
         'P_outward_max_violation':max(0.,max(d['upper_violation'] for d in diags)),
         'joint_max_violation':max(0.,float(np.max(joint@AT.T-BT))),
         'kkt_max':max(d['kkt'] for d in diags),'repair_max':max(d['repair'] for d in diags),
         'repair_rows':sum(d['repair']>0 for d in diags),
         'free_rows':sum(d['mode']=='free' for d in diags),'one_face_rows':sum(d['mode']=='one_face' for d in diags),
         'enumerated_rows':sum(d['mode']=='enumerated' for d in diags),
         'criterion_P_minus_joint':float(np.mean(critdiff)),'criterion_min_row':min(critdiff)}
    for k,label in enumerate(['beta','gamma','m']):
        row[label+'_joint']=T*float(np.mean((joint[:,k]-truth[:,k])**2))
        row[label+'_P']=T*float(np.mean((out[:,k]-truth[:,k])**2))
        row[label+'_P_minus_joint']=row[label+'_P']-row[label+'_joint']
    dest=R/'results';dest.mkdir(exist_ok=True)
    np.savez_compressed(dest/(name+'.npz'),P=out,clipped=np.array([d['clip'] for d in diags]),
                        repairs=np.array([d['repair'] for d in diags]))
    save(dest/(name+'.json'),{'status':'PASS','input_sha256':sha(D/'results'/f'{name}.npz'),'row':row})
    return row
def writecsv(path,rows):
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main():
    assert sha(R/'analysis_protocol.json')==read(R/'ANALYSIS_LOCK.json')['protocol_sha256']
    rows=[];fail=[];start=time.perf_counter()
    save(R/'execution_start.json',{'code_sha256':sha(Path(__file__)),'protocol_sha256':sha(R/'analysis_protocol.json')})
    for N,T in read(R/'analysis_protocol.json')['cells']:
        for rep in range(512):
            try:rows.append(panel(N,T,rep))
            except Exception:
                fail.append({'N':N,'T':T,'rep':rep,'error':traceback.format_exc()})
                save(R/'failures.json',fail)
            if (rep+1)%128==0:print(json.dumps({'N':N,'T':T,'completed':rep+1,'total':len(rows),'failures':len(fail),'seconds':time.perf_counter()-start}),flush=True)
    writecsv(R/'panel_results.csv',rows);save(R/'failures.json',fail)
    if fail:raise RuntimeError('Failures retained; do not summarize a selected subset')
    summaries=[];diagnostics=[];nu=[]
    cut=float(student.ppf(1-.05/(2*8),511))
    for N,T in read(R/'analysis_protocol.json')['cells']:
        rr=[r for r in rows if (r['N'],r['T'])==(N,T)];assert len(rr)==512
        for loss in ['ind','grp']:
            d=np.array([r[loss+'_delta'] for r in rr]);mcse=float(d.std(ddof=1)/np.sqrt(512))
            mean=float(d.mean())
            summaries.append({'N':N,'T':T,'replications':512,'loss':loss,
                'joint':float(np.mean([r[loss+'_joint'] for r in rr])),
                'P':float(np.mean([r[loss+'_P'] for r in rr])),
                'q':float(np.mean([r[loss+'_q'] for r in rr])),
                'difference':mean,'raw_difference':mean/(N*T),'mcse':mcse,
                'simultaneous_lower':mean-cut*mcse,'simultaneous_upper':mean+cut*mcse})
        diag={'N':N,'T':T,'panels':512,'rows':512*N,'clip_rows':sum(r['clip_rows'] for r in rr),
              'clip_panels':sum(r['clip_rows']>0 for r in rr),'zero_panels':sum(r['zero'] for r in rr)}
        for key in ['P_max_violation','P_outward_max_violation','joint_max_violation','kkt_max','repair_max','q_reconstruction_error','target_q_difference','zero_vector_difference']:
            diag[key]=max(r[key] for r in rr)
        for key in ['free_rows','one_face_rows','enumerated_rows','repair_rows','boundary_rounding']:diag[key]=sum(r[key] for r in rr)
        diagnostics.append(diag)
        ni={'N':N,'T':T}
        for key in ['beta_joint','beta_P','beta_P_minus_joint','gamma_joint','gamma_P','gamma_P_minus_joint','m_joint','m_P','m_P_minus_joint','criterion_P_minus_joint']:
            ni[key]=float(np.mean([r[key] for r in rr]))
        ni['criterion_min_row']=min(r['criterion_min_row'] for r in rr);nu.append(ni)
    writecsv(R/'comparison_summary.csv',summaries);writecsv(R/'diagnostics.csv',diagnostics);writecsv(R/'nuisance_summary.csv',nu)
    save(R/'summary.json',{'target':summaries,'diagnostics':diagnostics,'nuisance':nu,'failures':fail,'panels':len(rows),'rows':sum(r['N'] for r in rows),'cutoff':cut,'seconds':time.perf_counter()-start})
    print(json.dumps({'done':len(rows),'failed':len(fail),'seconds':time.perf_counter()-start}),flush=True)
if __name__=='__main__':main()
