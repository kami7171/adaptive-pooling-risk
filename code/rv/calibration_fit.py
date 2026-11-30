"""Frozen two-endpoint finite-N calibration. Every panel retained; no refits."""
from pathlib import Path
import os,sys,json,time,math,hashlib,traceback,gzip,datetime
from concurrent.futures import ProcessPoolExecutor,as_completed
HERE=Path(__file__).resolve().parent
OUT=Path(os.environ['GAPD_CAL_OUT'])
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
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def generate(eta,zeta,f,y0):
    n,L=zeta.shape;y=np.empty((n,L+1));lam=np.empty((n,L+1));y[:,0]=y0;lam[:,0]=1.
    beta=eta[:,0];gamma=eta[:,1];d=eta[:,3];a=1-beta-gamma-d
    for j in range(L):
        lam[:,j+1]=a+beta*lam[:,j]+gamma*y[:,j]+d*f[j]
        y[:,j+1]=lam[:,j+1]*zeta[:,j]
    assert np.isfinite(y).all() and y.min()>0 and lam.min()>0
    return y,lam
def reset_guard(g,ctx):
    g.STATE={'context':ctx,'calls':0,'repairs':0,'blocked':0,'max_raw_violation':0.,'max_repair':0.,'min_lambda':float('inf'),'filter_steps':0,'project_certificates':[]}
def p_rule(c,u,M,qd):
    v=M[3,3];B=M[:3,3]/v;Om=M[:3,:3]-np.outer(M[:3,3],M[3,:3])/v
    d=float(np.clip(qd,*c._config['center_interval']));p0=u[:3]+B*(d-u[3]);c._active_mu=d
    try:p,info=c.project(p0,Om,c.AT[:,:3],c.BT-c.AT[:,3]*d)
    finally:c._active_mu=None
    x=np.r_[p,d];info.update(target_clipped=d!=qd,target_clip_displacement=d-qd)
    return x,info
def risk(x,truth):
    e=x[:,3]-truth[:,3]
    return {'ind':float(np.mean(e*e)),'grp':float(np.mean(e)**2)}

def run_panel(rep,name,indices):
    import core_realdata as c,guard_support as g
    from certify_complete import certify
    start=time.perf_counter();folder=OUT/'panels'/name/f'r{rep:04d}';folder.mkdir(parents=True,exist_ok=False)
    with np.load(OUT/'calibration_inputs.npz') as z:
        eta=z[name+'_eta'].copy();pool=z[name+'_pool'].copy();f=z['source'].copy();y0=z['observed_initial_y'].copy();T=int(z['T']);n0=int(z['n0']);symbols=list(map(str,z['receivers']))
    innovations=pool[indices].T.copy();y,lam=generate(eta,innovations,f,y0)
    np.savez_compressed(folder/'inputs.npz',indices=indices,y=y,true_lambda=lam)
    g.start_log(folder/'trace.jsonl.gz')
    r={'replication':rep,'configuration':name,'status':'RUNNING','N':6,'T':T,'truth_eta':eta,'carrier_attempts':0,'carriers':[],'final':[],'started_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()}
    U=[];M=[];V=[];PILOT=[]
    try:
        for i,symbol in enumerate(symbols):
            reset_guard(g,{'T':T,'configuration':name,'replication':rep,'symbol':symbol})
            rec={'symbol':symbol,'status':'STARTED'};r['carrier_attempts']+=1;t=time.perf_counter()
            try:
                # This is the same declared numerical pipeline as the accepted real-data case.
                u,m,p,v,pd=c.fit_carrier(y[i],f,T,audit_global=False)
                cert=certify(y[i,:n0+1],f[:n0],p,T,max_evals=262143)
                rec.update(status='CERTIFIED' if cert['passed'] else 'UNCERTIFIED_CANDIDATE',U=u,M=m,pilot=p,V=v,optimizer=pd,certificate=cert)
                U.append(u);M.append(m);V.append(v);PILOT.append(p)
            except Exception:
                rec.update(status='CARRIER_FAILURE',error=traceback.format_exc());U.append(None);M.append(None);V.append(None);PILOT.append(None)
            rec.update(guard=g.STATE,seconds=time.perf_counter()-t);r['carriers'].append(rec)
            save(folder/'result.json',r)
        if any(u is None for u in U):
            r.update(status='NO_ALL_SIX_OUTPUT',has_output=False,admitted=False)
            return r
        U=np.array(U);M=np.array(M);PILOT=np.array(PILOT);V=np.array(V)
        mu,tau=c.strength(U[:,3],M[:,3,3]/T,'mom')
        J=[];PP=[];Q=[]
        for i,symbol in enumerate(symbols):
            reset_guard(g,{'T':T,'configuration':name,'replication':rep,'symbol':symbol,'stage':'final'})
            try:
                j,q,jd=c.final_row(U[i],M[i],mu,tau,T,'joint');p,pd=p_rule(c,U[i],M[i],q[3])
                if tau==0:assert np.max(abs(j-p))<1e-10
                assert max(np.max(c.AT@j-c.BT),np.max(c.AT@p-c.BT))<=1e-12
                J.append(j);PP.append(p);Q.append(q)
                r['final'].append({'symbol':symbol,'joint':j,'P':p,'q':q,'joint_diagnostics':jd,'P_diagnostics':pd,'guard':g.STATE})
            except Exception:
                r['final'].append({'symbol':symbol,'status':'FINAL_FAILURE','error':traceback.format_exc(),'guard':g.STATE});r.update(status='NO_ALL_SIX_FINAL_OUTPUT',has_output=False,admitted=False)
                return r
        J=np.array(J);PP=np.array(PP);Q=np.array(Q)
        risks={k:risk(x,eta) for k,x in [('joint',J),('P',PP),('q',Q)]}
        delta={key:risks['joint'][key]-risks['P'][key] for key in ['ind','grp']}
        e=Q[:,3]-eta[:,3];hj=J[:,3]-Q[:,3];hp=PP[:,3]-Q[:,3]
        dec={'ind_cross':float(np.mean(2*e*(hj-hp))),'ind_square':float(np.mean(hj*hj-hp*hp)),
             'grp_cross':float(2*np.mean(e)*np.mean(hj-hp)),'grp_square':float(np.mean(hj)**2-np.mean(hp)**2)}
        assert abs(dec['ind_cross']+dec['ind_square']-delta['ind'])<1e-14
        assert abs(dec['grp_cross']+dec['grp_square']-delta['grp'])<1e-14
        shj=c.BT[None,:]-J@c.AT.T;shp=c.BT[None,:]-PP@c.AT.T
        eps=2e-6;shift=J[:,3]-PP[:,3]
        event={'zero_strength':tau==0,'joint_H_count':int(np.sum(abs(shj[:,-1])<eps)),'P_H_count':int(np.sum(abs(shp[:,-1])<eps)),
               'joint_K_receiver_count':int(np.sum(np.any(abs(shj[:,:-1])<eps,axis=1))),'P_K_receiver_count':int(np.sum(np.any(abs(shp[:,:-1])<eps,axis=1))),
               'P_target_clip_count':int(sum(x['P_diagnostics']['target_clipped'] for x in r['final'])),
               'target_difference_count':int(np.sum(abs(shift)>1e-10)),'max_target_difference':float(np.max(abs(shift))),
               'max_full_difference':float(np.max(abs(J-PP))),'max_full_violation':float(max(0,-shj.min(),-shp.min())),
               'group_target_difference':float(shift.mean()),'mean_absolute_target_difference':float(np.mean(abs(shift)))}
        aux={k:np.mean((x[:,:3]-eta[:,:3])**2,axis=0) for k,x in [('joint',J),('P',PP)]}
        admitted=all(x['status']=='CERTIFIED' for x in r['carriers'])
        r.update(status='COMPLETE_ADMITTED' if admitted else 'COMPLETE_UNCERTIFIED',has_output=True,admitted=admitted,
                 mu=mu,tau=tau,signed_MOM=float(U[:,3].var()-M[:,3,3].mean()/T),risks=risks,paired_delta=delta,decomposition=dec,events=event,auxiliary_MSE=aux)
        np.savez_compressed(folder/'outputs.npz',U=U,M=M,pilot=PILOT,V=V,q=Q,joint=J,P=PP,mu=mu,tau=tau)
        return r
    finally:
        if g.LOG:g.LOG.close();g.LOG=None
        r['seconds']=time.perf_counter()-start;save(folder/'result.json',r)

def worker(rep):
    rng=np.random.Generator(np.random.PCG64(np.random.SeedSequence([2026111707,rep])))
    indices=rng.integers(0,412,size=503);out=[]
    for name in ['anchor','half_unpool']:
        try:r=run_panel(rep,name,indices);out.append({k:r.get(k) for k in ['replication','configuration','status','has_output','admitted','seconds','carrier_attempts']})
        except Exception:
            r={'replication':rep,'configuration':name,'status':'PANEL_FATAL','error':traceback.format_exc(),'has_output':False,'admitted':False};save(OUT/'panels'/name/f'r{rep:04d}'/'fatal.json',r);out.append(r)
    return out
