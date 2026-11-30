"""Frozen complete GAPD two-type validation. Diagnostic replay is not an estimator."""
from pathlib import Path
import os,sys,json,time,hashlib,traceback,argparse,datetime
from concurrent.futures import ProcessPoolExecutor,as_completed
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS']:os.environ[k]='1'
import numpy as np
HERE=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def native(x):
    if isinstance(x,dict):return {str(k):native(v) for k,v in x.items()}
    if isinstance(x,(tuple,list)):return [native(v) for v in x]
    if isinstance(x,np.ndarray):return native(x.tolist())
    if isinstance(x,np.generic):return native(x.item())
    if isinstance(x,float) and not np.isfinite(x):return None
    return x
def save(p,x):Path(p).write_text(json.dumps(native(x),ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def data(N,T,rep,benchmark=False):
    import core
    p=read(HERE/'protocol.json');root=p['benchmark_seed_root'] if benchmark else p['seed_root']
    rng=np.random.default_rng(np.random.SeedSequence([root,N,T,rep]));n0=int(T**.75);L=T+n0
    typ=np.arange(N)%2;sgn=np.where((np.arange(N)//2)%2==0,1.,-1.)
    h=sgn*np.sqrt(p['a'])*N**(-.25);r=np.array(p['base']['innovation_r'])[typ]
    truth=np.c_[.25-h/np.sqrt(T),np.full(N,.25),.5*np.log1p(-r*r),.5+h/np.sqrt(T)]
    f=1+.2*(2*rng.integers(0,2,L)-1);zeta=1+r[:,None]*(2*rng.integers(0,2,(N,L))-1)
    y,lam=core.generate(truth[:,core.TH],zeta,f)
    assert np.max(truth@core.AK.T-core.BK)<-1e-3 and np.max(abs(truth@core.ROW-1))<1e-14
    return y,f,truth,h,typ,lam,[root,N,T,rep]
def risk(q,post,truth,N,T,mu):
    e=q[:,3]-truth[:,3];d=post[:,3]-q[:,3];pre=np.sqrt(N*T)*e.mean();shift=np.sqrt(N*T)*d.mean()
    center=np.sqrt(N*T)*(mu-truth[:,3].mean())
    z={'ind_pre':N*T*np.mean(e*e),'ind_post':N*T*np.mean((e+d)**2),
       'ind_cross':2*N*T*np.mean(e*d),'ind_square':N*T*np.mean(d*d),
       'grp_pre':pre*pre,'grp_post':(pre+shift)**2,'grp_cross':2*pre*shift,'grp_square':shift*shift,
       'pre_bias':pre,'post_bias':pre+shift,'shift':shift,'center_bias':center,
       'center_cross':2*center*shift,'noncenter_cross':2*(pre-center)*shift,'q_minus_center':pre-center}
    z['ind_delta']=z['ind_post']-z['ind_pre'];z['grp_delta']=z['grp_post']-z['grp_pre']
    assert abs(z['ind_delta']-z['ind_cross']-z['ind_square'])<1e-9
    assert abs(z['grp_delta']-z['grp_cross']-z['grp_square'])<1e-9
    return z
def worker(job):
    import core
    N,T,rep,benchmark=job;dest=HERE/('benchmark' if benchmark else 'results');dest.mkdir(exist_ok=True)
    name=f'N{N}_T{T}_r{rep:04d}';jp=dest/(name+'.json');ap=dest/(name+'.npz')
    if jp.exists() and ap.exists() and read(jp).get('status')=='PASS':return {'id':name,'status':'RESUMED'}
    start=time.perf_counter()
    try:
        y,f,truth,h,typ,lam,seed=data(N,T,rep,benchmark);n0=int(T**.75)
        U=[];S=[];pilots=[];V=[];fits=[];filtermin=float('inf')
        for i in range(N):
            u,s,p,v,d=core.fit_carrier(y[i],f,T)
            d['truth_profile_loss']=float(core.profile(truth[i,core.TH],y[i,:n0+1],f[:n0],0,n0)[0])
            for it in [p,v,u]:
                ll,_=core.features(it[core.TH],y[i],f);filtermin=min(filtermin,float(np.exp(ll).min()))
            U.append(u);S.append(s);pilots.append(p);V.append(v);fits.append(d)
        U=np.array(U);S=np.array(S)
        post,q,ds=core.grouped(U,S,np.zeros(N,dtype=int),T)
        mu=ds[0]['mu'];tau=ds[0]['tau'];row=risk(q,post,truth,N,T,mu)
        base=read(HERE/'population_certificate.json')['cases']
        M=np.array([base[g]['covariance_point'] for g in typ])
        op,oq,od=core.grouped(U,M,np.zeros(N,dtype=int),T)
        oracle=risk(oq,op,truth,N,T,od[0]['mu'])
        for k,v in oracle.items():row['population_replay_'+k]=v
        honly=[];ch=[];om=[]
        for i in range(N):
            qi,C,b,Sc=core.preupdate(U[i],S[i],mu,tau,T)
            sh=0. if b==0 else (C@core.ROW)[3]/(core.ROW@C@core.ROW)*max(0.,core.ROW@qi-1)
            honly.append(qi[3]-sh);ch.append(1+core.ROW[:3]@S[i,:3,3]/S[i,3,3]);om.append(core.ROW[:3]@Sc@core.ROW[:3])
            ll,_=core.features(post[i,core.TH],y[i],f);filtermin=min(filtermin,float(np.exp(ll).min()))
        honly=np.array(honly);single=post.copy();single[:,3]=honly
        hr=risk(q,single,truth,N,T,mu)
        for k in ['ind_delta','grp_delta']:row['H_only_'+k]=hr[k]
        row.update({'N':N,'T':T,'rep':rep,'zero':int(tau==0),'tau':tau,'mu':mu,
          'mu_clip':int(U[:,3].mean()<=.18 or U[:,3].mean()>=.58),
          'raw_center_bias':np.sqrt(N*T)*(U[:,3].mean()-.5),'carrier_risk':N*T*np.mean((U[:,3]-truth[:,3])**2),
          'pilot_center_bias':np.sqrt(N*T)*(np.array(pilots)[:,3].mean()-.5),
          'first_center_bias':np.sqrt(N*T)*(np.array(V)[:,3].mean()-.5),
          'gram_clip':sum(d['gram_clip'] for d in fits),'var_clip':sum(d['var_clip'] for d in fits),'cov_clip':sum(d['cov_clip'] for d in fits),
          'pilot_failure':sum(not d['success'] for d in fits),'pilot_kkt_max':max(d['kkt'] for d in fits),
          'pilot_face_fraction':np.mean([d['pilot_other_face'] for d in fits]),'carrier_face_fraction':np.mean([d['U_other_face'] for d in fits]),
          'trial_K_violation_max':max(d['trial_max_K_violation'] for d in fits),
          'trial_evaluations':sum(d['trial_evaluations'] for d in fits),'filter_min':filtermin,
          'final_other_face':np.mean([d['other_active'] for d in ds]),'final_binding_face':np.mean([d['row_active'] for d in ds]),
          'qp_kkt_max':max(d['kkt'] for d in ds),'final_feas':np.max(post@core.AT.T-core.BT),
          'H_only_max_difference':np.max(abs(honly-post[:,3])),'zero_shift_error':np.max(abs(post[:,3]-q[:,3])) if tau==0 else 0.})
        for g in range(2):
            ix=typ==g;bg=base[g]
            row.update({f'type{g}_vhat':S[ix,3,3].mean(),f'type{g}_vhat_rmse':np.sqrt(np.mean((S[ix,3,3]-sum(bg['v'])/2)**2)),
              f'type{g}_chihat':np.array(ch)[ix].mean(),f'type{g}_omegahat':np.array(om)[ix].mean(),
              f'type{g}_carrier_bias':np.sqrt(T)*np.mean(U[ix,3]-truth[ix,3]),
              f'type{g}_ind_delta':N*T*np.mean((post[ix,3]-truth[ix,3])**2-(q[ix,3]-truth[ix,3])**2)})
        assert row['final_feas']<2e-8 and filtermin>0 and row['zero_shift_error']==0
        assert row['trial_K_violation_max']<.01
        np.savez_compressed(ap,U=U,M=S,pilots=np.array(pilots),V=np.array(V),truth=truth,h=h,types=typ,q=q,post=post,
           mu=mu,tau=tau,population_q=oq,population_post=op,H_only_D=honly)
        meta={'status':'PASS','N':N,'T':T,'rep':rep,'seed':seed,'row':row,'fits':fits,
          'raw_y_sha256':sha_bytes(y),'source_sha256':sha_bytes(f),'true_filter_min':lam.min(),'seconds':time.perf_counter()-start}
        save(jp,meta);return {'id':name,'status':'PASS','seconds':meta['seconds']}
    except Exception:
        meta={'status':'FAIL','N':N,'T':T,'rep':rep,'error':traceback.format_exc(),'seconds':time.perf_counter()-start}
        save(jp,meta);return {'id':name,**meta}
def sha_bytes(x):return hashlib.sha256(x.tobytes()).hexdigest()
def hashes():return {x:sha(HERE/x) for x in ['protocol.json','core.py','run_validation.py','gaussian_reference.py','population_certificate.json','domain_certificate.json']}
def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['freeze','benchmark','run']);p.add_argument('--workers',type=int,default=10);args=p.parse_args()
    lock=HERE/'PROTOCOL_LOCK.json';proto=read(HERE/'protocol.json')
    if args.action=='freeze':
        assert not lock.exists();save(lock,{'time_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'hashes':hashes()});print('FROZEN before any full-program risk outcomes');return
    assert read(lock)['hashes']==hashes()
    if args.action=='benchmark':print(json.dumps(worker((8,8192,0,True))));return
    jobs=[(N,T,r,False) for N in proto['N'] for T in proto['T'] for r in range(proto['replications'])]
    start=time.perf_counter();done=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for n,fu in enumerate(as_completed([pool.submit(worker,j) for j in jobs]),1):
            val=fu.result();done.append(val)
            if n%64==0 or val['status']=='FAIL':print(json.dumps({'completed':n,'total':len(jobs),'seconds':time.perf_counter()-start,'last':val}),flush=True)
    save(HERE/'run_log.json',{'results':done,'seconds':time.perf_counter()-start,'workers':args.workers})
    print(json.dumps({'complete':len(done),'failed':sum(x['status']=='FAIL' for x in done),'seconds':time.perf_counter()-start}),flush=True)
if __name__=='__main__':main()
