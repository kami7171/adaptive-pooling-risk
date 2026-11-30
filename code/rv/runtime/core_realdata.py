"""R17/R18 estimator and credited EB references. No historic data imports."""
from pathlib import Path
import sys, math, itertools
ROOT=Path(__file__).resolve().parent
import os, json
_vendor=os.environ.get('GAPD_VENDOR')
if _vendor and Path(_vendor).exists(): sys.path.insert(0,_vendor)
import numpy as np
from numba import njit
from scipy.optimize import minimize, minimize_scalar, shgo, nnls
from scipy.special import logsumexp

# Bounds are loaded from the same configuration as all constraint arrays.
# Load the audited configuration; a changed configuration requires a new certificate.
import hashlib
_config_path=ROOT/'protected_domain_config.json'
if hashlib.sha256(_config_path.read_bytes()).hexdigest()!='191c53b61fbc1a23f1829bf2db35314485a9c28cea2f871883bdddefa6afd720':
    raise RuntimeError('protected-domain configuration differs from the certified configuration')
_config=json.loads(_config_path.read_text(encoding='utf-8'))
LOW=np.array(_config['LOW']);HIGH=np.array(_config['HIGH'])
EYE=np.eye(4);ROW=np.array([1.,1.,0.,1.])
AK=np.array(_config['AK'],dtype=float);BK=np.array(_config['BK'],dtype=float)
AT=np.array(_config['AT'],dtype=float);BT=np.array(_config['BT'],dtype=float)
P=np.array([0,1,2]);TH=np.array(_config['TH']);THIDX=np.array(_config['THIDX'])
ATH=AK[:,TH];BTH=BK.copy();A3=np.array(_config['A3'],dtype=float);B3=np.array(_config['B3'],dtype=float)
assert np.array_equal(A3,ATH[THIDX]) and np.array_equal(B3,BTH[THIDX])

@njit(cache=True)
def _features_kernel(theta,y,f):
    n=len(y)-1; t=np.empty((n,4)); logl=np.empty(n)
    beta,gamma,D=theta; lam=1.; ub=0.; ug=0.; ud=0.
    for j in range(n):
        lb=lam
        ub=lb-1.+beta*ub
        ug=y[j]-1.+beta*ug
        ud=f[j]-1.+beta*ud
        lam=1.-beta-gamma-D+beta*lb+gamma*y[j]+D*f[j]
        if lam<=0.: raise ValueError('nonpositive candidate filter')
        logl[j]=math.log(lam)
        t[j,0]=ub/lam; t[j,1]=ug/lam; t[j,2]=1.; t[j,3]=ud/lam
    return logl,t

@njit(cache=True)
def _profile_kernel(theta,y,f,start,end):
    ll,t=_features_kernel(theta,y,f); residual=np.log(y[1:])-ll
    m=min(1.5,max(-4.,np.mean(residual[start:end])))
    e=residual[start:end]-m; loss=np.mean(e*e)/2
    grad=np.empty(3)
    for k,j in enumerate((0,1,3)):
        grad[k]=-np.mean(e*t[start:end,j])
    return loss,grad,m

@njit(cache=True)
def generate(theta,zeta,f):
    n=len(theta); L=zeta.shape[1]; y=np.ones((n,L+1)); lam=np.ones((n,L+1))
    for i in range(n):
        beta,gamma,D=theta[i]
        for j in range(L):
            lam[i,j+1]=1-beta-gamma-D+beta*lam[i,j]+gamma*y[i,j]+D*f[j]
            y[i,j+1]=lam[i,j+1]*zeta[i,j]
    return y,lam

def spectral(M,lo,hi):
    v,V=np.linalg.eigh((M+M.T)/2)
    return (V*np.clip(v,lo,hi))@V.T, int(np.any((v<lo)|(v>hi))), float(v.min()),float(v.max())

def _project_impl(q,C,A,b):
    """Exact row/single halfspace fast path; whitened convex QP otherwise."""
    q=np.asarray(q)
    nonzero=np.linalg.norm(A,axis=1)>1e-14
    if np.any((~nonzero)&(b< -1e-12)):raise RuntimeError('empty fixed-target fiber')
    A=A[nonzero];b=b[nonzero];violation=A@q-b
    if violation.max()<=2e-11:return q.copy(),{'qp':0,'ok':True,'feas':float(violation.max()),'kkt':0.}
    # Try every violated halfspace; if its projection is feasible it is the QP.
    for j in np.flatnonzero(violation>0):
        v=C@A[j]; denom=A[j]@v
        if denom>1e-20:
            x=q-v*violation[j]/denom
            if np.max(A@x-b)<=2e-10:return x,{'qp':0,'ok':True,'feas':float(np.max(A@x-b)),'kkt':0.}
    L=np.linalg.cholesky((C+C.T)/2)
    AL=A@L; norms=np.linalg.norm(AL,axis=1)
    B=AL/norms[:,None]; rhs=(b-A@q)/norms
    res=minimize(lambda z:(float(z@z/2),z),np.zeros(len(q)),jac=True,method='SLSQP',
        constraints=[{'type':'ineq','fun':lambda z:rhs-B@z,'jac':lambda z:-B}],
        options={'ftol':1e-12,'maxiter':160})
    x=q+L@res.x; feas=float(np.max(A@x-b))
    active=np.flatnonzero(np.abs(B@res.x-rhs)<2e-6)
    if len(active):
        multip,_=nnls(B[active].T,-res.x,maxiter=500)
        kkt=float(np.linalg.norm(res.x+B[active].T@multip)/(1+np.linalg.norm(res.x)))
    else:kkt=float(np.linalg.norm(res.x))
    ok=feas<2e-8 and kkt<2e-5
    if not ok:raise RuntimeError(f'QP failure: {res.message}, feasibility={feas}, kkt={kkt}')
    return x,{'qp':1,'ok':ok,'feas':feas,'kkt':kkt}

def _optimize_cls_unchecked(y,f,start,end,starts,feasible=False):
    A=A3; b=B3
    if feasible:A=np.vstack([A,np.ones(3)]);b=np.r_[b,1.]
    cons={'type':'ineq','fun':lambda x:b-A@x,'jac':lambda x:-A}
    fun=lambda x:profile(x,y,f,start,end)[:2]
    results=[]
    for s in starts:
        x0=np.array(s,dtype=float)
        # Deterministic starting feasibility projection is independent of truth.
        x0,_=project(x0,np.eye(3),A,b)
        rr=minimize(fun,x0,jac=True,method='SLSQP',constraints=[cons],
            options={'ftol':1e-11,'maxiter':250})
        if np.max(A@rr.x-b)<2e-8 and np.isfinite(rr.fun):results.append(rr)
    if not results:raise RuntimeError('no feasible numerical CLS result')
    rr=min(results,key=lambda r:r.fun)
    # Report optimization status rather than equate feasibility with convergence.
    act=np.flatnonzero(np.abs(A@rr.x-b)<2e-6)
    grad=fun(rr.x)[1]
    if len(act):
        mult,_=nnls(A[act].T,-grad,maxiter=500)
        kkt=float(np.linalg.norm(grad+A[act].T@mult))
    else:kkt=float(np.linalg.norm(grad))
    val,_,m=profile(rr.x,y,f,start,end)
    eta=np.array([rr.x[0],rr.x[1],m,rr.x[2]])
    return eta,{'loss':float(val),'success':bool(rr.success),'kkt':kkt,'nfev':int(sum(r.nfev for r in results)),'nit':int(rr.nit),'starts':len(results)}

STARTS=[np.array(x) for x in itertools.product([.12,.32,.54],[.14,.36],[.24,.50])]

def fit_carrier(y,f,T,audit_global=True):
    guard.STATE['context']['T']=int(T)
    n0=int(T**.75); L=T+n0
    if len(y)!=L+1 or len(f)!=L:raise ValueError('incorrect pilot/main input lengths')
    pilot,pd=optimize_cls(y[:n0+1],f[:n0],0,n0,STARTS)
    gap=np.nan; auditloss=np.nan
    if audit_global:
        from certify_complete import certify
        cert=certify(y[:n0+1],f[:n0],pilot,T,max_evals=262143)
        pd['global_certificate']=cert
        gap=float(cert['gap_upper']);auditloss=float(cert['global_lower'])
        if not cert['passed']:raise RuntimeError('global pilot gap has not met 1/T; increase certificate budget, do not credit a local solver status')
    else:pd['global_certificate']={'status':'not_run'}
    it=pilot; steps=[]; flags=[]
    for stage in range(2):
        guard.STATE['context']['stage']=f'scoring_{stage+1}'
        ll,F=features(it[TH],y,f); F=F[n0:];resid=np.log(y[n0+1:])-ll[n0:]-it[2]
        B=F.T@F/T;Bc,clip,gmin,gmax=spectral(B,1e-7,1e4)
        J=np.linalg.inv(Bc);raw=it+J@(F.T@resid/T)
        nxt,qd=project(raw,np.eye(4))
        steps.append((it.copy(),J.copy(),float(np.mean(resid**2)),B.copy(),qd))
        flags.append(clip);it=nxt
    V=steps[1][0]; J=steps[1][1]; rawvar=steps[1][2]
    sigma=np.clip(rawvar,.05,20.)
    cov,cclip,cmin,cmax=spectral(sigma*J,1e-5,1e8)
    pd.update({'global_loss':auditloss,'global_gap':gap,'gram_clip':sum(flags),'cov_clip':cclip,
        'var_clip':int(rawvar!=sigma),'gram_min':float(np.linalg.eigvalsh(steps[1][3]).min()),
        'pilot_other_face':int(np.max(AK@pilot-BK)>-1e-6),
        'U_other_face':int(np.max(AK@it-BK)>-1e-6)})
    # The exact-main truth score is not used anywhere in fitting.
    return it,cov,pilot,V,pd

def preupdate(u,S,mu,tau,T):
    v=S[3,3];b=T*tau/(v+T*tau) if tau>0 else 0.
    d=mu+b*(u[3]-mu); a=S[:3,3]/v; Sc=S[:3,:3]-np.outer(S[:3,3],S[3,:3])/v
    q=u.copy();q[3]=d;q[:3]+=a*(d-u[3])
    C=np.empty((4,4));C[:3,:3]=Sc+b*v*np.outer(a,a)
    C[:3,3]=b*v*a;C[3,:3]=b*v*a;C[3,3]=b*v
    return q,C,b,Sc

def _final_row_impl(u,S,mu,tau,T,metric='joint'):
    q,C,b,Sc=preupdate(u,S,mu,tau,T)
    if metric=='targetonly':q=u.copy();q[3]=mu+b*(u[3]-mu)
    if metric!='joint':x,dd=project(q,S,AT,BT)
    elif b==0:
        # D is fixed exactly; metric is the conditional private covariance.
        x=q.copy();xp,dd=project(q[:3],Sc,AT[:,:3],BT-AT[:,3]*mu);x[:3]=xp
    else:x,dd=project(q,C,AT,BT)
    dd.update({'b':b,'mu':mu,'tau':tau,'target_projection_shift':float(x[3]-q[3]),
        'row_active':int(abs(ROW@x-1)<2e-6),'other_active':int(np.max(AK@x-BK)>-2e-6)})
    return x,q,dd

def strength(x,s2,kind):
    if kind=='mom':return float(np.clip(np.mean(x),.01,.58)),max(0.,float(np.var(x)-np.mean(s2)))
    # Profile a scalar dispersion over a fixed grid plus each local bracket.
    upper=max(1.,float(np.var(x)*4));grid=np.r_[0.,np.geomspace(1e-10,upper,65)]
    def crit(tau,details=False):
        b=tau/(tau+s2)
        if kind=='mml':
            w=1/(tau+s2);mu=float(np.clip(np.sum(w*x)/np.sum(w),.01,.58))
            val=float(np.sum(np.log(tau+s2)+(x-mu)**2/(tau+s2)))
        else:
            rawmu=np.mean(x);mu=float(np.clip(rawmu,.01,.58))
            deriv=b+(1-b)*(float(.01<rawmu<.58)/len(x))
            q=mu+b*(x-mu);val=float(np.sum((q-x)**2+2*s2*deriv-s2))
        return (mu,val) if details else val
    vals=np.array([crit(z) for z in grid]);choices=[(vals[0],0.),(vals[-1],grid[-1])]
    for j in range(1,len(grid)-1):
        if vals[j]<=vals[j-1] and vals[j]<=vals[j+1]:
            rr=minimize_scalar(crit,bounds=(grid[j-1],grid[j+1]),method='bounded',options={'xatol':1e-11})
            choices.append((float(rr.fun),float(rr.x)))
    val,tau=min(choices);return crit(tau,True)[0],tau

def grouped(U,S,labels,T,kind='mom',metric='joint'):
    out=U.copy();qall=U.copy();diag=[]
    for g in np.unique(labels):
        idx=np.flatnonzero(labels==g);mu,tau=strength(U[idx,3],S[idx,3,3]/T,kind)
        for i in idx:
            out[i],qall[i],dd=final_row(U[i],S[i],mu,tau,T,metric);diag.append(dd)
    return out,qall,diag

def mixture(U,S,T):
    x=U[:,3];s2=S[:,3,3]/T;n=len(x);best=None
    for k in (1,2,3):
        for tau in (0.,.01**2,.025**2,.05**2,.1**2,.2**2):
            means=np.quantile(x,np.linspace(.15,.85,k));weights=np.ones(k)/k
            for it in range(80):
                logd=-.5*((x[:,None]-means)**2/(s2[:,None]+tau)+np.log(2*np.pi*(s2[:,None]+tau)))+np.log(np.maximum(weights,1e-12))
                norm=logsumexp(logd,axis=1);resp=np.exp(logd-norm[:,None]);old=means.copy()
                weights=np.maximum(resp.mean(0),1e-8);weights/=weights.sum()
                w=resp/(s2[:,None]+tau);means=np.clip((w*x[:,None]).sum(0)/w.sum(0),.01,.58)
                if np.max(abs(means-old))<1e-8:break
            logd=-.5*((x[:,None]-means)**2/(s2[:,None]+tau)+np.log(2*np.pi*(s2[:,None]+tau)))+np.log(np.maximum(weights,1e-12))
            norm=logsumexp(logd,axis=1);resp=np.exp(logd-norm[:,None]);bic=-2*norm.sum()+(2*k-1+int(tau>0))*np.log(n)
            if best is None or bic<best[0]:best=(float(bic),k,tau,means.copy(),resp.copy())
    bic,k,tau,means,resp=best
    shrink=tau/(s2+tau);post=means[None,:]+shrink[:,None]*(x[:,None]-means[None,:])
    d=(resp*post).sum(1);var=(resp*(shrink[:,None]*s2[:,None]+(post-d[:,None])**2)).sum(1)
    out=U.copy();diag=[]
    for i in range(n):
        # Posterior-moment projection; a Gaussian-mixture working approximation.
        b=var[i]/s2[i]
        q,C,_,Sc=preupdate(U[i],S[i],float(d[i]),0.,T);q[3]=d[i]
        a=S[i,:3,3]/S[i,3,3];C[:3,:3]=Sc+b*S[i,3,3]*np.outer(a,a)
        C[:3,3]=b*S[i,3,3]*a;C[3,:3]=C[:3,3];C[3,3]=b*S[i,3,3]
        if b<1e-12:
            out[i]=q;out[i,:3],dd=project(q[:3],Sc,AT[:,:3],BT-AT[:,3]*d[i])
        else:out[i],dd=project(q,C,AT,BT)
        diag.append(dd)
    return out,{'k':k,'tau':tau,'bic':bic}


# Numerical guards implement the existing protected-domain contract; objective,
# scoring, MOM and final convex criteria remain those in the source snapshot.
import guard_support as guard
_active_mu=None
def features(theta,y,f):
    guard.validate_inputs(y,f)
    x,rec,_=guard.repair(theta,A3,B3,[.2,.2,.3],limit=1e-8,label='features')
    ll,z=_features_kernel(x,y,f)
    guard.filter_event(x,y,f,ll,'features',rec)
    if not np.isfinite(z).all():raise RuntimeError('nonfinite filter derivative')
    return ll,z

def profile(theta,y,f,start,end):
    guard.validate_inputs(y,f)
    x,rec,_=guard.repair(theta,A3,B3,[.2,.2,.3],limit=1e-8,label='pilot_trial')
    ll,_=_features_kernel(x,y,f)
    guard.filter_event(x,y,f,ll,'profile',rec)
    val,g,m=_profile_kernel(x,y,f,start,end)
    if not np.isfinite(val) or not np.isfinite(g).all():raise RuntimeError('nonfinite pilot loss/gradient')
    return val,g,m

def project(q,C,A=None,b=None):
    A=AK if A is None else np.asarray(A);b=BK if b is None else np.asarray(b)
    x,info=_project_impl(q,C,A,b)
    formal=None
    if len(q)==4:anchor=np.array([.2,.2,-.5,.3])
    elif _active_mu is not None and np.array_equal(A,AT[:,:3]):
        anchor=np.array([.1,.1,-.5])
        ar,br=guard.rational_domain(AT,BT)
        formal=([r[:3] for r in ar],[h-r[3]*guard.ex.rat(_active_mu) for r,h in zip(ar,br)])
    else:anchor=np.array([.2,.2,.3])
    x,rep,(ar,br)=guard.repair(x,A,b,anchor,formal=formal,label='projection_output')
    info['rounding_repair_linf']=rep['repair_linf']
    # Initial-point projection only needs feasibility. All statistical update QPs get exact certificates.
    if guard.STATE['context'].get('stage','').startswith(('scoring','final')):
        info.update(guard.certify_projection(np.asarray(q),np.asarray(C),x,ar,br,'projection'))
    return x,info

def optimize_cls(y,f,start,end,starts,feasible=False):
    guard.STATE['context']['stage']='pilot'
    A=A3 if not feasible else np.vstack([A3,np.ones(3)])
    b=B3 if not feasible else np.r_[B3,1.]
    cons={'type':'ineq','fun':lambda x:b-A@x,'jac':lambda x:-A}
    results=[];attempts=[]
    for k,s in enumerate(starts):
        x0,_=project(np.array(s,dtype=float),np.eye(3),A,b)
        try:
            rr=minimize(lambda x:profile(x,y,f,start,end)[:2],x0,jac=True,method='SLSQP',constraints=[cons],options={'ftol':1e-11,'maxiter':250})
            # Do not credit a failure return or an infeasible return as success.
            x,rep,_=guard.repair(rr.x,A,b,[.2,.2,.3],limit=1e-8,label='pilot_return')
            val,grad,m=profile(x,y,f,start,end)
            active=np.flatnonzero(np.abs(A@x-b)<2e-6)
            mult,_=nnls(A[active].T,-grad,maxiter=500) if len(active) else (np.array([]),0.)
            kkt=float(np.linalg.norm(grad+A[active].T@mult)) if len(active) else float(np.linalg.norm(grad))
            ok=bool(rr.success) and kkt<2e-5
            attempts.append({'start':k,'success':bool(rr.success),'accepted':ok,'kkt':kkt,'nfev':int(rr.nfev),'message':str(rr.message)})
            if ok:results.append((float(val),x,m,kkt,int(rr.nit)))
        except guard.InadmissibleTrial as e:attempts.append({'start':k,'accepted':False,'blocked':str(e)})
    if not results:raise RuntimeError('all pilot starts rejected; no certified numerical candidate')
    val,x,m,kkt,nit=min(results,key=lambda z:z[0]);eta=np.array([x[0],x[1],m,x[2]])
    eta,rep,_=guard.repair(eta,AK,BK,[.2,.2,-.5,.3],limit=1e-8,label='pilot_eta')
    return eta,{'loss':val,'success':True,'kkt':kkt,'nit':nit,'attempts':attempts,'nfev':sum(a.get('nfev',0) for a in attempts),'starts':len(results),'global_gap_status':'requires_independent_lower_bound'}

def final_row(u,S,mu,tau,T,metric='joint'):
    global _active_mu
    guard.STATE['context']['stage']='final';_active_mu=mu
    try:x,q,diag=_final_row_impl(u,S,mu,tau,T,metric)
    finally:_active_mu=None
    anchor=[.1,.1,-.5,mu] if tau==0 else [.2,.2,-.5,.3]
    x,rep,_=guard.repair(x,AT,BT,anchor,limit=1e-8,label='final_full_domain')
    diag['full_domain_repair_linf']=rep['repair_linf']
    if tau==0:assert x[3]==mu
    return x,q,diag

