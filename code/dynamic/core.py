"""R17/R18 estimator and credited EB references. No historic data imports."""
from pathlib import Path
import sys, math, itertools
ROOT=Path(__file__).resolve().parent

import numpy as np
from numba import njit
from scipy.optimize import minimize, minimize_scalar, shgo, nnls
from scipy.special import logsumexp

LOW=np.array([.04,.04,-4.,.12]); HIGH=np.array([.64,.60,1.5,.66])
EYE=np.eye(4); ROW=np.array([1.,1.,0.,1.])
AK=np.vstack([EYE,-EYE,[1.,1.,0.,0.],[1.,1.,0.,.45]])
BK=np.r_[HIGH,-LOW,.88,.92]
AT=np.vstack([AK,ROW]); BT=np.r_[BK,1.]
P=np.array([0,1,2]); TH=np.array([0,1,3])
ATH=AK[:,TH]; BTH=BK.copy()
# m rows disappear when profiling. Use only genuine theta constraints.
THIDX=np.array([0,1,3,4,5,7,8,9])
A3=ATH[THIDX]; B3=BTH[THIDX]

@njit(cache=True)
def features(theta,y,f):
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
def profile(theta,y,f,start,end):
    ll,t=features(theta,y,f); residual=np.log(y[1:])-ll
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

def project(q,C,A=AK,b=BK):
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

def optimize_cls(y,f,start,end,starts,feasible=False):
    A=A3; b=B3
    if feasible:A=np.vstack([A,np.ones(3)]);b=np.r_[b,1.]
    cons={'type':'ineq','fun':lambda x:b-A@x,'jac':lambda x:-A}
    trial={'count':0,'max_K_violation':-float('inf')}
    def fun(x):
        trial['count']+=1
        trial['max_K_violation']=max(trial['max_K_violation'],float(np.max(A3@x-B3)))
        return profile(x,y,f,start,end)[:2]
    results=[]
    for s in starts:
        x0=np.array(s,dtype=float)
        # Deterministic starting feasibility projection is independent of truth.
        x0,_=project(x0,np.eye(3),A,b)
        rr=minimize(fun,x0,jac=True,method='SLSQP',bounds=list(zip(LOW[TH],HIGH[TH])),constraints=[cons],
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
    return eta,{'loss':float(val),'success':bool(rr.success),'kkt':kkt,'nfev':int(sum(r.nfev for r in results)),'nit':int(rr.nit),'starts':len(results),'trial_evaluations':trial['count'],'trial_max_K_violation':trial['max_K_violation']}

STARTS=[np.array(x) for x in itertools.product([.12,.32,.54],[.14,.36],[.24,.50])]

def fit_carrier(y,f,T,audit_global=False):
    n0=int(T**.75); L=T+n0
    pilot,pd=optimize_cls(y[:n0+1],f[:n0],0,n0,STARTS)
    gap=0.; auditloss=np.nan
    if audit_global:
        yy=y[:n0+1];ff=f[:n0]
        fun=lambda x:profile(x,yy,ff,0,n0)[0]
        gg=shgo(fun,[(.04,.64),(.04,.60),(.12,.66)],
            constraints=[{'type':'ineq','fun':lambda x:B3-A3@x,'jac':lambda x:-A3}],
            n=128,iters=2,sampling_method='sobol',
            minimizer_kwargs={'method':'SLSQP','jac':lambda x:profile(x,yy,ff,0,n0)[1],
                'options':{'ftol':1e-11,'maxiter':250}})
        if gg.success:
            auditloss=float(gg.fun);gap=max(0.,pd['loss']-auditloss)
        else:pd['shgo_failed']=True
    it=pilot; steps=[]; flags=[]
    for stage in range(2):
        ll,F=features(it[TH],y,f); F=F[n0:];resid=np.log(y[n0+1:])-ll[n0:]-it[2]
        B=F.T@F/T;Bc,clip,gmin,gmax=spectral(B,1e-7,1e4)
        J=np.linalg.inv(Bc);raw=it+J@(F.T@resid/T)
        nxt,qd=project(raw,np.eye(4))
        steps.append((it.copy(),J.copy(),float(np.mean(resid**2)),B.copy(),qd))
        flags.append(clip);it=nxt
    V=steps[1][0]; J=steps[1][1]; rawvar=steps[1][2]
    sigma=np.clip(rawvar,.001,.2)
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

def final_row(u,S,mu,tau,T,metric='joint'):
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
    if kind=='mom':return float(np.clip(np.mean(x),.18,.58)),max(0.,float(np.var(x)-np.mean(s2)))
    # Profile a scalar dispersion over a fixed grid plus each local bracket.
    upper=max(1.,float(np.var(x)*4));grid=np.r_[0.,np.geomspace(1e-10,upper,65)]
    def crit(tau,details=False):
        b=tau/(tau+s2)
        if kind=='mml':
            w=1/(tau+s2);mu=float(np.clip(np.sum(w*x)/np.sum(w),.18,.58))
            val=float(np.sum(np.log(tau+s2)+(x-mu)**2/(tau+s2)))
        else:
            rawmu=np.mean(x);mu=float(np.clip(rawmu,.18,.58))
            deriv=b+(1-b)*(float(.18<rawmu<.58)/len(x))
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
                w=resp/(s2[:,None]+tau);means=np.clip((w*x[:,None]).sum(0)/w.sum(0),.18,.58)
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
