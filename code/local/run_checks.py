from pathlib import Path
import numpy as np
from scipy.special import ndtr
from scipy.stats import ncx2
import json,csv,time,hashlib
P=Path(__file__).resolve().parent;cfg=json.loads((P/'protocol.json').read_text())
def stats(x):return float(np.mean(x)),float(np.std(x,ddof=1)/np.sqrt(len(x)))
def sqrtm(A):
    w,u=np.linalg.eigh(A);assert w.min()>-1e-12
    return (u*np.sqrt(np.maximum(w,0)))@u.T
def moments(m,v=1):
    t=m/(np.sqrt(2)*v);pdf=np.exp(-t*t/2)/np.sqrt(2*np.pi)
    return m*ndtr(t)+np.sqrt(2)*v*pdf,(m*m+2*v*v)*ndtr(t)+m*np.sqrt(2)*v*pdf
def constants(alpha,a,b,v=1,om=1,chi=1):
    m1,m2=moments(alpha-a,v)
    return chi**2*m2/(2*om)-chi*(chi*(alpha+a)+b)*m1/om,chi**2*m2/(2*np.pi*om)-chi*(chi*a+b)*m1/om
def writecsv(name,rows):
    with (P/name).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def run_gaussian():
    begin=time.time();results=[];fail=[];R=cfg['replications'];v,om,chi=cfg['v'],cfg['omega'],cfg['chi']
    cols=['I_cond','I_direct','G_stein','G_direct','G_square','G_cross','pre_I','post_I','pre_G','post_G','aux_P','aux_J','zero','sqrtN_S','active','I_pair_check','G_pair_check']
    for N in cfg['N']:
        rng=np.random.Generator(np.random.PCG64(np.random.SeedSequence([cfg['seed'],N])))
        arrays={(al,c['name']):np.zeros((R,len(cols))) for al in cfg['alpha'] for c in cfg['cases']};diag={key:[0.,0.] for key in arrays}
        for start in range(0,R,cfg['batch']):
            B=min(cfg['batch'],R-start);F=rng.standard_normal((B,1,2));E=rng.standard_normal((B,N,2))
            for case in cfg['cases']:
                K=np.array(case['Lambda']);a,b,d=K[0,0],K[0,1],K[1,1];t=N**(-.5)
                cov=np.diag([v,om])-t*K;assert np.linalg.eigvalsh(cov).min()>0
                W=F@sqrtm(t*K).T+E@sqrtm(cov).T;X,G=W[:,:,0],W[:,:,1]
                xb=X.mean(1,keepdims=True);xr=X-xb
                AN=v/N+(1-1/N)*t*a;BN=(1-1/N)*t*b
                dn=BN/AN;en=t*b/(v-t*a)
                gm=dn*xb-en*xr;gs2=om-dn*dn*AN-en*en*(v-t*a)*(1-1/N);assert gs2>0
                gs=np.sqrt(gs2)
                for al in cfg['alpha']:
                    key=(al,case['name']);h=np.r_[np.ones(N//2),-np.ones(N//2)]*np.sqrt(al)*N**(-.25)
                    U=X+h;uc=U.mean(1,keepdims=True);res=U-uc
                    S=np.maximum((res*res).mean(1,keepdims=True)-v,0);weight=S/(S+v);tau=v*weight
                    Q=uc-h+weight*res;k=tau*chi/(om+tau*chi*chi)
                    w=G+chi*Q;pos=np.maximum(w,0);r=-k*pos;Y=Q+r
                    lam=pos/(om+tau*chi*chi);pj=G-om*lam;pp=G-np.maximum(G+chi*Q,0)
                    feas=max(float(np.maximum(pj+chi*Y,0).max()),float(np.maximum(pp+chi*Q,0).max()))
                    comp=float(np.abs(lam*(pj+chi*Y)).max());diag[key][0]=max(diag[key][0],feas);diag[key][1]=max(diag[key][1],comp)
                    if feas>1e-10 or comp>1e-9:fail.append({'N':N,'alpha':al,'case':case['name'],'start':start,'feas':feas,'comp':comp})
                    zero=S[:,0]==0;assert np.array_equal(Y[zero],Q[zero]);assert np.array_equal(pj[zero],pp[zero])
                    mu=gm+chi*Q;zz=mu/gs;cdf=ndtr(zz);pdf=np.exp(-zz*zz/2)/np.sqrt(2*np.pi)
                    mpos=gs*pdf+mu*cdf;mpos2=(mu*mu+gs2)*cdf+mu*gs*pdf
                    Icond=N*(-2*Q*k*mpos+k*k*mpos2).mean(1)
                    Idirect=N*(2*Q*r+r*r).mean(1)
                    rb=r.mean(1);qb=Q.mean(1);square=N*rb*rb
                    cross=-2*N*(chi*AN+BN)*(k*(w>0)).mean(1)
                    Gstein=square+cross;Gdirect=square+2*N*qb*rb
                    vals=np.stack([Icond,Idirect,Gstein,Gdirect,square,cross,(Q*Q).mean(1),(Y*Y).mean(1),qb*qb,Y.mean(1)**2,(pp*pp).mean(1),(pj*pj).mean(1),zero.astype(float),np.sqrt(N)*S[:,0],(w>0).mean(1),Idirect-Icond,Gdirect-Gstein],axis=1)
                    assert np.isfinite(vals).all();arrays[key][start:start+B]=vals
        for al in cfg['alpha']:
            for case in cfg['cases']:
                key=(al,case['name']);arr=arrays[key];a,b=case['Lambda'][0];CI,CG=constants(al,a,b,v,om,chi)
                fn=f"{case['name']}_alpha{al:g}_N{N}.npz";np.savez_compressed(P/fn,values=arr,columns=np.array(cols))
                row={'case':case['name'],'alpha':al,'N':N,'R':R,'a':a,'b':b,'d':case['Lambda'][1][1],'CI_limit':CI,'CG_limit':CG,'zero_limit':float(ndtr((a-al)/(np.sqrt(2)*v))),'pre_group_exact':v/N+(1-1/N)*a/np.sqrt(N),'max_feasibility':diag[key][0],'max_complementarity':diag[key][1],'file':fn}
                for j,col in enumerate(cols):
                    mn,se=stats(arr[:,j]);row[col]=mn;row[col+'_se']=se
                    if col in ['I_cond','G_stein']:row[col+'_lo95']=mn-1.95996398454*se;row[col+'_hi95']=mn+1.95996398454*se
                results.append(row)
        writecsv('results.csv',results);print(f'completed N={N}: 8 cells',flush=True)
    fixed=[]
    for common in [.05,.1]:
        for N in cfg['N']:
            for al in cfg['alpha']:
                q=v-common;energy=al*np.sqrt(N);tail=float(ncx2.sf(N*v/q,N-1,energy/q))
                fixed.append({'common_target_variance':common,'N':N,'alpha':al,'prob_positive_MOM':tail,'group_P_risk':common+(v-common)/N})
    writecsv('fixed_correlation.csv',fixed)
    ans={'seconds':time.time()-begin,'cells':len(results),'replications':R,'failures':fail,'rows':results,'numpy':np.__version__,'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'protocol_sha256':hashlib.sha256((P/'protocol.json').read_bytes()).hexdigest()}
    (P/'summary.json').write_text(json.dumps(ans,indent=2));print(json.dumps({'seconds':ans['seconds'],'cells':len(results),'failures':fail}),flush=True)
def run_dynamic_population():
    dc=cfg['dynamic_population']; rng=np.random.default_rng(dc['seed']);B,L=dc['blocks'],dc['length'];base=json.loads((P/'existing_population_certificate.json').read_text())['cases'][0]
    gram=np.array(base['gram_point']);gi=np.linalg.inv(gram);sig=np.mean(base['sigma2']);v=np.mean(base['v']);om=np.mean(base['omega']);chi=np.mean(base['chi'])
    transform=np.stack([gi[3],gi[0]+gi[1]-(chi-1)*gi[3]])
    state=np.ones((B,2));obs=state.copy();der=np.zeros((B,2,3));acc=np.zeros((B,3));marg=np.zeros((B,3))
    for t in range(dc['burn']+L):
        src=1+dc['source_amplitude']*rng.choice([-1.,1.],(B,1))
        new=.25*state+.25*obs+.5*src
        der=.25*der+np.stack([state-1,obs-1,np.broadcast_to(src-1,state.shape)],axis=2)
        feat=np.concatenate([der[:,:,:2]/new[:,:,None],np.ones((B,2,1)),der[:,:,2:]/new[:,:,None]],axis=2)
        if t>=dc['burn']:
            z=feat@transform.T
            acc+=sig*np.stack([z[:,0,0]*z[:,1,0],.5*(z[:,0,0]*z[:,1,1]+z[:,0,1]*z[:,1,0]),z[:,0,1]*z[:,1,1]],axis=1)
            marg+=sig*np.stack([(z[:,:,0]**2).mean(1),(z[:,:,0]*z[:,:,1]).mean(1),(z[:,:,1]**2).mean(1)],axis=1)
        obs=new*(1+dc['receiver_amplitude']*rng.choice([-1.,1.],(B,2)));state=new
    acc/=L;marg/=L;np.savez_compressed(P/'dynamic_population_blocks.npz',cross=acc,marginal=marg)
    estimate=acc.mean(0);se=acc.std(0,ddof=1)/np.sqrt(B);a,b,d=estimate;alignment=chi*acc[:,0]+acc[:,1]
    ans={'status':'population Monte Carlo diagnostic, not rigorous covariance enclosure or complete dynamic risk simulation','blocks':B,'length':L,'burn':dc['burn'],'base':{'v':v,'omega':om,'chi':chi,'sigma2':sig},'Lambda_point':[[a,b],[b,d]],'cross_mean':estimate.tolist(),'cross_MCSE':se.tolist(),'cross_covariance_of_mean':(np.cov(acc,rowvar=False)/B).tolist(),'alignment_mean_MCSE':stats(alignment),'marginal_mean':marg.mean(0).tolist(),'marginal_MCSE':(marg.std(0,ddof=1)/np.sqrt(B)).tolist(),'limit_predictions':[{'alpha':al,'CI_CG_point':constants(al,a,b,v,om,chi)} for al in [0.,2*v]],'eigenvalues_point':np.linalg.eigvalsh([[a,b],[b,d]]).tolist()}
    (P/'dynamic_population.json').write_text(json.dumps(ans,indent=2));print(json.dumps(ans,indent=2),flush=True)
if __name__=='__main__':
    try:run_gaussian();run_dynamic_population()
    except Exception as e:
        (P/'failure.json').write_text(json.dumps({'type':type(e).__name__,'error':str(e)}));raise
