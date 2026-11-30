"""Frozen finite-N Gaussian checks. No dynamic simulation or oracle estimator.
Run from any directory with Python, numpy, scipy. Outputs beside this script.
Conditional positive-part integration retains the actual same-sample MOM.
"""
from pathlib import Path
import json,hashlib,csv,time
import numpy as np
from scipy.special import ndtr
from scipy.stats import norm
from scipy.integrate import quad
P=Path(__file__).resolve().parent
protocol=json.loads((P/'protocol.json').read_text())
SQ2PI=np.sqrt(2*np.pi)
def moments(z):
    z=np.asarray(z);p=ndtr(-z);phi=np.exp(-z*z/2)/SQ2PI
    return p,phi-z*p,(1+z*z)*p-z*phi
def constants(f,z):
    v,om,ch,a=[np.asarray(f[k],float) for k in ['v','omega','chi','a']]
    aa=a.mean();nu=np.sqrt(np.mean(v*v));t=aa/(np.sqrt(2)*nu)
    m1=aa*ndtr(t)+np.sqrt(2)*nu*np.exp(-t*t/2)/SQ2PI
    m2=(aa*aa+2*nu*nu)*ndtr(t)+aa*np.sqrt(2)*nu*np.exp(-t*t/2)/SQ2PI
    p,g,s=moments(z);rho=ch*ch/om;d=np.mean(ch/np.sqrt(om)*g)
    sq=m2*np.mean(rho*s);cr=-2*m1*np.mean(rho*a*p)
    return dict(CI=sq+cr,CG=d*d*m2,I_square=sq,I_cross=cr,G_square=d*d*m2,G_cross=0.,group_bias=-d*m1,zero=ndtr(-t),D=d,m1=m1,m2=m2)
def check_formulas():
    residuals=[]
    for z in [0,.2,.5,1,2,5]:
        p,g,s=moments(z)
        for power,want in [(0,p),(1,g),(2,s)]:
            got=quad(lambda x:(x-z)**power*np.exp(-x*x/2)/SQ2PI,z,np.inf,epsabs=1e-12)[0]
            residuals.append(abs(got-want))
    f={'v':[1,1],'omega':[2,2],'chi':[.7,.7],'a':[2,2]}
    for z in [0,.5,2]:
        c=constants(f,[z,z]);p,g,s=moments(z);K=.7**2/2
        assert abs(c['CI']-K*(s*c['m2']-4*p*c['m1']))<1e-12
        assert abs(c['CG']-K*g*g*c['m2'])<1e-12
    assert max(residuals)<1e-11
    return dict(max_normal_quadrature_abs_error=max(residuals),common_covariance_reduction=True)
def run():
    start=time.time();checks=check_formulas();rows=[];failures=[]
    count=sum(len(f['z']) for f in protocol['families'])*len(protocol['N'])*2
    crit=norm.ppf(1-.05/(2*count));R=protocol['replications'];batch=protocol['batch']
    for fi,f in enumerate(protocol['families']):
      for ni,N in enumerate(protocol['N']):
        assert N%4==0
        typ=np.repeat([0,1],N//2)
        v=np.asarray(f['v'])[typ];om=np.asarray(f['omega'])[typ];ch=np.asarray(f['chi'])[typ]
        aa=np.asarray(f['a'])[typ]
        signs=np.tile(np.r_[np.ones(N//4),-np.ones(N//4)],2)
        h=signs*np.sqrt(aa)*N**(-.25)
        seed=np.random.SeedSequence([protocol['seed'],fi,N])
        rng=np.random.Generator(np.random.PCG64(seed))
        cols=['I','G','I_cross','I_square','G_cross','G_square','bias','zero','pre_group']
        data=[np.zeros((R,len(cols))) for _ in f['z']]
        for first in range(0,R,batch):
          n=min(batch,R-first);Z=rng.standard_normal((n,N))*np.sqrt(v)
          X=Z+h;center=X.mean(1,keepdims=True);A=((X-center)**2).mean(1)-v.mean()
          S=np.maximum(A,0)[:,None];b=S/(S+v);Q=center-h+b*(X-center)
          k=S*ch/(om+S*(om/v+ch*ch));qbar=Q.mean(1)
          for zi,z in enumerate(f['z']):
            kap=np.asarray(z)[typ]*np.sqrt(om)
            loc=ch*Q-kap;u=loc/np.sqrt(om)
            prob=ndtr(u);phi=np.exp(-u*u/2)/SQ2PI
            m1=np.sqrt(om)*phi+loc*prob
            m2=(om+loc*loc)*prob+loc*np.sqrt(om)*phi
            var=m2-m1*m1
            if np.min(var)<-1e-11:raise ArithmeticError('negative conditional variance')
            mean_delta=-(k*m1).mean(1)
            vx=(k*k*var).sum(1)/(N*N)
            Isq=N*(k*k*m2).mean(1);Icr=-2*N*(k*Q*m1).mean(1)
            Gsq=N*(mean_delta*mean_delta+vx);Gcr=2*N*qbar*mean_delta
            values=np.stack([Icr+Isq,Gcr+Gsq,Icr,Isq,Gcr,Gsq,np.sqrt(N)*(qbar+mean_delta),(S[:,0]==0).astype(float),N*qbar*qbar],axis=1)
            assert np.isfinite(values).all()
            assert np.all(values[S[:,0]==0,:6]==0)
            data[zi][first:first+n]=values
        for zi,z in enumerate(f['z']):
          arr=data[zi];fname=f"{f['name']}_N{N}_z{z[0]:g}_{z[1]:g}.npz"
          np.savez_compressed(P/fname,values=arr,columns=np.array(cols))
          c=constants(f,z);r={'family':f['name'],'N':N,'R':R,'z1':z[0],'z2':z[1],**c,'file':fname}
          for j,col in enumerate(cols):
            mn=float(arr[:,j].mean());se=float(arr[:,j].std(ddof=1)/np.sqrt(R));r[col]=mn;r[col+'_se']=se
            if col in ['I','G']:
              r[col+'_lo95']=mn-1.959963984540054*se;r[col+'_hi95']=mn+1.959963984540054*se
              r[col+'_lo_family']=mn-crit*se;r[col+'_hi_family']=mn+crit*se
          rows.append(r)
        print(f"completed {f['name']} N={N}: {len(f['z'])} cells",flush=True)
    with (P/'results.csv').open('w',newline='',encoding='utf-8') as out:
        writer=csv.DictWriter(out,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    summary={'seconds':time.time()-start,'cells':len(rows),'replications_per_cell':R,'total_conditional_replicates':len(rows)*R,'failures':failures,'checks':checks,'family_comparisons':count,'family_normal_critical':crit,'protocol_sha256':hashlib.sha256((P/'protocol.json').read_bytes()).hexdigest(),'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'rows':rows}
    (P/'summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps({k:summary[k] for k in ['seconds','cells','total_conditional_replicates','checks','family_normal_critical']}),flush=True)
if __name__=='__main__':
    try:run()
    except Exception as e:
        (P/'failure.json').write_text(json.dumps({'type':type(e).__name__,'message':str(e)}))
        raise
