"""Bounded checks in the existing local Gaussian experiment; no finite-T oracle claim."""
from pathlib import Path
import json, csv, hashlib, time
import numpy as np
from scipy.special import ndtr
from scipy.stats import norm
from prior_reference import constants, check_formulas

P=Path(__file__).resolve().parent
cfg=json.loads((P/'protocol.json').read_text())
SQ2PI=np.sqrt(2*np.pi)

def run():
    start=time.time(); base=cfg['base']; C=constants(base,cfg['z'])
    vg,og,cg,ag=[np.asarray(base[k],float) for k in ['v','omega','chi','a']]
    lam=cg/np.sqrt(og)/SQ2PI
    rows=[]; max_identity=0.; max_reflection=0.; failures=[]
    R=cfg['replications']; count=len(cfg['N'])*len(cfg['cases'])*2
    crit=float(norm.ppf(1-.05/(2*count)))
    cols=['I','G','I_comp','I_scaled_critical','I_square','I_cross','I_constant_cross',
          'I_linear_cross','I_cross_remainder','G_square','G_cross','strength',
          'zero','group_bias','pre_group','alignment','reflection_remainder']
    for N in cfg['N']:
        typ=np.repeat([0,1],N//2)
        v,om,ch=vg[typ],og[typ],cg[typ]
        signs=np.tile(np.r_[np.ones(N//4),-np.ones(N//4)],2)
        rng=np.random.Generator(np.random.PCG64(np.random.SeedSequence([cfg['seed'],N])))
        setups=[]
        for case in cfg['cases']:
            mg=np.array([case['offset'],-case['offset']])*N**(-.5 if case['regime']=='root' else -.25)
            rem=ag/np.sqrt(N)-mg*mg
            assert np.min(rem)>=0
            h=mg[typ]+signs*np.sqrt(rem[typ])
            assert abs(h.mean())<1e-14
            for g in [0,1]:
                assert abs(h[typ==g].mean()-mg[g])<1e-14
                assert abs(np.sqrt(N)*np.mean(h[typ==g]**2)-ag[g])<1e-12
            setups.append((case,mg,h,float(np.mean(lam*mg)),np.zeros((R,len(cols)))))
        for startrep in range(0,R,cfg['batch']):
            nr=min(cfg['batch'],R-startrep)
            Z=rng.standard_normal((nr,N))*np.sqrt(v)
            zg=np.stack([Z[:,:N//2].mean(1),Z[:,N//2:].mean(1)],axis=1)
            zbar=Z.mean(1); Zref=Z-2*zg[:,typ]
            for case,mg,h,L,arr in setups:
                X=Z+h; center=X.mean(1,keepdims=True)
                A=((X-center)**2).mean(1)-v.mean(); S=np.maximum(A,0)[:,None]
                b=S/(S+v); Q=center-h+b*(X-center)
                k=S*ch/(om+S*(om/v+ch*ch)); qbar=Q.mean(1)
                qg=np.stack([Q[:,:N//2].mean(1),Q[:,N//2:].mean(1)],axis=1)
                bg=S/(S+vg); kg=S*cg/(og+S*(og/vg+cg*cg))
                identity=-(1-bg)*mg+zbar[:,None]+bg*(zg-zbar[:,None])
                max_identity=max(max_identity,float(np.max(np.abs(qg-identity))))
                Xr=Zref+h; Ar=((Xr-Xr.mean(1,keepdims=True))**2).mean(1)-v.mean()
                diff=4*np.mean(mg*(zg-zbar[:,None]),axis=1)
                max_reflection=max(max_reflection,float(np.max(np.abs(A-Ar-diff))))
                u=ch*Q/np.sqrt(om); prob=ndtr(u); phi=np.exp(-u*u/2)/SQ2PI
                mone=np.sqrt(om)*phi+ch*Q*prob
                mtwo=(om+ch*ch*Q*Q)*prob+ch*Q*np.sqrt(om)*phi
                var=mtwo-mone*mone
                if np.min(var)<-1e-11: raise ArithmeticError('negative conditional variance')
                mean_delta=-(k*mone).mean(1)
                conditional_var=(k*k*var).sum(1)/(N*N)
                Isq=N*(k*k*mtwo).mean(1); Icross=-2*N*(k*Q*mone).mean(1)
                Iconst=-2*N*np.mean(kg*qg*(np.sqrt(og)/SQ2PI),axis=1)
                Ilinear=-N*(k*ch*Q*Q).mean(1)
                Gsq=N*(mean_delta*mean_delta+conditional_var)
                Gcross=2*N*qbar*mean_delta
                align=2*N*S[:,0]*L
                values=np.stack([Isq+Icross,Gsq+Gcross,Isq+Icross-align,
                    (Isq+Icross)/N**.25,Isq,Icross,Iconst,Ilinear,
                    Icross-Iconst-Ilinear,Gsq,Gcross,np.sqrt(N)*S[:,0],
                    (S[:,0]==0).astype(float),np.sqrt(N)*(qbar+mean_delta),N*qbar*qbar,
                    align,Iconst-align],axis=1)
                assert np.isfinite(values).all()
                assert np.all(values[S[:,0]==0,:11]==0)
                arr[startrep:startrep+nr]=values
        for case,mg,h,L,arr in setups:
            fn=f"{case['name']}_N{N}.npz"
            np.savez_compressed(P/fn,values=arr,columns=np.array(cols),h=h,means=mg)
            offset=case['offset']; B=float(.5*(lam[0]-lam[1])*offset)
            row={'case':case['name'],'regime':case['regime'],'N':N,'R':R,'offset':offset,
                 'mean1':mg[0],'mean2':mg[1],'alignment_L':L,'CI_centered':C['CI'],
                 'CG':C['CG'],'root_CI':C['CI']+2*C['m1']*B if case['regime']=='root' else '',
                 'critical_limit':2*C['m1']*B if case['regime']=='critical' else '',
                 'zero_limit':C['zero'],'file':fn}
            for j,col in enumerate(cols):
                mn=float(arr[:,j].mean()); se=float(arr[:,j].std(ddof=1)/np.sqrt(R))
                row[col]=mn; row[col+'_se']=se
                if col in ['I','G','I_comp','I_scaled_critical']:
                    row[col+'_lo95']=mn-1.95996398454*se;row[col+'_hi95']=mn+1.95996398454*se
                if col in ['I','G']:
                    row[col+'_lo_family']=mn-crit*se;row[col+'_hi_family']=mn+crit*se
            rows.append(row)
        print(f'completed N={N}: all five configurations',flush=True)
    with (P/'results.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    checks=check_formulas();checks.update(type_mean_identity=max_identity,reflection_identity=max_reflection)
    assert max_identity<1e-11 and max_reflection<1e-11
    summary={'seconds':time.time()-start,'constants':C,'lambda':lam.tolist(),
      'cells':len(rows),'replications_per_cell':R,'family_comparisons':count,'family_critical':crit,
      'checks':checks,'failures':failures,'protocol_sha256':hashlib.sha256((P/'protocol.json').read_bytes()).hexdigest(),
      'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'rows':rows}
    (P/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps({k:summary[k] for k in ['seconds','constants','lambda','checks','failures']}),flush=True)

if __name__=='__main__':
    try:run()
    except Exception as e:
        (P/'failure.json').write_text(json.dumps({'type':type(e).__name__,'message':str(e)}))
        raise
