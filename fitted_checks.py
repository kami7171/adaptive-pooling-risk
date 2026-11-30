from pathlib import Path
import csv,numpy as np
def verify(root,tolerance=2e-10):
    base=Path(root)/'saved/dynamic'
    def ledger(name):
        with (base/name).open(encoding='utf-8-sig') as f:return {(int(r['N']),int(r['T']),int(r['rep'])):r for r in csv.DictReader(f)}
    gold=ledger('panel_results.csv');parts=ledger('panel_decomposition.csv');err=0.;n=0
    for N in [64,256]:
        for T in [2048,8192]:
            with np.load(base/'fits'/f'N{N}_T{T}.npz') as a:
                post,pre,p,truth,u=(a[k][:,:,3] for k in ['post','q','P','truth','U'])
                v=a['M'][:,:,3,3];mu=a['mu'][:,None];tau=a['tau'][:,None]
                b=(T*tau)/(v+T*tau);assert pre.shape==(512,N)
                if np.max(abs(mu+b*(u-mu)-pre))>2e-14:raise ValueError('MOM mismatch')
                if np.max(abs(pre-p))>2e-14:raise ValueError('Target unexpectedly clipped')
                d=post-pre;e=pre-truth
                for loss,ee,dd in [('ind',e,d),('grp',e.mean(1)[:,None],d.mean(1)[:,None])]:
                    vals={'cross':2*N*T*(ee*dd).mean(1),'square':N*T*(dd**2).mean(1),'joint':N*T*((ee+dd)**2).mean(1),'P':N*T*(ee**2).mean(1)}
                    for k,val in vals.items():
                        src=parts if k in ['cross','square'] else gold
                        expect=[float(src[N,T,r][loss+'_'+k]) for r in range(512)]
                        err=max(err,float(np.max(abs(val-expect))))
                n+=pre.size
    if err>tolerance:raise ValueError(err)
    return dict(panels=len(gold),receiver_fits=n,max_abs_vs_ledger=err,weights_and_clipping_checked=True)

