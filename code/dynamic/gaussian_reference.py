"""Same local MOM and exact conditional Gaussian nuisance moments; no code substitution."""
from pathlib import Path
import sys,os,json,math,csv
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS']:os.environ[k]='1'
import numpy as np
from scipy.special import ndtr
ROOT=Path(__file__).resolve().parent
def main():
    p=json.loads((ROOT/'protocol.json').read_text());base=json.loads((ROOT/'population_certificate.json').read_text())['cases']
    vv=np.array([np.mean(x['v']) for x in base]);ww=np.array([np.mean(x['omega']) for x in base]);cc=np.array([np.mean(x['chi']) for x in base])
    nu=p['nu'];a=p['a'];c=a/nu;phi=math.exp(-c*c/4)/math.sqrt(2*math.pi);Phi=ndtr(c/math.sqrt(2))
    m1=nu*(c*Phi+math.sqrt(2)*phi);m2=nu**2*((c*c+2)*Phi+math.sqrt(2)*c*phi)
    rho=np.mean(cc*cc/ww);D=np.mean(cc/np.sqrt(2*np.pi*ww));vbar=vv.mean()
    constants={'CI':rho*m2/2-rho*a*m1,'CG':D*D*m2,'I_cross':-rho*a*m1,'I_square':rho*m2/2,'G_cross':0.,'G_square':D*D*m2,'pre_group':vbar,'post_group':vbar+D*D*m2,'bias':-D*m1,'zero':ndtr(-c/math.sqrt(2)),'Dstar':D,'m1':m1,'m2':m2,'vbar':vbar}
    (ROOT/'theory_constants.json').write_text(json.dumps(constants,indent=2))
    result=[]
    for N in p['N']:
        rng=np.random.default_rng(np.random.SeedSequence([p['gaussian_seed_root'],N]));typ=np.arange(N)%2
        v=vv[typ];w=ww[typ];chi=cc[typ];h=np.where((np.arange(N)//2)%2==0,1.,-1.)*math.sqrt(a)*N**(-.25)
        samples=[];reps=p['gaussian_reference']['replications']
        for start in range(0,reps,512):
            Z=rng.normal(size=(min(512,reps-start),N))*np.sqrt(v);X=Z+h;mean=X.mean(1,keepdims=True)
            S=np.maximum(0.,np.mean((X-mean)**2,axis=1,keepdims=True)-v.mean());b=S/(S+v)
            Q=mean-h+b*(X-mean);k=S*chi/(w+S*(w/v+chi*chi));t=chi*Q/np.sqrt(w)
            ph=np.exp(-t*t/2)/math.sqrt(2*math.pi);PH=ndtr(t)
            e1=np.sqrt(w)*ph+chi*Q*PH;e2=(w+(chi*Q)**2)*PH+chi*Q*np.sqrt(w)*ph
            meanD=(-k*e1).mean(1);varD=np.maximum(0.,k*k*(e2-e1*e1)).sum(1)/N**2
            ic=-2*N*np.mean(Q*k*e1,axis=1);ii=N*np.mean(k*k*e2,axis=1)
            gc=2*N*Q.mean(1)*meanD;gg=N*(meanD*meanD+varD)
            ip=N*np.mean(Q*Q,axis=1);gp=N*Q.mean(1)**2
            samples.append(np.c_[ip,ip+ic+ii,ic+ii,ic,ii,gp,gp+gc+gg,gc+gg,gc,gg,np.sqrt(N)*Q.mean(1),np.sqrt(N)*(Q.mean(1)+meanD),np.sqrt(N)*meanD,(S[:,0]==0)])
        X=np.vstack(samples);keys=['ind_pre','ind_post','ind_delta','ind_cross','ind_square','grp_pre','grp_post','grp_delta','grp_cross','grp_square','pre_bias','post_bias','shift','zero']
        row={'N':N,'replications':reps}
        for j,key in enumerate(keys):row[key]=X[:,j].mean();row[key+'_se']=X[:,j].std(ddof=1)/math.sqrt(reps)
        result.append(row);print(json.dumps(row),flush=True)
    with (ROOT/'gaussian_reference.csv').open('w',newline='',encoding='utf-8') as f:
        wri=csv.DictWriter(f,fieldnames=result[0]);wri.writeheader();wri.writerows(result)
    (ROOT/'gaussian_reference.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':main()
