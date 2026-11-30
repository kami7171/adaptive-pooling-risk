"""Exact stationary moments and rigorous population Gram/covariance enclosures.
No simulated observations or risk outcomes used in selecting the configuration.
"""
from pathlib import Path
from fractions import Fraction as F
from decimal import Decimal as D, Context, ROUND_FLOOR, ROUND_CEILING
from math import comb,nextafter,inf
import json,time,sys,hashlib
import numpy as np
ROOT=Path(__file__).resolve().parent
BETA=GAMMA=F(1,4);COEF=F(1,2);DELTA=F(1,5);ORDER=40
CTX=Context(prec=80);LO=Context(prec=80,rounding=ROUND_FLOOR);HI=Context(prec=80,rounding=ROUND_CEILING)
def lower(x):return nextafter(float(x),-inf)
def upper(x):return nextafter(float(x),inf)
def show(iv):return [lower(iv[0]),upper(iv[1])]
def add(x,y):return x[0]+y[0],x[1]+y[1]
def neg(x):return -x[1],-x[0]
def mul(x,y):
    p=[a*b for a in x for b in y];return min(p),max(p)
def div(x,y):
    assert y[0]>0;return mul(x,(1/y[1],1/y[0]))
def point(x):return (F(x),F(x))
def logfrac(x):
    lo=LO.divide(D(x.numerator),D(x.denominator));hi=HI.divide(D(x.numerator),D(x.denominator))
    return F(CTX.next_minus(CTX.ln(lo))),F(CTX.next_plus(CTX.ln(hi)))
def moments(r):
    M={(0,0,0):F(1)}
    for n in range(1,ORDER+3):
        for j in range(min(2,n)+1):
            for l in range(min(2-j,n-j)+1):
                k=n-j-l;rhs=F(0);diag=F(0)
                for xi in [-1,1]:
                    a=BETA+GAMMA*(1+r*xi)
                    for eps in [-1,1]:
                        e=GAMMA*r*xi+COEF*DELTA*eps
                        for i in range(k+1):
                            coef0=F(comb(k,i),4)*a**i*e**(k-i)
                            for jj in range(j+1):
                                coef1=coef0*comb(j,jj)*BETA**jj
                                for ll in range(l+1):
                                    coef=coef1*comb(l,ll)*BETA**ll*(DELTA*eps)**(l-ll)
                                    key=(i+j-jj,jj,ll)
                                    if key==(k,j,l):diag+=coef
                                    else:rhs+=coef*M[key]
                assert diag<1
                M[k,j,l]=rhs/(1-diag)
    assert M[1,0,0]==0 and M[0,1,0]==0 and M[0,0,1]==0
    return M
def inverse(A):
    n=len(A);x=[list(row)+[F(i==j) for j in range(n)] for i,row in enumerate(A)]
    pivots=[]
    for k in range(n):
        p=x[k][k];assert p>0;pivots.append(p)
        x[k]=[z/p for z in x[k]]
        for i in range(n):
            if i!=k:
                a=x[i][k];x[i]=[v-a*w for v,w in zip(x[i],x[k])]
    return [r[n:] for r in x],pivots
def certify(r):
    start=time.perf_counter();M=moments(r)
    amin=BETA+GAMMA*(1-r);amax=BETA+GAMMA*(1+r)
    lamlo=COEF*(1-DELTA)/(1-amin);lamhi=COEF*(1+DELTA)/(1-amax)
    smax=max(abs(lamlo-1),abs(lamhi-1));assert smax<1
    raw=[{(0,1,0):F(1)},{(1,0,0):1/GAMMA,(0,0,1):-COEF/GAMMA},{(0,0,0):F(1),(1,0,0):F(1)},{(0,0,1):F(1)}]
    ub=[smax/(1-BETA),(smax+COEF*DELTA/(1-BETA))/GAMMA,lamhi,DELTA/(1-BETA)]
    rem=smax**(ORDER+1)*(ORDER+2+(ORDER+1)*smax)/(1-smax)**2
    A=[];err=F(0);den=10**60
    for i in range(4):
        row=[]
        for j in range(4):
            value=F(0)
            for e1,c1 in raw[i].items():
                for e2,c2 in raw[j].items():
                    e=tuple(x+y for x,y in zip(e1,e2))
                    value+=c1*c2*sum(((-1)**k*(k+1)*M[k+e[0],e[1],e[2]] for k in range(ORDER+1)),F(0))
            approx=F(round(value*den),den);row.append(approx)
            err=max(err,abs(value-approx)+ub[i]*ub[j]*rem)
        A.append(row)
    Ai,pivots=inverse(A)
    norm=max(sum(map(abs,row)) for row in Ai);alpha=norm*4*err;assert alpha<1
    inv_error=norm*alpha/(1-alpha)
    lv=logfrac((1+r)/(1-r));lv=div(lv,point(2));sig=mul(lv,lv)
    center=logfrac(1-r*r);center=div(center,point(2))
    SI=[[mul(sig,(x-inv_error,x+inv_error)) for x in row] for row in Ai]
    v=SI[3][3];u=add(SI[0][3],SI[1][3]);chi=add(point(1),div(u,v))
    omega=add(add(add(SI[0][0],SI[1][1]),mul(point(2),SI[0][1])),neg(div(mul(u,u),v)))
    assert v[0]>0 and omega[0]>0 and chi[0]>0
    gmin=1/norm-4*err;gmax=max(sum(map(abs,row)) for row in A)+4*err
    assert gmin>0
    answer={'r':float(r),'delta':float(DELTA),'beta':.25,'gamma':.25,'D':.5,'order':ORDER,'seconds':time.perf_counter()-start,
      'lambda_bounds':show((lamlo,lamhi)),'observation_bounds':show((lamlo*(1-r),lamhi*(1+r))),
      'moment_count':len(M),'series_remainder_upper':upper(rem),'gram_entry_error_upper':upper(err),
      'gram_point':[[float(x) for x in row] for row in A],'gram_eigenvalue_enclosure':[lower(gmin),upper(gmax)],
      'gram_eigenvalues_diagnostic':np.linalg.eigvalsh(np.array(A,dtype=float)).tolist(),
      'inverse_entry_error_upper':upper(inv_error),'neumann_alpha_upper':upper(alpha),
      'sigma2':show(sig),'m':show(center),'covariance_intervals':[[show(z) for z in row] for row in SI],
      'covariance_point':[[float((z[0]+z[1])/2) for z in row] for row in SI],
      'covariance_eigenvalue_enclosure':[lower(sig[0]/gmax),upper(sig[1]/gmin)],
      'v':show(v),'chi':show(chi),'omega':show(omega),
      'method':'exact rational stationary moments; uniform reciprocal-series tail; exact positive Gaussian-elimination pivots; inverse Neumann enclosure; outward Decimal logarithms',
      'uses_monte_carlo':False}
    return answer
if __name__=='__main__':
    cases=[]
    for r in [F(1,10),F(1,5)]:
        ans=certify(r);cases.append(ans);print(json.dumps({k:ans[k] for k in ['r','seconds','v','chi','omega','gram_eigenvalue_enclosure','covariance_eigenvalue_enclosure']}),flush=True)
    result={'scope':'stationary population certificate at base parameters, not finite-T covariance estimation or full-program error certification','cases':cases,'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (ROOT/'population_certificate.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
