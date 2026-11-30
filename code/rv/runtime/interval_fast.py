from pathlib import Path
import json
_RV_CFG=json.loads((Path(__file__).resolve().parent/'protected_domain_config.json').read_text(encoding='utf-8'))
_RV_FLOOR=_RV_CFG['f_star']
_RV_DELTA=_RV_CFG['delta']
"""Outward binary64 intervals, no libm log and no fast-math.
log uses a range-reduced atanh series with an explicit positive remainder bound.
"""
import math
import numpy as np
from numba import njit
@njit(cache=False)
def dn(x):return np.nextafter(x,-np.inf)
@njit(cache=False)
def up(x):return np.nextafter(x,np.inf)
@njit(cache=False)
def add(a,b):return (dn(a[0]+b[0]),up(a[1]+b[1]))
@njit(cache=False)
def sub(a,b):return (dn(a[0]-b[1]),up(a[1]-b[0]))
@njit(cache=False)
def mul(a,b):
 z=(a[0]*b[0],a[0]*b[1],a[1]*b[0],a[1]*b[1]);return (dn(min(z)),up(max(z)))
@njit(cache=False)
def div(a,b):
 assert b[0]>0
 return mul(a,(dn(1/b[1]),up(1/b[0])))
@njit(cache=False)
def sq(a):
 hi=up(max(a[0]*a[0],a[1]*a[1]));lo=0. if a[0]<=0<=a[1] else dn(min(a[0]*a[0],a[1]*a[1]));return(max(0.,lo),hi)
L2_LO=float.fromhex('0x1.62e42fefa39eep-1');L2_HI=float.fromhex('0x1.62e42fefa39f0p-1')
@njit(cache=False)
def logpoint(x):
 assert math.isfinite(x) and x>0
 m,e=math.frexp(x);m*=2;e-=1
 a=max(0.,dn(dn(m-1)/up(m+1)));b=up(up(m-1)/dn(m+1))
 a2=max(0.,dn(a*a));b2=up(b*b);plo=a;phi=b;slo=0.;shi=0.
 for j in range(20):
  k=2*j+1;slo=dn(slo+dn(plo/k));shi=up(shi+up(phi/k));plo=max(0.,dn(plo*a2));phi=up(phi*b2)
 rem=up(phi/dn(41*dn(1-b2)))
 lo=dn(2*slo);hi=up(2*up(shi+rem))
 if e>=0:return (dn(lo+dn(e*L2_LO)),up(hi+up(e*L2_HI)))
 return(dn(lo+dn(e*L2_HI)),up(hi+up(e*L2_LO)))
@njit(cache=False)
def logiv(a):return(logpoint(a[0])[0],logpoint(a[1])[1])
@njit(cache=False)
def residuals(box,y,f,logy,derivative):
 beta=(box[0,0],box[0,1]);gamma=(box[1,0],box[1,1]);d=(box[2,0],box[2,1]);lam=(1.,1.)
 n=len(f);rs=np.empty((n,2));hs=np.empty((n,3,2));u=[(0.,0.),(0.,0.),(0.,0.)]
 for t in range(n):
  old=lam
  natural=add(add(add((1.,1.),mul(beta,sub(old,(1.,1.)))),mul(gamma,(dn(y[t]-1),up(y[t]-1)))),mul(d,(dn(f[t]-1),up(f[t]-1))))
  positive=add(add((dn(_RV_DELTA),up(_RV_DELTA)),mul(beta,old)),mul(gamma,(y[t],y[t])))
  lam=(max(natural[0],positive[0]),natural[1]);assert 0<lam[0]<=lam[1]
  logl=logiv(lam);r=sub((logy[t,0],logy[t,1]),logl);rs[t,0]=r[0];rs[t,1]=r[1]
  if derivative:
   u[0]=add(sub(old,(1.,1.)),mul(beta,u[0]));u[1]=add((dn(y[t]-1),up(y[t]-1)),mul(beta,u[1]));u[2]=add((dn(f[t]-1),up(f[t]-1)),mul(beta,u[2]))
   for j in range(3):
    h=div(u[j],lam);hs[t,j,0]=h[0];hs[t,j,1]=h[1]
 return rs,hs
@njit(cache=False)
def lower_profile(rs):
 a=-4.;b=1.5;n=len(rs)
 for k in range(40):
  m=(a+b)/2;g=0.
  for i in range(n):g+=m-min(max(m,rs[i,0]),rs[i,1])
  if g>0:b=m
  else:a=m
 m=(a+b)/2;v=(0.,0.);g=(0.,0.)
 for i in range(n):
  if m<rs[i,0]:d=sub((m,m),(rs[i,0],rs[i,0]))
  elif m>rs[i,1]:d=sub((m,m),(rs[i,1],rs[i,1]))
  else:continue
  v=add(v,sq(d));g=add(g,d)
 v=div(v,(float(2*n),float(2*n)));g=div(g,(float(n),float(n)))
 return max(0.,add(v,mul(g,(dn(-4-m),up(1.5-m))))[0])
@njit(cache=False)
def bound(box,y,f,logs,center):
 rs,h=residuals(box,y,f,logs,True);base=lower_profile(rs)
 # Envelope gradient of the m-profiled loss. The clipped mean is C1 at the loss level.
 m=(0.,0.)
 for i in range(len(f)):m=add(m,(rs[i,0],rs[i,1]))
 m=div(m,(float(len(f)),float(len(f))));m=(max(-4.,min(1.5,m[0])),max(-4.,min(1.5,m[1])))
 grad=np.zeros((3,2))
 for i in range(len(f)):
  e=sub((rs[i,0],rs[i,1]),m)
  for j in range(3):
   z=add((grad[j,0],grad[j,1]),mul(e,(h[i,j,0],h[i,j,1])));grad[j,0]=z[0];grad[j,1]=z[1]
 cr,_=residuals(center,y,f,logs,False);value=lower_profile(cr)
 for j in range(3):
  g=div((-grad[j,1],-grad[j,0]),(float(len(f)),float(len(f))))
  dx=sub((box[j,0],box[j,1]),(center[j,0],center[j,1]));value=dn(value+mul(g,dx)[0])
 return max(base,value)

@njit(cache=False)
def gradient_range(box,y,f,logs):
 rs,h=residuals(box,y,f,logs,True);m=(0.,0.);n=len(f)
 for i in range(n):m=add(m,(rs[i,0],rs[i,1]))
 m=div(m,(float(n),float(n)));m=(max(-4.,min(1.5,m[0])),max(-4.,min(1.5,m[1])))
 grad=np.zeros((3,2))
 for i in range(n):
  e=sub((rs[i,0],rs[i,1]),m)
  for j in range(3):
   z=add((grad[j,0],grad[j,1]),mul(e,(h[i,j,0],h[i,j,1])));grad[j,0]=z[0];grad[j,1]=z[1]
 for j in range(3):
  z=div((-grad[j,1],-grad[j,0]),(float(n),float(n)));grad[j,0]=z[0];grad[j,1]=z[1]
 return grad
