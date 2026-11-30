from pathlib import Path
import json
_RV_CFG=json.loads((Path(__file__).resolve().parent/'protected_domain_config.json').read_text(encoding='utf-8'))
_RV_FLOOR=_RV_CFG['f_star']
_RV_DELTA=_RV_CFG['delta']
"""Directed Decimal interval lower bounds for the existing profiled pilot loss.

This certifies a numerical solution of the unchanged objective, not a new estimator.
Constants are exact decimals, and saved float observations are exact dyadic inputs.
"""
from decimal import Decimal as D,Context,ROUND_FLOOR,ROUND_CEILING,ROUND_HALF_EVEN
from fractions import Fraction as F
import heapq,time,math
import numpy as np
LO=Context(prec=36,rounding=ROUND_FLOOR);HI=Context(prec=36,rounding=ROUND_CEILING);NEAR=Context(prec=36,rounding=ROUND_HALF_EVEN)
ZERO=D(0);ONE=D(1)
def scalar(x):
 if isinstance(x,F):return LO.divide(D(x.numerator),D(x.denominator)),HI.divide(D(x.numerator),D(x.denominator))
 d=D.from_float(float(x)) if isinstance(x,(float,np.floating)) else D(x)
 return d,d
def add(a,b):return LO.add(a[0],b[0]),HI.add(a[1],b[1])
def sub(a,b):return LO.subtract(a[0],b[1]),HI.subtract(a[1],b[0])
def mul(a,b):return min(LO.multiply(x,y) for x in a for y in b),max(HI.multiply(x,y) for x in a for y in b)
def divpos(a,b):return LO.divide(a[0],D(b)),HI.divide(a[1],D(b))
def square(a):
 high=max(HI.multiply(a[0],a[0]),HI.multiply(a[1],a[1]))
 low=ZERO if a[0]<=0<=a[1] else min(LO.multiply(a[0],a[0]),LO.multiply(a[1],a[1]))
 return low,high
def logiv(a):
 assert a[0]>0
 return NEAR.next_minus(NEAR.ln(a[0])),NEAR.next_plus(NEAR.ln(a[1]))
LOWER=[D(str(_RV_CFG['LOW'][j])) for j in [0,1,3]]
UPPER=[D(str(_RV_CFG['HIGH'][j])) for j in [0,1,3]]
ROWS=[([D(str(v)) for v in row],D(str(rhs))) for row,rhs in zip(_RV_CFG['A3'][6:],_RV_CFG['B3'][6:])]
assert all(v>=0 for row,_ in ROWS for v in row)
ROOT_BOX=list(zip(LOWER,UPPER))
WIDTHS=[b-a for a,b in ROOT_BOX]

def tighten(box):
 box=list(box)
 for _ in range(2):
  for a,b in ROWS:
   low=ZERO
   for ai,z in zip(a,box):low=LO.add(low,LO.multiply(ai,z[0]))
   if low>b:return None
   for j in range(3):
    if not a[j]:continue
    rem=b
    for k in range(3):
     if k!=j:rem=HI.subtract(rem,LO.multiply(a[k],box[k][0]))
    hi=min(box[j][1],HI.divide(rem,a[j]))
    if hi<box[j][0]:return None
    box[j]=(box[j][0],hi)
 return box
def residuals(box,y,f,logy):
 beta,gamma,d=box;lam=scalar(1);out=[]
 for t in range(len(f)):
  old=lam
  natural=add(add(add(scalar(1),mul(beta,sub(old,scalar(1)))),mul(gamma,sub(y[t],scalar(1)))),mul(d,sub(f[t],scalar(1))))
  positive=add(add(scalar(str(_RV_DELTA)),mul(beta,old)),mul(gamma,y[t]))
  lam=(max(natural[0],positive[0]),natural[1]);assert 0<lam[0]<=lam[1]
  out.append(sub(logy[t],logiv(lam)))
 return out
def lower_profile(rs):
 ll=np.array([float(r[0]) for r in rs]);uu=np.array([float(r[1]) for r in rs]);a,b=-4.,1.5
 for _ in range(38):
  m=(a+b)/2
  if float(np.sum(m-np.clip(m,ll,uu)))>0:b=m
  else:a=m
 m=D.from_float((a+b)/2);value=scalar(0);grad=scalar(0)
 for l,u in rs:
  if m<l:diff=sub((m,m),(l,l))
  elif m>u:diff=sub((m,m),(u,u))
  else:continue
  value=add(value,square(diff));grad=add(grad,diff)
 value=divpos(value,2*len(rs));grad=divpos(grad,len(rs))
 domain=(LO.subtract(D('-4'),m),HI.subtract(D('1.5'),m))
 return max(ZERO,LO.add(value[0],mul(grad,domain)[0]))
def certify(y0,f0,candidate,T,max_evals=4095,target=None,progress=None):
 start=time.time();n=len(f0);assert len(y0)==n+1 and min(f0)>=_RV_FLOOR and min(y0)>0
 p=[F.from_float(float(x)) for x in candidate]
 theta=[p[j] for j in [0,1,3]]
 assert all(l<=x<=v for l,x,v in zip(map(F,LOWER),theta,map(F,UPPER)))
 assert F('-4')<=p[2]<=F('1.5')
 assert all(sum(F(ai)*v for ai,v in zip(a,theta))<=F(b) for a,b in ROWS)
 y=list(map(scalar,y0));f=list(map(scalar,f0));logs=[logiv(z) for z in y[1:]]
 pr=residuals(list(map(scalar,theta)),y,f,logs);loss=scalar(0)
 for r in pr:loss=add(loss,square(sub(r,scalar(p[2]))))
 upper=divpos(loss,2*n)[1]
 root=tighten(ROOT_BOX)
 widths=WIDTHS
 lb=lower_profile(residuals(root,y,f,logs));heap=[(lb,0,root)];serial=0;evals=1;checkpoints=[]
 target=HI.divide(ONE,D(T)) if target is None else D(str(target))
 while heap and evals+2<=max_evals:
  lower=min(upper,heap[0][0]);gap=HI.subtract(upper,lower)
  if gap<=target:break
  bound,_,box=heapq.heappop(heap)
  if bound>=upper:continue
  axis=max(range(3),key=lambda i:float((box[i][1]-box[i][0])/widths[i]));mid=NEAR.divide(NEAR.add(box[axis][0],box[axis][1]),D(2))
  # Directed overlapping halves keep complete coverage even when midpoint rounds.
  for interval in [(box[axis][0],mid),(mid,box[axis][1])]:
   child=list(box);child[axis]=interval;child=tighten(child)
   if child is None:continue
   val=lower_profile(residuals(child,y,f,logs));evals+=1;serial+=1
   if val<upper:heapq.heappush(heap,(val,serial,child))
  if evals in [127,511,2047,8191,32767]:
   cp={'evals':evals,'gap':str(HI.subtract(upper,min(upper,heap[0][0]) if heap else upper)),'seconds':time.time()-start};checkpoints.append(cp)
   if progress:progress(cp)
 lower=min(upper,heap[0][0]) if heap else upper;gap=HI.subtract(upper,lower)
 return {'upper_loss':str(upper),'global_lower':str(lower),'gap_upper':str(gap),'target':str(target),'passed':gap<=target,'bound_evaluations':evals,'open_boxes':len(heap),'seconds':time.time()-start,'checkpoints':checkpoints,'meaning':'finite deterministic objective gap on saved exact-dyadic inputs, not stochastic moment or asymptotic certification'}
