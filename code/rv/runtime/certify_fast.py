from pathlib import Path
import json
_RV_CFG=json.loads((Path(__file__).resolve().parent/'protected_domain_config.json').read_text(encoding='utf-8'))
_RV_FLOOR=_RV_CFG['f_star']
_RV_DELTA=_RV_CFG['delta']
from pathlib import Path
import json
import numpy as np
HERE=Path(__file__).resolve().parent
def save(name,value):(HERE/name).write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
from fractions import Fraction as F
from decimal import Decimal as D
import math,time,heapq,gzip
import pilot_certificate as dc
import interval_fast as iv
def enclosure(v):
 v=F(v);x=float(v);q=F.from_float(x)
 return (math.nextafter(x,-math.inf) if q>v else x,math.nextafter(x,math.inf) if q<v else x)
def center(box,point):
 lo=[F(z[0]) for z in box];hi=[F(z[1]) for z in box]
 ar=[[F(v) for v in row] for row,b in dc.ROWS];br=[F(b) for row,b in dc.ROWS]
 slack=[h-sum(a*x for a,x in zip(row,lo)) for row,h in zip(ar,br)]
 if min(slack)<0:return None
 x=[min(max(v,a),b) for v,a,b in zip(point,lo,hi)]
 violation=[sum(a*v for a,v in zip(row,x))-h for row,h in zip(ar,br)]
 alpha=max([F(0)]+[v/(v+s) for v,s in zip(violation,slack) if v>0])
 z=[(1-alpha)*v+alpha*a for v,a in zip(x,lo)]
 assert all(a<=v<=b for a,v,b in zip(lo,z,hi))
 assert all(sum(a*v for a,v in zip(row,z))<=h for row,h in zip(ar,br))
 return np.array([enclosure(v) for v in z])
def certify(y,f,candidate,T,max_evals=32767,progress=None):
 start=time.time();y=np.array(y);f=np.array(f);assert np.isfinite(y).all() and np.isfinite(f).all() and min(y)>0 and min(f)>=_RV_FLOOR
 # Independent high-precision point upper bound and exact candidate feasibility checks.
 initial=dc.certify(y,f,candidate,T,max_evals=1)
 exact_upper=D(initial['upper_loss']);upper=enclosure(F(exact_upper))[1]
 logs=np.array([iv.logpoint(v) for v in y[1:]])
 point=[F.from_float(float(candidate[j])) for j in [0,1,3]]
 root=dc.tighten(dc.ROOT_BOX)
 widths=dc.WIDTHS
 def evaluate(box):
  cc=center(box,point)
  if cc is None:return None
  bb=np.array([(enclosure(F(lo))[0],enclosure(F(hi))[1]) for lo,hi in box])
  value=float(iv.bound(bb,y,f,logs,cc));assert math.isfinite(value)
  return value
 lb=evaluate(root);heap=[(lb,0,root)];serial=0;evals=1;target=1/T;checkpoints=[]
 while heap and evals+2<=max_evals:
  gap=math.nextafter(upper-min(upper,heap[0][0]),math.inf)
  if gap<=target:break
  bound,_,box=heapq.heappop(heap)
  if bound>=upper:continue
  axis=max(range(3),key=lambda i:float((box[i][1]-box[i][0])/widths[i]));mid=dc.NEAR.divide(dc.NEAR.add(box[axis][0],box[axis][1]),D(2))
  for interval in [(box[axis][0],mid),(mid,box[axis][1])]:
   child=list(box);child[axis]=interval;child=dc.tighten(child)
   if child is None:continue
   value=evaluate(child);evals+=1
   if value is None:continue
   serial+=1
   if value<upper:heapq.heappush(heap,(value,serial,child))
  if evals in [127,511,2047,8191,32767,131071,524287]:
   row={'evaluations':evals,'gap_upper':math.nextafter(upper-min(upper,heap[0][0]) if heap else 0.,math.inf),'seconds':time.time()-start};checkpoints.append(row)
   if progress:progress(row)
 lower=min(upper,heap[0][0]) if heap else upper;gap=math.nextafter(upper-lower,math.inf)
 return {'upper_loss_decimal':str(exact_upper),'upper_loss_binary_outward':upper,'global_lower':lower,'gap_upper':gap,'target':target,'passed':gap<=target,'bound_evaluations':evals,'open_boxes':len(heap),'seconds':time.time()-start,'checkpoints':checkpoints,'precision':'Decimal36 upper; outward IEEE754 binary64 interval lower with certified atanh log remainder; fastmath disabled','bound':'maximum of residual-interval relaxation and feasible-center interval-gradient mean-value bound'}
if __name__=='__main__':
 with gzip.open(HERE/'pilot_inputs_smoke.json.gz','rt',encoding='utf-8') as z:inputs=json.load(z)
 key='T512_2016-10-31_510300';x=inputs[key];n0=int(x['T']**.75)
 r=certify(x['y'][:n0+1],x['f'][:n0],x['pilot'],x['T'],max_evals=32767,progress=lambda r:print(r,flush=True))
 save('pilot_fast_first_probe.json',r);print(r,flush=True)
