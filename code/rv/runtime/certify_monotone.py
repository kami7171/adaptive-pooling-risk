"""Same interval certificate with rigorously signed-gradient face reductions.
Every reduction preserves the minimum of the node over K; no statistical criterion changes.
"""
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
from certify_fast import enclosure,center
def certify(y,f,candidate,T,max_evals=131071,progress=None):
 start=time.time();y=np.array(y);f=np.array(f)
 initial=dc.certify(y,f,candidate,T,max_evals=1);exact_upper=D(initial['upper_loss']);upper=enclosure(F(exact_upper))[1]
 logs=np.array([iv.logpoint(v) for v in y[1:]]);point=[F.from_float(float(candidate[j])) for j in [0,1,3]]
 root=dc.tighten(dc.ROOT_BOX);widths=dc.WIDTHS
 reductions=[0,0];box_evals=[0]
 def tofloat(box):return np.array([(enclosure(F(lo))[0],enclosure(F(hi))[1]) for lo,hi in box])
 def evaluate(box):
  box=list(box)
  for _ in range(3):
   cc=center(box,point)
   if cc is None:return None,box
   bb=tofloat(box);g=iv.gradient_range(bb,y,f,logs);box_evals[0]+=1
   whole=all(sum(F(ai)*F(z[1]) for ai,z in zip(a,box))<=F(b) for a,b in dc.ROWS)
   changed=False
   for j in range(3):
    if box[j][0]==box[j][1]:continue
    if g[j,0]>0:
     box[j]=(box[j][0],box[j][0]);reductions[0]+=1;changed=True;break
    if g[j,1]<0 and whole:
     box[j]=(box[j][1],box[j][1]);reductions[1]+=1;changed=True;break
   if not changed:break
  cc=center(box,point)
  if cc is None:return None,box
  value=float(iv.bound(tofloat(box),y,f,logs,cc));assert math.isfinite(value)
  return value,box
 lb,root=evaluate(root);heap=[(lb,0,root)];serial=0;evals=1;target=1/T;checkpoints=[];point_leaf=False
 while heap and evals+2<=max_evals:
  gap=math.nextafter(upper-min(upper,heap[0][0]),math.inf)
  if gap<=target:break
  bound,_,box=heapq.heappop(heap)
  if bound>=upper:continue
  if all(a==b for a,b in box):
   serial+=1;heapq.heappush(heap,(bound,serial,box));point_leaf=True;break
  axis=max(range(3),key=lambda i:float((box[i][1]-box[i][0])/widths[i]));mid=dc.NEAR.divide(dc.NEAR.add(box[axis][0],box[axis][1]),D(2))
  for interval in [(box[axis][0],mid),(mid,box[axis][1])]:
   child=list(box);child[axis]=interval;child=dc.tighten(child)
   if child is None:continue
   value,child=evaluate(child);evals+=1
   if value is None:continue
   serial+=1
   if value<upper:heapq.heappush(heap,(value,serial,child))
  if evals in [127,511,2047,8191,32767,131071]:
   row={'evaluations':evals,'gap_upper':math.nextafter(upper-min(upper,heap[0][0]) if heap else 0.,math.inf),'seconds':time.time()-start,'face_reductions':sum(reductions)};checkpoints.append(row)
   if progress:progress(row)
 lower=min(upper,heap[0][0]) if heap else upper;gap=math.nextafter(upper-lower,math.inf)
 return {'upper_loss_decimal':str(exact_upper),'upper_loss_binary_outward':upper,'global_lower':lower,'gap_upper':gap,'target':target,'passed':gap<=target,'bound_evaluations':evals,'gradient_interval_evaluations':box_evals[0],'open_boxes':len(heap),'seconds':time.time()-start,'checkpoints':checkpoints,'lower_face_reductions':reductions[0],'upper_face_reductions':reductions[1],'unresolved_point_leaf':point_leaf,'bound':'outward residual and mean-value lower bounds, plus signed-gradient minimum-preserving face reductions'}
if __name__=='__main__':
 with gzip.open(HERE/'pilot_inputs_full.json.gz','rt',encoding='utf-8') as z:inputs=json.load(z)
 key='T512_2017-06-30_510310';x=inputs[key];n0=int(x['T']**.75)
 r=certify(x['y'][:n0+1],x['f'][:n0],x['pilot'],x['T'],max_evals=131071,progress=lambda r:print(r,flush=True))
 save('pilot_monotone_worst_probe.json',r);print(r,flush=True)
