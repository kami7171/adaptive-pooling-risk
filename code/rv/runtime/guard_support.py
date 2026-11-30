from pathlib import Path
import json
_RV_CFG=json.loads((Path(__file__).resolve().parent/'protected_domain_config.json').read_text(encoding='utf-8'))
_RV_FLOOR=_RV_CFG['f_star']
_RV_DELTA=_RV_CFG['delta']
"""Exact-decimal domain guard and recorded rounding repair for original numerical maps."""
from fractions import Fraction as F
import itertools,json,gzip,math
import numpy as np
import exact_qp as ex
STATE={'context':{},'calls':0,'repairs':0,'blocked':0,'max_raw_violation':0.,'max_repair':0.,'min_lambda':float('inf'),'filter_steps':0,'project_certificates':[]}
LOG=None
class InadmissibleTrial(ValueError):pass
def start_log(path):
 global LOG
 LOG=gzip.open(path,'wt',encoding='utf-8')
def event(x):
 if LOG:LOG.write(json.dumps({**STATE['context'],**x},allow_nan=False)+'\n')
def rational_domain(A,b):return [[F(str(float(v))) for v in row] for row in A],[F(str(float(v))) for v in b]
def exact_violation(x,A,b):
 xx=list(map(ex.rat,x));return [ex.dot(row,xx)-h for row,h in zip(A,b)]
def repair(x,A,b,anchor,limit=None,formal=None,label='point'):
 x=np.asarray(x,dtype=float);anchor=np.asarray(anchor,dtype=float)
 if not np.isfinite(x).all():raise InadmissibleTrial('nonfinite candidate')
 ar,br=formal if formal else rational_domain(A,b)
 v=exact_violation(x,ar,br);mx=float(max(v));before=x.copy()
 STATE['max_raw_violation']=max(STATE['max_raw_violation'],mx)
 if limit is not None and mx>limit:
  STATE['blocked']+=1;event({'kind':'blocked','label':label,'x':x.tolist(),'violation':mx})
  raise InadmissibleTrial(f'candidate outside protected domain by {mx:.3g}')
 if max(v)>0:
  az=list(map(ex.rat,anchor));sl=[h-ex.dot(row,az) for row,h in zip(ar,br)]
  assert min(sl)>0,'anchor must be strictly feasible'
  alpha=max([vv/(vv+ss) for vv,ss in zip(v,sl) if vv>0])
  af=max(math.nextafter(float(alpha),math.inf),2**-48)
  for _ in range(20):
   x=(1-af)*before+af*anchor
   if max(exact_violation(x,ar,br))<=0:break
   af=min(1.,2*af)
  else:raise RuntimeError('rounding repair did not establish exact feasibility')
  STATE['repairs']+=1
 shift=float(np.max(np.abs(x-before)));STATE['max_repair']=max(STATE['max_repair'],shift)
 assert max(exact_violation(x,ar,br))<=0
 return x,{'raw_violation':mx,'repair_linf':shift,'raw':before.tolist(),'used':x.tolist()},(ar,br)
def filter_event(theta,y,f,ll,kind,repair_record):
 minimum=float(np.exp(ll).min());STATE['calls']+=1;STATE['filter_steps']+=len(ll);STATE['min_lambda']=min(STATE['min_lambda'],minimum)
 if not np.isfinite(ll).all() or minimum<_RV_CFG['uniform_lambda_floor']-1e-12:raise RuntimeError('positive-filter certificate violated')
 event({'kind':kind,**repair_record,'minimum_lambda':minimum,'steps':len(ll)})
def validate_inputs(y,f):
 if len(f)<len(y)-1 or not np.isfinite(y).all() or not np.isfinite(f).all() or np.min(y)<=0 or np.min(f)<_RV_FLOOR:
  raise ValueError('inputs outside certification domain: positive y and all required f>=f_star from isolated RV config')
def certify_projection(q,C,x,ar,br,label):
 qq=list(map(ex.rat,q));cc=[[ex.rat((C[i,j]+C[j,i])/2) for j in range(len(q))] for i in range(len(q))];xx=list(map(ex.rat,x))
 assert ex.spd(cc)
 support,(opt,multipliers)=ex.discover(qq,cc,ar,br,xx)
 diff=[a-b for a,b in zip(xx,opt)];sq=sum((z*z for z in diff),F(0))
 delta=[a-b for a,b in zip(xx,qq)];grad=ex.solve(cc,delta)
 primal=ex.dot(delta,grad)/2
 dual=F(0)
 if support:
  active=[ar[j] for j in support];v=ex.mm(cc,ex.tr(active));gram=ex.mm(active,v)
  dual=ex.dot(multipliers,[ex.dot(ar[j],qq)-br[j] for j in support])-ex.dot(multipliers,ex.mv(gram,multipliers))/2
 gap=primal-dual;assert gap>=0
 rec={'label':label,'support':support,'exact_feasible':True,'solution_error_l2_upper':ex.sqrt_upper(sq),'primal_dual_gap_upper':ex.upper(gap)}
 T=STATE['context'].get('T')
 if T is not None and rec['solution_error_l2_upper']>1/float(T)**2:
  raise RuntimeError('projection solution error exceeds the declared T^-2 numerical tolerance')
 STATE['project_certificates'].append({**STATE['context'],**rec});return rec
