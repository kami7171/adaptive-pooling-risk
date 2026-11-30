"""Same interval bounds; enforce the frozen TOTAL per-receiver cap, probes included."""
from certify_fast import certify as initial
from certify_monotone import certify as refined
def certify(y,f,candidate,T,max_evals=262143):
 first=initial(y,f,candidate,T,max_evals=min(32767,max_evals-1))
 spent=first['bound_evaluations']+1
 if first['passed'] or spent+2>=max_evals:
  first.update(search_stage='initial',total_bound_evaluations=spent,total_budget=max_evals)
  return first
 second=refined(y,f,candidate,T,max_evals=max_evals-spent-1)
 second.update(search_stage='refined',initial_gap_upper=first['gap_upper'],initial_seconds=first['seconds'],initial_bound_evaluations=first['bound_evaluations'],total_bound_evaluations=spent+second['bound_evaluations']+1,total_budget=max_evals)
 assert second['total_bound_evaluations']<=max_evals
 return second
