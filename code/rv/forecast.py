"""Chronological conditional-mean reports. Evaluation losses are computed separately."""
from common import *
import datetime,traceback
def forward(eta,y_past,f_past,initial=1.):
    beta,gamma,m,d=eta;state=float(initial);a=1-beta-gamma-d;out=[]
    assert len(y_past)==len(f_past)
    for yp,fp in zip(y_past,f_past):
        state=a+beta*state+gamma*float(yp)+d*float(fp)
        if not math.isfinite(state) or state<=0:raise ValueError('nonpositive or nonfinite report')
        out.append(state)
    return np.array(out)
def main():
    protocol=verify_lock();assert (OUT/'execution_end.json').exists()
    assert not (OUT/'forecasts.csv').exists(),'Do not replace saved reports'
    with np.load(OUT/'data.npz') as z:
        y=z['y'];f=z['f'];dates=list(map(str,z['dates']));symbols=list(map(str,z['symbols']));scales=z['scales']
    raw=[];group=[];filters=[];failures=[]
    for cal in protocol['calendar']:
        month=cal['month'];folder=OUT/'months'/month;result=read(folder/'result.json') if (folder/'result.json').exists() else read(folder/'fatal.json')
        has=bool(result.get('has_output'));start=cal['start_index'];first=cal['first_target_index'];last=cal['last_target_index']
        h={k:np.full((6,last-first+1),np.nan) for k in ['joint','P']};ok=has
        if has:
            with np.load(folder/'outputs.npz') as z:params={k:z[k].copy() for k in h}
            # Last included lag is last_target-1. No target or future source enters its own forecast.
            for k in h:
                for i,s in enumerate(symbols):
                    try:
                        path=forward(params[k][i],y[i,start:last],f[start:last])
                        offset=first-start-1;h[k][i]=path[offset:]
                        assert len(h[k][i])==last-first+1
                        filters.append({'month':month,'rule':k,'symbol':s,'initial_date':dates[start],'initial_lambda':1.,'first_target':dates[first],'last_target':dates[last],'latest_lag':dates[last-1],'training_and_evaluation_filter_min':float(path.min()),'report_min':float(h[k][i].min()),'report_max':float(h[k][i].max()),'valid':True})
                    except Exception:
                        ok=False;failures.append({'month':month,'rule':k,'symbol':s,'error':traceback.format_exc()});filters.append({'month':month,'rule':k,'symbol':s,'valid':False})
        # No selected-subset group. A filter failure retains whole-month unavailable status.
        if not ok:
            h={k:np.full_like(v,np.nan) for k,v in h.items()}
            if not has:failures.append({'month':month,'status':result.get('status'),'cause':'no complete same-information six-stock pair'})
        for t in range(first,last+1):
            hh=y[:,t-60:t].mean(axis=1);assert t>=60 and len(dates[t-60:t])==60
            for i,s in enumerate(symbols):
                # Outcomes are attached only after h has been generated from strict past data.
                raw.append({'date':dates[t],'month':month,'symbol':s,'parameter_cutoff':dates[first-1],'last_input_date':dates[t-1],'available_pair':ok,'numerically_admitted':bool(result.get('admitted')) and ok,'scale':scales[i],'observed_y':y[i,t],'observed_rv1':y[i,t]*scales[i],'h_joint':h['joint'][i,t-first],'h_P':h['P'][i,t-first],'h_mean60':hh[i],'raw_rv_report_joint':h['joint'][i,t-first]*scales[i],'raw_rv_report_P':h['P'][i,t-first]*scales[i],'raw_rv_report_mean60':hh[i]*scales[i]})
            group.append({'date':dates[t],'month':month,'available_pair':ok,'numerically_admitted':bool(result.get('admitted')) and ok,'observed_mean_y':float(y[:,t].mean()),'h_joint':float(h['joint'][:,t-first].mean()),'h_P':float(h['P'][:,t-first].mean()),'h_mean60':float(hh.mean()),'last_input_date':dates[t-1],'parameter_cutoff':dates[first-1]})
    csvwrite(OUT/'forecasts.csv',raw);csvwrite(OUT/'group_forecasts.csv',group)
    save(OUT/'forecast_filters.json',filters);save(OUT/'forecast_failures.json',failures)
    save(OUT/'forecast_status.json',{'individual_rows':len(raw),'group_dates':len(group),'available_group_dates':sum(r['available_pair'] for r in group),'failed_months':sorted(set(r['month'] for r in failures)),'all_reports_use_previous_trading_date':True,'actual_historical_release_times_verified':False,'new_refits_in_forecasting':0,'script_sha256':sha(__file__)})
    print(json.dumps(read(OUT/'forecast_status.json'),ensure_ascii=False,indent=2))
if __name__=='__main__':main()
