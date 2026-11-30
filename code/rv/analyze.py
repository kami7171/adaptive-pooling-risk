"""Predeclared paired descriptive evaluation; no selection, inference or fits."""
from common import *
def calc(y,h):
    ratio=y/h
    return {'QLIKE':ratio-np.log(ratio)-1,'MSE':(y-h)**2,'raw_QLIKE':np.log(h)+ratio,'bias':h-y}
def scalarmean(x):return float(np.mean(x)) if np.asarray(x).size else None
def pct(d,b):return 100*d/b if b is not None and b>0 else None
def main():
    protocol=verify_lock();assert not (OUT/'analysis.json').exists()
    raw=csvread(OUT/'forecasts.csv');groups=csvread(OUT/'group_forecasts.csv')
    dates=[r['date'] for r in groups];months=[r['month'] for r in groups];syms=protocol['receivers']
    allraw={(r['date'],r['symbol']):r for r in raw}
    avail=np.array([r['available_pair']=='True' for r in groups]);n=int(avail.sum())
    y=np.array([[float(allraw[d,s]['observed_y']) for s in syms] for d in dates])
    h={k:np.array([[float(allraw[d,s]['h_'+k]) if allraw[d,s]['h_'+k] else np.nan for s in syms] for d in dates]) for k in ['joint','P','mean60']}
    losses={};daily=[];mainrows=[];paired=[];stocks=[]
    for target in ['individual','group']:
        yy=y if target=='individual' else y.mean(axis=1)
        for k in h:
            hh=h[k] if target=='individual' else h[k].mean(axis=1)
            z=calc(yy,hh)
            reduced={m:(a.mean(axis=1) if target=='individual' else a) for m,a in z.items()}
            losses[target,k]=reduced
            mse=scalarmean(reduced['MSE'][avail])
            mainrows.append({'target':target,'rule':k,'paired_dates':n,'QLIKE_deviance':scalarmean(reduced['QLIKE'][avail]),'raw_QLIKE':scalarmean(reduced['raw_QLIKE'][avail]),'MSE':mse,'RMSE':math.sqrt(mse) if mse is not None else None,'mean_report_error':scalarmean(reduced['bias'][avail]),'all_year_dates':len(dates),'coverage':n/len(dates)})
        for loss in ['QLIKE','MSE']:
            dj=losses[target,'joint'][loss]-losses[target,'P'][loss]
            mean=scalarmean(dj[avail]);base=scalarmean(losses[target,'P'][loss][avail])
            paired.append({'target':target,'loss':loss,'pair':'joint_minus_P','paired_dates':n,'paired_mean_difference':mean,'relative_difference_percent':pct(mean,base),'joint_loss':scalarmean(losses[target,'joint'][loss][avail]),'P_loss':base,'joint_lower_loss_dates':int(np.sum(dj[avail]<-1e-12)),'joint_higher_loss_dates':int(np.sum(dj[avail]>1e-12)),'near_tie_dates':int(np.sum(abs(dj[avail])<=1e-12)),'formal_confidence_interval':'not asserted; retrospective descriptive time comparison'})
    decomp=[];monthly=[];loo=[];top=[];quarter=[]
    for t,d in enumerate(dates):
        delta=h['joint'][t]-h['P'][t];e=y[t]-h['P'][t]
        sq=float(np.mean(delta*delta));cross=float(-2*np.mean(e*delta));gsq=float(delta.mean()**2);gcross=float(-2*e.mean()*delta.mean())
        dd={'date':d,'month':months[t],'available_pair':bool(avail[t]),'individual_square':sq,'individual_cross':cross,'group_square':gsq,'group_cross':gcross}
        row={'date':d,'month':months[t],'available_pair':bool(avail[t]),'observed_group':float(y[t].mean())}
        for target in ['individual','group']:
            for loss in ['QLIKE','MSE']:
                diff=float(losses[target,'joint'][loss][t]-losses[target,'P'][loss][t]);row[target+'_'+loss+'_joint_minus_P']=diff
                for k in h:row[target+'_'+loss+'_'+k]=float(losses[target,k][loss][t])
            actual=row[target+'_MSE_joint_minus_P'];parts=dd[target+'_square']+dd[target+'_cross']
            if avail[t]:assert abs(actual-parts)<=1e-10*(1+abs(actual)),(d,target,actual,parts)
        row.update(h_group_joint=float(h['joint'][t].mean()),h_group_P=float(h['P'][t].mean()),h_group_mean60=float(h['mean60'][t].mean()),group_report_shift=float(delta.mean()),mean_absolute_report_shift=float(np.mean(abs(delta))))
        if avail[t]:
            # The outcome-only offset never changes a paired QLIKE comparison.
            for target in ['individual','group']:
                alt=losses[target,'joint']['raw_QLIKE'][t]-losses[target,'P']['raw_QLIKE'][t]
                assert abs(alt-row[target+'_QLIKE_joint_minus_P'])<1e-12*(1+abs(alt))
        daily.append(row);decomp.append(dd)
    for month in sorted(set(months)):
        mask=np.array([m==month for m in months])&avail
        for target in ['individual','group']:
            for loss in ['QLIKE','MSE']:
                dj=losses[target,'joint'][loss]-losses[target,'P'][loss]
                monthly.append({'month':month,'target':target,'loss':loss,'paired_dates':int(mask.sum()),'joint_loss':scalarmean(losses[target,'joint'][loss][mask]),'P_loss':scalarmean(losses[target,'P'][loss][mask]),'baseline_loss':scalarmean(losses[target,'mean60'][loss][mask]),'paired_mean_difference':scalarmean(dj[mask])})
                other=(~np.array([m==month for m in months]))&avail
                loo.append({'omitted_month':month,'target':target,'loss':loss,'remaining_dates':int(other.sum()),'remaining_paired_difference':scalarmean(dj[other]),'sensitivity_not_confidence_interval':True})
    for target in ['individual','group']:
        for loss in ['QLIKE','MSE']:
            dj=losses[target,'joint'][loss]-losses[target,'P'][loss];idx=np.flatnonzero(avail);chosen=idx[np.argsort(-abs(dj[idx]),kind='stable')[:5]]
            den=float(abs(dj[idx]).sum())
            for rank,t in enumerate(chosen,1):top.append({'target':target,'loss':loss,'rank':rank,'date':dates[t],'difference':float(dj[t]),'absolute_contribution_fraction':float(abs(dj[t])/den) if den else None,'observations_retained':True})
            for q in range(1,5):
                mask=np.array([(int(d[5:7])-1)//3+1==q for d in dates])&avail
                quarter.append({'quarter':q,'target':target,'loss':loss,'paired_dates':int(mask.sum()),'paired_mean_difference':scalarmean(dj[mask])})
    scales={r['symbol']:float(r['rv1_scale']) for r in csvread(OUT/'scales.csv')}
    for i,s in enumerate(syms):
        for k in h:
            l=calc(y[:,i],h[k][:,i]);m=scalarmean(l['MSE'][avail]);rm=math.sqrt(m) if m is not None else None
            stocks.append({'symbol':s,'rule':k,'paired_dates':n,'QLIKE':scalarmean(l['QLIKE'][avail]),'MSE':m,'RMSE_normalized':rm,'RMSE_raw_daily_RV':rm*scales[s] if rm is not None else None,'mean_report_error_normalized':scalarmean(l['bias'][avail])})
    monthdiag=[];receiverdiag=[];fail=[]
    for cal in protocol['calendar']:
        folder=OUT/'months'/cal['month'];r=read(folder/'result.json') if (folder/'result.json').exists() else read(folder/'fatal.json')
        if not r.get('has_output'):fail.append({'month':cal['month'],'stage':'fit_or_final','status':r.get('status')});monthdiag.append({'month':cal['month'],'status':r.get('status'),'has_output':False});continue
        x=r['calibration'];row={'month':cal['month'],'status':r['status'],'has_output':True,'signed_MOM':x['signed_MOM'],'tau':x['tau'],'zero_strength':x['zero_strength'],'center_clipped':x['center_clipped'],'protected_mu':x['mu'],'target_difference_receivers':0,'joint_H_receivers':0,'P_H_receivers':0,'joint_K_receivers':0,'P_K_receivers':0,'P_target_clips':0,'upstream_uncertified_receivers':sum(z['status']!='CERTIFIED' for z in r['carriers']),'max_D_difference':r['max_D_difference'],'mean_D_difference':r['mean_D_difference'],'max_full_parameter_difference':r['max_rule_parameter_difference']}
        for v in r['final']:
            s=v['symbol'];j=np.array(v['joint']);p=np.array(v['P']);q=np.array(v['q']);js=np.array(v['joint_slacks']);ps=np.array(v['P_slacks']);dh=float(j[3]-p[3])
            cr=read(folder/'carriers'/f'{s}.json');pd=cr['optimizer']
            rd={'month':cal['month'],'symbol':s,'U_D':cr['U'][3],'q_D':q[3],'joint_D':j[3],'P_D':p[3],'joint_minus_P_D':dh,'response_change_at_delta_f_0p1':.1*dh,'retained_weight_b':v['joint_diagnostics']['b'],'joint_H_active':abs(js[-1])<2e-6,'P_H_active':abs(ps[-1])<2e-6,'joint_K_active':bool(np.any(abs(js[:-1])<2e-6)),'P_K_active':bool(np.any(abs(ps[:-1])<2e-6)),'joint_K_faces':'|'.join(map(str,np.flatnonzero(abs(js[:-1])<2e-6))),'P_K_faces':'|'.join(map(str,np.flatnonzero(abs(ps[:-1])<2e-6))),'P_target_clipped':v['P_diagnostics']['target_clipped'],'joint_max_violation':max(0.,float(-js.min())),'P_max_violation':max(0.,float(-ps.min())),'joint_nuisance_cost':v['joint_criterion']['nuisance'],'P_nuisance_cost':v['P_criterion']['nuisance'],'P_minus_joint_total_quadratic':v['P_criterion']['total']-v['joint_criterion']['total'],'P_minus_joint_training_log_loss':v['fit']['P']['training_log_loss']-v['fit']['joint']['training_log_loss'],'pilot_certificate':cr['certificate'].get('passed',False),'pilot_gap':cr['certificate'].get('gap_upper'),'global_bound_evaluations':cr['certificate'].get('total_bound_evaluations'),'gram_clips':pd['gram_clip'],'covariance_clips':pd['cov_clip'],'variance_clips':pd['var_clip'],'pilot_K_contact':pd['pilot_other_face'],'U_K_contact':pd['U_other_face'],'pilot_beta':cr['pilot'][0],'U_beta':cr['U'][0],'joint_training_innovation_mean':v['fit']['joint']['innovation_mean'],'P_training_innovation_mean':v['fit']['P']['innovation_mean']}
            for k,name in enumerate(['beta','gamma','m']):rd[name+'_joint']=j[k];rd[name+'_P']=p[k];rd[name+'_P_minus_joint']=p[k]-j[k]
            receiverdiag.append(rd);row['target_difference_receivers']+=abs(dh)>1e-10;row['joint_H_receivers']+=rd['joint_H_active'];row['P_H_receivers']+=rd['P_H_active'];row['joint_K_receivers']+=rd['joint_K_active'];row['P_K_receivers']+=rd['P_K_active'];row['P_target_clips']+=rd['P_target_clipped']
        monthdiag.append(row)
    # Diagnostic tables are created even when some month outputs are absent.
    def rectangular(rows):
        keys=list(dict.fromkeys(k for r in rows for k in r));return [{k:r.get(k) for k in keys} for r in rows]
    for name,rr in [('main_losses.csv',mainrows),('paired_comparisons.csv',paired),('daily_losses.csv',daily),('loss_decomposition.csv',decomp),('monthly_losses.csv',monthly),('leave_one_month.csv',loo),('top5_contributions.csv',top),('quarterly_comparisons.csv',quarter),('stock_losses.csv',stocks),('monthly_diagnostics.csv',rectangular(monthdiag)),('receiver_month_diagnostics.csv',receiverdiag)]:csvwrite(OUT/name,rr)
    summary={'available_dates':n,'all_year_dates':len(dates),'all_months_complete':n==252,'coefficient_truth_observed':False,'primary_and_secondary':paired,'levels':mainrows,'zero_strength_months':sum(r.get('zero_strength',False) for r in monthdiag),'different_output_months':sum(r.get('max_full_parameter_difference',0)>1e-10 for r in monthdiag),'target_different_receiver_months':sum(abs(r['joint_minus_P_D'])>1e-10 for r in receiverdiag),'joint_H_receiver_months':sum(bool(r['joint_H_active']) for r in receiverdiag),'joint_K_receiver_months':sum(bool(r['joint_K_active']) for r in receiverdiag),'P_H_receiver_months':sum(bool(r['P_H_active']) for r in receiverdiag),'P_K_receiver_months':sum(bool(r['P_K_active']) for r in receiverdiag),'target_clip_count':sum(bool(r['P_target_clipped']) for r in receiverdiag),'max_abs_individual_report_change':float(np.nanmax(abs(h['joint']-h['P']))) if n else None,'max_abs_group_report_change':float(np.nanmax(abs(h['joint'].mean(axis=1)-h['P'].mean(axis=1)))) if n else None,'available_individual_reports':n*6,'different_individual_reports':int(np.sum(abs(h['joint']-h['P'])>1e-10)),'different_group_reports':int(np.sum(abs(h['joint'].mean(axis=1)-h['P'].mean(axis=1))>1e-10)),'failures':fail+read(OUT/'forecast_failures.json'),'formal_sampling_inference':'not asserted','all_results_retained':True,'statistical_risk_theorems_directly_verified_by_real_data':False}
    save(OUT/'analysis.json',summary)
    print(json.dumps(native(summary),ensure_ascii=False,indent=2))
if __name__=='__main__':main()
