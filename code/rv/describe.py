from common import *
def main():
    a=read(OUT/'analysis.json');rr=csvread(OUT/'receiver_month_diagnostics.csv');mo=csvread(OUT/'monthly_losses.csv');lo=csvread(OUT/'leave_one_month.csv');dc=csvread(OUT/'loss_decomposition.csv');top=csvread(OUT/'top5_contributions.csv')
    changed=[r for r in rr if abs(float(r['joint_minus_P_D']))>1e-10]
    classes={'H_only_in_both_rules':[],'K_only':[],'H_and_K_in_either_rule':[],'no_active_face':[]}
    for r in changed:
        H=r['joint_H_active']=='True' or r['P_H_active']=='True';K=r['joint_K_active']=='True' or r['P_K_active']=='True'
        key='H_and_K_in_either_rule' if H and K else 'H_only_in_both_rules' if H else 'K_only' if K else 'no_active_face'
        classes[key].append({'month':r['month'],'symbol':r['symbol'],'joint_minus_P_D':float(r['joint_minus_P_D'])})
    summaries=[];context=[];decomposition=[]
    for target in ['individual','group']:
        levels={r['rule']:r for r in a['levels'] if r['target']==target}
        for loss,field in [('QLIKE','QLIKE_deviance'),('MSE','MSE')]:
            p=next(r for r in a['primary_and_secondary'] if r['target']==target and r['loss']==loss)
            aug=next(r for r in mo if r['month']=='2019-08' and r['target']==target and r['loss']==loss)
            vals=[float(r['remaining_paired_difference']) for r in lo if r['target']==target and r['loss']==loss and r['remaining_paired_difference']]
            mrows=[r for r in mo if r['target']==target and r['loss']==loss]
            summaries.append({'target':target,'loss':loss,'leave_one_month_min':min(vals) if vals else None,'leave_one_month_max':max(vals) if vals else None,'august_net_contribution_percent':100*float(aug['paired_mean_difference'])*int(aug['paired_dates'])/(p['paired_mean_difference']*a['available_dates']) if p['paired_mean_difference'] else None,'top5_absolute_contribution_fraction':sum(float(r['absolute_contribution_fraction']) for r in top if r['target']==target and r['loss']==loss and r['absolute_contribution_fraction']),'months_joint_lower':sum(float(r['paired_mean_difference'])<-1e-12 for r in mrows if r['paired_mean_difference']),'months_joint_higher':sum(float(r['paired_mean_difference'])>1e-12 for r in mrows if r['paired_mean_difference']),'months_tied':sum(abs(float(r['paired_mean_difference']))<=1e-12 for r in mrows if r['paired_mean_difference'])})
            for rule in ['joint','P']:context.append({'target':target,'loss':loss,'rule':rule,'relative_loss_vs_mean60_percent':100*(levels[rule][field]/levels['mean60'][field]-1),'interpretation':'shared dynamic-model context, not unique final-update value'})
        decomposition.append({'target':target,'mean_square_component':np.mean([float(r[target+'_square']) for r in dc if r[target+'_square']]),'mean_cross_component':np.mean([float(r[target+'_cross']) for r in dc if r[target+'_cross']]),'sum':next(r['paired_mean_difference'] for r in a['primary_and_secondary'] if r['target']==target and r['loss']=='MSE')})
    costs={'mean_P_minus_joint_nuisance_cost_all72':np.mean([float(r['P_nuisance_cost'])-float(r['joint_nuisance_cost']) for r in rr]),'max_P_minus_joint_nuisance_cost':max(float(r['P_nuisance_cost'])-float(r['joint_nuisance_cost']) for r in rr),'mean_P_minus_joint_total_quadratic_all72':np.mean([float(r['P_minus_joint_total_quadratic']) for r in rr]),'max_P_minus_joint_total_quadratic':max(float(r['P_minus_joint_total_quadratic']) for r in rr),'mean_P_minus_joint_training_log_loss_all72':np.mean([float(r['P_minus_joint_training_log_loss']) for r in rr]),'P_lower_training_log_loss_records':[{'month':r['month'],'symbol':r['symbol'],'difference':float(r['P_minus_joint_training_log_loss'])} for r in rr if float(r['P_minus_joint_training_log_loss'])<-1e-12],'not_auxiliary_parameter_MSE':True}
    d={'interpretation':'observed retrospective report changes, modest and time-dependent final-rule loss differences; no coefficient-risk conflict established','face_classification_counts':{k:len(v) for k,v in classes.items()},'face_records':classes,'stability':summaries,'baseline_context':context,'MSE_decomposition':decomposition,'nuisance_costs':costs,'primary_pair_loss_directions':'both annual QLIKE differences favor joint, not the hypothesized individual-group conflict','no_case_or_parameter_search_after_results':True}
    save(OUT/'descriptive_summary.json',d);csvwrite(OUT/'baseline_context.csv',context);csvwrite(OUT/'stability_summary.csv',summaries);csvwrite(OUT/'mean_loss_decomposition.csv',decomposition)
    with np.load(OUT/'data.npz') as z:
        dates=list(map(str,z['dates']));syms=list(map(str,z['symbols']));rows=[]
        for t,date in enumerate(dates):
            for i,s in enumerate(syms):rows.append({'date':date,'symbol':s,'rv1':z['raw_rv1'][i,t],'y':z['y'][i,t],'scale':z['scales'][i],'source':z['f'][t],'raw_source':z['raw_source'][t],'source_scale':float(z['source_scale'])})
        csvwrite(OUT/'replay_inputs.csv',rows)
    import scipy,numba,platform
    save(OUT/'environment.json',{'python':sys.version,'platform':platform.platform(),'numpy':np.__version__,'scipy':scipy.__version__,'numba':numba.__version__,'fit_worker_count':read(OUT/'execution_start.json')['workers'],'BLAS_threads':1,'numpy_path':np.__file__,'dependency_directory':str(Path(np.__file__).parent)})
    print(json.dumps(native({'face_counts':d['face_classification_counts'],'stability':summaries,'nuisance':costs}),ensure_ascii=False,indent=2))
if __name__=='__main__':main()
