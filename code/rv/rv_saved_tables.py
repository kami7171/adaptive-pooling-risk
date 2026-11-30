"""Format Appendix Z directly from completed, frozen CSV/JSON files. No fitting or new inference."""
from pathlib import Path
import argparse
import csv,json,hashlib
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('out',type=Path)
parser.add_argument('--data',type=Path,required=True,help='Directory with outputs from an authorized RV run')
args=parser.parse_args()
ROOT=args.out.resolve()
DATA=args.data.resolve()
DEST=ROOT/'Z';DEST.mkdir(parents=True,exist_ok=True)
def rows(name):
    with (DATA/name).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def js(name):return json.loads((DATA/name).read_text(encoding='utf-8'))
def table(caption,header,data,columns,notes=''):
    s='\\begin{center}\\small\n\\textbf{'+caption+'}\\par\\medskip\n\\begin{tabular}{'+columns+'}\n\\toprule\n'
    s+=' & '.join(header)+r' \\'+'\n'+r'\midrule'+'\n'
    for row in data:s+=' & '.join(str(x) for x in row)+r' \\'+'\n'
    s+=r'\bottomrule'+'\n'+r'\end{tabular}'+'\n'+r'\end{center}'+'\n'
    if notes:s+='{\\small '+notes+'}\\par\\medskip\n'
    return s
def write(name,s): (DEST/name).write_text(s,encoding='utf-8')
label={'individual':'Individual','group':'Group'};rule={'joint':'Joint','P':'P','mean60':'60-day mean'}
a=js('analysis.json');d=js('descriptive_summary.json')
data=[[label[r['target']],rule[r['rule']]]+[f"{r[k]:.8f}" for k in ['QLIKE_deviance','MSE','RMSE']] for r in a['levels']]
s=table('Table Z.1. Annual report losses and paired comparisons',['Target','Rule','QLIKE','MSE','RMSE'],data,'llrrr','Panel A. Individual loss averages over stocks and dates; group loss evaluates the daily mean report against the mean observed standardized RV1. RMSE is the square root of the corresponding average MSE.')
data=[[label[r['target']],r['loss'],f"{r['paired_mean_difference']*1e4:+.6f}",f"{r['relative_difference_percent']:+.6f}\\%"] for r in a['primary_and_secondary']]
s+=table('Panel B. Joint minus P',['Target','Loss',r'$10^4\times$ paired difference','Relative difference'],data,'llrr','All 252 dates enter each pair. Negative values favor joint. Percentages divide by P\'s loss; QLIKE uses the nonnegative deviance. These are descriptive point comparisons, not sampling intervals.')
write('annual.tex',s)
m=rows('monthly_diagnostics.csv')
data=[[r['month'][5:],f"{float(r['tau']):.6f}",r['target_difference_receivers'],r['joint_H_receivers']+'/'+r['P_H_receivers'],r['joint_K_receivers']+'/'+r['P_K_receivers'],f"{float(r['mean_D_difference']):+.6f}"] for r in m]
write('contact.tex',table('Table Z.2. Monthly strength and constraint contact',['Month',r'MOM variance $S/T$',r'Changed $D_i$',r'$H$: J/P',r'$K$: J/P',r'$\bar D^J-\bar D^P$'],data,'lrrrrr','Each month contains six receivers. Contact counts may overlap between H and K. January--March have exactly zero MOM; June has positive MOM but equal outputs. P clips no target in any month.'))
c=d['nuisance_costs']
data=[['Conditional nuisance quadratic',f"{c['mean_P_minus_joint_nuisance_cost_all72']:.9f}",f"{c['max_P_minus_joint_nuisance_cost']:.9f}"],['Full final quadratic',f"{c['mean_P_minus_joint_total_quadratic_all72']:.9f}",f"{c['max_P_minus_joint_total_quadratic']:.9f}"],['Nonlinear training log loss',f"{c['mean_P_minus_joint_training_log_loss_all72']:.9f}",'See text']]
write('nuisance.tex',table('Table Z.3. Criterion cost of preserving the target',['Criterion: P minus joint','Mean over 72','Maximum'],data,'lrr','The first two rows use the same final quadratic criterion and estimated covariance as the two procedures. The last row uses the original logarithmic training loss; it has a negative exception for META in September. No nuisance-parameter MSE is observed.'))
monthly=rows('monthly_losses.csv');quarter=rows('quarterly_comparisons.csv');targets=[('individual','QLIKE'),('group','QLIKE'),('individual','MSE'),('group','MSE')]
data=[]
for month in [r['month'] for r in m]:
    data.append([month[5:]]+[f"{float(next(r for r in monthly if r['month']==month and r['target']==target and r['loss']==loss)['paired_mean_difference'])*1e4:+.6f}" for target,loss in targets])
s=table('Table Z.4. Monthly and quarterly paired loss differences',['Month','Ind. QLIKE','Grp. QLIKE','Ind. MSE','Grp. MSE'],data,'lrrrr',r'All entries are multiplied by $10^4$; negative values favor joint. The full set of months is shown.')
data=[[str(q)]+[f"{float(next(r for r in quarter if r['quarter']==str(q) and r['target']==target and r['loss']==loss)['paired_mean_difference'])*1e4:+.6f}" for target,loss in targets] for q in range(1,5)]
s+=table('Quarterly summaries',['Quarter','Ind. QLIKE','Grp. QLIKE','Ind. MSE','Grp. MSE'],data,'lrrrr','Quarter 4 favors P at both levels under both losses. Quarter 1 is an exact output tie.')
write('monthly.tex',s)
data=[[label[r['target']],r['loss'],f"{r['leave_one_month_min']*1e4:+.5f}",f"{r['leave_one_month_max']*1e4:+.5f}",f"{r['august_net_contribution_percent']:.2f}",f"{r['top5_absolute_contribution_fraction']*100:.2f}"] for r in d['stability']]
write('stability.tex',table('Table Z.5. Descriptive concentration and sensitivity',['Target','Loss','LOO min.','LOO max.',r'August (\%)',r'Top five (\%)'],data,'llrrrr',r'LOO removes one month at a time and reports the range of remaining mean differences multiplied by $10^4$; it is not a confidence interval. August is its share of the signed annual net difference. Top five is the share of absolute daily differences contributed by the five largest such dates. All dates remain in the primary comparison.'))
data=[[label[r['target']],f"{r['mean_square_component']:.9f}",f"{r['mean_cross_component']:.9f}",f"{r['sum']:.9f}"] for r in d['MSE_decomposition']]
write('decomposition.tex',table('Table Z.6. Annual squared report-error decomposition',['Target','Squared change','Cross term','Total J--P'],data,'lrrr','Individual components average stock-specific identities; group components use the daily group means. Neither is a coefficient-risk decomposition.'))
sources=['analysis.json','descriptive_summary.json','monthly_diagnostics.csv','monthly_losses.csv','quarterly_comparisons.csv']
manifest={'scope':'formatting saved results only; no new statistical calculation, fit or test','sources':{n:hashlib.sha256((DATA/n).read_bytes()).hexdigest() for n in sources},'tables':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(DEST.glob('*.tex'))},'rows':{'annual_levels':6,'annual_pairs':4,'monthly_contacts':12,'monthly_losses':12,'quarterly_losses':4,'stability':4,'nuisance_criteria':3,'decomposition':2}}
(ROOT/'Z/table_binding.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
print(json.dumps(manifest['rows']))
