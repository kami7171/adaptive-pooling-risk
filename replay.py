"""Regenerate the published exhibits using saved records. No parameter fitting."""
import argparse, csv, json, math, statistics, subprocess, sys
from collections import defaultdict
from pathlib import Path
ROOT=Path(__file__).resolve().parent; SAVED=ROOT/'saved'
def rows(file):
    with file.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write(file,data):
    with file.open('w',newline='',encoding='utf8') as f:
        writer=csv.DictWriter(f,fieldnames=list(data[0]));writer.writeheader();writer.writerows(data)
def groups(data,fields):
    result=defaultdict(list)
    for r in data:result[tuple(r[k] for k in fields)].append(r)
    return result
def close(x,y,tol=2e-11):
    if not math.isclose(float(x),float(y),rel_tol=tol,abs_tol=tol):raise ValueError((x,y,tol))
def means(data,keys):
    return {k:statistics.mean(float(r[k]) for r in data) for k in keys}
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',required=True,type=Path);a=p.parse_args()
    out=a.out.resolve();out.mkdir(parents=True,exist_ok=False);dyn=SAVED/'dynamic'
    from relative_reports import evaluate as relative_errors
    write(out/'relative_responses.csv',relative_errors(ROOT))
    from fitted_checks import verify
    (out/'fitted_check.json').write_text(json.dumps(verify(ROOT),indent=2))
    pop=json.loads((dyn/'population_certificate.json').read_text())['cases'];tab=[]
    for i,g in enumerate(pop):
        vals={k:statistics.mean(g[k]) for k in ['v','omega','chi','sigma2']}
        tab.append(dict(type=i+1,**{k:f'{v:.6f}' for k,v in vals.items()}))
    write(out/'table1.csv',tab)
    cells=groups(rows(dyn/'panel_results.csv'),['N','T']);ref=groups(rows(dyn/'comparison_summary.csv'),['N','T','loss']);decom=groups(rows(dyn/'panel_decomposition.csv'),['N','T'])
    table=[];pieces=[];rmse=[]
    for (N,T),data in cells.items():
        if sorted(int(r['rep']) for r in data)!=list(range(512)):raise ValueError('Panel coverage')
        od={r['rep']:r for r in decom[N,T]}
        for loss in ['ind','grp']:
            j=[float(r[loss+'_joint']) for r in data];q=[float(r[loss+'_P']) for r in data]
            diff=[x-y for x,y in zip(j,q)]
            for r,d in zip(data,diff):
                rec=od[r['rep']];close(d,float(rec[loss+'_cross'])+float(rec[loss+'_square']),2e-9)
            est=statistics.mean(diff);se=statistics.stdev(diff)/math.sqrt(len(diff))
            lo,hi=est-2.745753*se,est+2.745753*se
            line=dict(N=N,T=T,loss=loss,joint=statistics.mean(j),P=statistics.mean(q),difference=est,mcse=se,simultaneous_lower=lo,simultaneous_upper=hi)
            for k in list(line)[3:]:close(line[k],ref[N,T,loss][0][k],2e-8 if k.startswith('simultaneous') else 2e-11)
            table.append(line)
            pieces.append(dict(N=N,T=T,loss=loss,cross=statistics.mean(float(x[loss+'_cross']) for x in od.values()),square=statistics.mean(float(x[loss+'_square']) for x in od.values())))
            j0,q0=(math.sqrt(line[k]/(int(N)*int(T))) for k in ('joint','P'))
            rmse.append(dict(N=N,T=T,loss=loss,joint=j0,P=q0,change_percent=100*(j0/q0-1)))
    write(out/'table2.csv',table);write(out/'table_S2_terms.csv',pieces);write(out/'rmse.csv',rmse)
    gaussian=rows(dyn/'gaussian_reference.csv');const=json.loads((dyn/'theory_constants.json').read_text())
    tab=[{k:r[k] for k in ['N','ind_delta','ind_delta_se','grp_delta','grp_delta_se','zero']} for r in gaussian]
    tab.append(dict(N='limit',ind_delta=const['CI'],ind_delta_se='',grp_delta=const['CG'],grp_delta_se='',zero=const['zero']))
    write(out/'table3.csv',tab)
    # Independent checks against the numbers typeset in the source, after rounding.
    fixed=json.loads((ROOT/'checks/printed_tables.json').read_text())
    for i,r in enumerate(rows(out/'table1.csv')):
        if list(r.values())!=fixed['table1'][i]:raise ValueError(('Table 1',r))
    for r,pr in zip(table,fixed['table2'],strict=True):
        if [r[k] for k in ['N','T','loss']]!=pr[:3]:raise ValueError(pr)
        for k,val in zip(list(r)[3:],pr[3:],strict=True):close(r[k],val,5.01e-6)
    for r,pr in zip(tab,fixed['table3'],strict=True):
        for k in ['ind_delta','ind_delta_se','grp_delta','grp_delta_se','zero']:
            if r[k]!='':close(r[k],pr[k],.00005001 if k=='zero' else .000000501)
    subprocess.run([sys.executable,str(ROOT/'analysis/evaluate_extension.py'),'--output',str(out/'curves')],check=True)
    for name in ['critical_boundary.csv','local_slack.csv']:
        for r,expected in zip(rows(out/'curves'/name),rows(ROOT/'checks'/name),strict=True):
            for k in r:close(r[k],expected[k])
    subprocess.run([sys.executable,str(ROOT/'analysis/paired.py'),str(out/'table2.csv'),str(out/'curves')],check=True)
    subprocess.run([sys.executable,str(ROOT/'analysis/subsets/draw_curves.py'),str(out/'curves/reporting_curves.pdf')],check=True)
    for folder,raw,reference,ids,fields in [
        ('named','dynamic_reports','dynamic_report_cells',['N','T','partition','block'],['J','P','A','J_P','J_A','P_A']),
        ('subsets','dynamic_panels','dynamic_cells',['N','T'],['J_P','K_P','B_P','B_K'])]:
        gold=groups(rows(SAVED/folder/(reference+'.csv')),ids);rr=[]
        for key,data in groups(rows(SAVED/folder/(raw+'.csv')),ids).items():
            if len(data)!=512 or len({r['rep'] for r in data})!=512:raise ValueError(key)
            line=dict(zip(ids,key))
            for k in fields:
                vs=[float(r[k]) for r in data];line[k]=statistics.mean(vs);line[k+'_MCSE']=statistics.stdev(vs)/math.sqrt(len(vs))
                for lab in [k,k+'_MCSE']:close(line[lab],gold[key][0][lab])
            rr.append(line)
        if len(rr)!=len(gold):raise ValueError(folder)
        write(out/(folder+'_risks.csv'),rr)
    print('PASS: Tables 1-3, both main figures, companion plots, named and subset risks from saved simulation results.')
if __name__=='__main__':main()

