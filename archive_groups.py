"""Observed group reports for Appendix AA.2, using the frozen historical groups."""
from collections import defaultdict
import csv, math, statistics
from pathlib import Path
GROUPS={'7372':('ADBE','CRM','MSFT','ORCL'),'7370':('GOOGL','META')}
def by_month(daily):
    days=defaultdict(dict)
    for row in daily:
        key=row['date'];stock=row['symbol']
        if stock in days[key]:raise ValueError((key,stock))
        days[key][stock]=row
    if len(days)!=252:raise ValueError('Expected all 252 report dates')
    totals=defaultdict(list)
    for date,assets in sorted(days.items()):
        for sic,stocks in GROUPS.items():
            y,j,p=(statistics.mean(float(assets[s][k]) for s in stocks) for k in ('observed_y','h_joint','h_P'))
            for loss in ['QLIKE','MSE']:
                h=lambda f:y/f-1-math.log(y/f) if loss=='QLIKE' else (y-f)**2
                totals[date[:7],sic,loss].append((h(j),h(p)))
    return [dict(month=m,SIC=s,loss=l,days=len(v),sum_J=math.fsum(x for x,_ in v),sum_P=math.fsum(y for _,y in v)) for (m,s,l),v in totals.items()]
def summarize(months,gold=None):
    out=[]
    keys=[(g['SIC'],g['loss']) for g in gold] if gold else [(s,l) for s in GROUPS for l in ('QLIKE','MSE')]
    for i,(sic,loss) in enumerate(keys):
        sel=[r for r in months if r['SIC']==sic and r['loss']==loss]
        n=sum(int(r['days']) for r in sel)
        if n!=252 or len(sel)!=12:raise ValueError('Incomplete months')
        j,p=(math.fsum(float(r[k]) for r in sel)/n for k in ['sum_J','sum_P'])
        pct=100*(j/p-1)
        if gold:
            g=gold[i]
            if abs(j-float(g['J']))>1e-12 or abs(p-float(g['P']))>1e-12 or abs(pct-float(g['percent_relative_P']))>1e-9:raise ValueError(g)
        out.append(dict(SIC=sic,loss=loss,days=n,J=j,P=p,percent=pct))
    return out

def observed_tables(out):
    with (out/'forecasts.csv').open(encoding='utf-8-sig',newline='') as f:
        monthly=by_month(csv.DictReader(f))
    for name,data in [('monthly_sic.csv',monthly),('AA2_observed.csv',summarize(monthly))]:
        with (out/name).open('x',newline='',encoding='utf8') as f:
            writer=csv.DictWriter(f,data[0]);writer.writeheader();writer.writerows(data)
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('forecasts',type=Path);p.add_argument('out',type=Path);a=p.parse_args()
    with a.forecasts.open(encoding='utf-8-sig',newline='') as f:rows=by_month(csv.DictReader(f))
    with a.out.open('x',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)

