from pathlib import Path
import sys, csv, math, os
import numpy as np
OUT=Path(sys.argv[1])
def csvread(f):
    with f.open(encoding='utf-8-sig',newline='') as fh:return list(csv.DictReader(fh))

os.environ['MPLCONFIGDIR']=str(OUT/'mpl_cache')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import date
rows=csvread(OUT/'daily_losses.csv');g=csvread(OUT/'group_forecasts.csv')
tt=[date.fromisoformat(r['date']) for r in rows]
fig,axes=plt.subplots(3,1,figsize=(10,10),sharex=True,layout='constrained')
colors={'joint':'#156c9e','P':'#b25524','mean60':'#6e7e3e'}
axes[0].plot(tt,[float(r['observed_mean_y']) for r in g],color='#b2bbc2',lw=.9,label='Observed group mean RV',zorder=1)
for k,label in [('joint','Joint update'),('P','Target-preserving P'),('mean60','Past 60-day mean')]:
    axes[0].plot(tt,[float(r['h_'+k]) if r['h_'+k] else np.nan for r in g],color=colors[k],lw=1.35 if k!='P' else 1.0,ls='--' if k=='P' else '-',label=label,zorder=2 if k=='mean60' else 3)
axes[0].set_yscale('log');axes[0].set_ylabel('Normalized group RV\n(log scale)');axes[0].set_title('A. One-day group reports; joint and P almost overlap',loc='left',fontsize=11)
axes[0].legend(ncol=2,frameon=False,fontsize=9,loc='upper right')
axes[1].plot(tt,[float(r['group_report_shift']) if r['group_report_shift'] else np.nan for r in rows],color='#156c9e',lw=1.15,label='Signed group report change')
axes[1].plot(tt,[float(r['mean_absolute_report_shift']) if r['mean_absolute_report_shift'] else np.nan for r in rows],color='#b25524',lw=1.05,label='Mean absolute individual change')
axes[1].axhline(0,color='#657581',lw=.7);axes[1].set_title('B. Report changes from the final rule: joint minus P',loc='left',fontsize=11);axes[1].set_ylabel('Normalized RV units');axes[1].legend(frameon=False,fontsize=9)
for target,col,label in [('individual','#156c9e','Average individual loss'),('group','#b25524','Group-mean loss')]:
    dv=np.array([float(r[target+'_QLIKE_joint_minus_P']) if r[target+'_QLIKE_joint_minus_P'] else np.nan for r in rows]);axes[2].plot(tt,np.cumsum(dv),color=col,lw=1.6,label=label)
axes[2].axhline(0,color='#657581',lw=.7);axes[2].set_title('C. Cumulative paired QLIKE difference; below zero favors joint',loc='left',fontsize=11);axes[2].set_ylabel('Cumulative loss difference');axes[2].legend(frameon=False,fontsize=9)
for ax in axes:
    ax.grid(alpha=.18);ax.spines[['top','right']].set_visible(False)
axes[-1].xaxis.set_major_locator(mdates.MonthLocator());axes[-1].xaxis.set_major_formatter(mdates.DateFormatter('%b'))
axes[-1].set_xlim(tt[0],tt[-1]);axes[-1].set_xlabel('2019 evaluation dates (retrospective development data)')
fig.savefig(OUT/'report_path.png',dpi=200)
fig.savefig(OUT/'report_path.svg')
plt.close(fig)
print(OUT/'report_path.png')
