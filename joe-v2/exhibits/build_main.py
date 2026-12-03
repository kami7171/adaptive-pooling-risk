"""Rebuild seven main tables and four vector figures from the bundled aggregates."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import transforms
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, NullLocator
import numpy as np

from main_tables import create

HERE = Path(__file__).resolve().parent
INK, BLUE, OCHRE, MID = "#262a2d", "#214e69", "#854923", "#565960"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["DejaVu Serif"], "mathtext.fontset":"dejavuserif",
    "font.size":9, "axes.labelsize":9, "xtick.labelsize":8, "ytick.labelsize":8,
    "axes.edgecolor": "#777777", "axes.linewidth": .6, "xtick.major.width": .6,
    "ytick.major.width": .6, "text.color":INK, "axes.labelcolor": INK,
    "axes.spines.top":False, "axes.spines.right":False, "pdf.fonttype":42,
    "lines.solid_capstyle":"round", "lines.dash_capstyle":"butt"
})


def rows(name):
    with (HERE / "data" / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def finish(fig, out, name):
    fig.savefig(out / (name+".pdf"), metadata={"CreationDate":None,"ModDate":None})
    plt.close(fig)


def coupling(out):
    data = rows("coupling.csv")
    fig, ax = plt.subplots(figsize=(5.95,2.82))
    fig.subplots_adjust(left=.122, right=.71, bottom=.205, top=.945)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Number of receivers, $N$")
    ax.set_ylabel("Squared coupling, $t_N^2$")
    ax.set_xlim(2.7,1.55e6)
    ax.set_ylim(.006,560)
    ax.set_xticks([4,64,1024,16384,262144],["4","64","1,024","16,384","262,144"])
    ax.set_yticks([.01,.1,1,10,100],["0.01","0.1","1","10","100"])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_minor_locator(NullLocator())
    ax.grid(axis="y", color=".89", lw=.53)
    ax.axhline(1,color=".48",ls=(0,(2,3)),lw=.75)
    for key, label, symbol, color, line in [
        ("expected","Predictable\n$a+d$","o",BLUE,"-"),
        ("moving_mix","Shrinking tilt\n$a+(1+N^{-1/4})d$","s",MID,"--"),
        ("fixed_mix","Fixed tilt\n$a+1.25d$","^",OCHRE,"-.")]:
        fit = sorted((r for r in data if r["report"]==key),key=lambda r:int(r["reported_rows"]))
        x = [int(r["reported_rows"]) for r in fit]
        y = [float(r["rho_over_sqrt_N"]) for r in fit]
        ax.plot(x,y,ls=line,marker=symbol,color=color,ms=3.3,lw=1.25,markerfacecolor="white")
        trans = transforms.blended_transform_factory(ax.transAxes,ax.transData)
        ax.text(1.025,y[-1],label,transform=trans,va="center",fontsize=8.25,color=color,linespacing=1.2)
    finish(fig,out,"direction")


def sector(out):
    fig, ax = plt.subplots(figsize=(5.95,2.93))
    fig.subplots_adjust(left=.121,right=.965,bottom=.22,top=.95)
    x = np.linspace(0,1,301)
    ax.axhline(0,color=".46",lw=.82)
    ax.axvline(1/3,color=".7",lw=.65,ls=(0,(2,3)))
    ax.plot(x,(1-x)*(3*x-1),color=BLUE,lw=1.65)
    ax.plot(x,-3*x*(1-x),color=OCHRE,ls=(0,(5,2)),lw=1.65)
    ax.scatter([1/3,1],[0,0],s=24,facecolors="white",edgecolors=BLUE,lw=1.0,zorder=4,clip_on=False)
    ax.set_xlim(0,1); ax.set_ylim(-1.12,.48)
    ax.set_xlabel("Sector weight on members with a positive departure")
    ax.set_ylabel(r"Leading $(R_J-R_P)/\pi_a$")
    ax.set_yticks([-1,-.5,0,.25],["−1.00","−0.50","0","0.25"])
    ax.set_xticks([0,1/3,2/3,1],["0",r"$1/3$",r"$2/3$","1"])
    ax.text(.61,.353,"Sector mean",color=BLUE,fontsize=8.3)
    ax.text(.48,-.93,"Within-sector deviations",color=OCHRE,ha="center",fontsize=8.3)
    ax.annotate("Equal leading mean risk",xy=(1/3,0),xytext=(.05,.27),fontsize=7.8,
                arrowprops=dict(arrowstyle="-",color=".43",lw=.65,shrinkB=3),ha="left")
    finish(fig,out,"sector")


def direction(out):
    data = rows("retention_effect.csv")
    levels = ("metric","mom","target","raw")
    fig, ax = plt.subplots(figsize=(6.05,3.1))
    fig.subplots_adjust(left=.27,right=.96,bottom=.22,top=.83)
    ax.axvline(0,color=".44",ls="--",lw=.85)
    for design,color,mark,offset in (("common6",BLUE,"o",.115),("common12",OCHRE,"s",-.115)):
        for i,level in enumerate(levels):
            a, = [r for r in data if r["design"]==design and r["level"]==level]
            m,lo,hi = [float(a[k]) for k in ["estimate","lower95","upper95"]]
            ax.errorbar(m,3-i+offset,xerr=[[m-lo],[hi-m]],fmt=mark,mfc=color if design=="common6" else "white",
                        mec=color,color=color,ms=4.3,capsize=2.7,elinewidth=1,lw=1)
            if level=="mom" and design=="common6":
                ax.annotate("Primary",xy=(m,3-i+offset),xytext=(-15,8),textcoords="offset points",
                            fontsize=7.5,ha="right",color=BLUE)
    ax.set_xlim(-1.62,.25); ax.set_ylim(-.42,3.47)
    ax.set_yticks([3,2,1,0],[r"Metric   $1/v_{\rm add}$",r"Moment   $1/\sqrt{N}$",
                              r"Target scale   $N^{-1/4}$","Full retention   1"])
    ax.xaxis.set_major_locator(FixedLocator([-1.5,-1,-.5,0]))
    ax.set_xlabel(r"Tilted minus predictable change in member $J-P$ risk ($T\times$ MSE)")
    ax.spines["left"].set_visible(False); ax.tick_params(axis="y",length=0,pad=6)
    ax.grid(axis="x",color=".88",lw=.55); ax.set_axisbelow(True)
    keys=[Line2D([],[],color=c,marker=m,ls="",ms=4.6,mfc=f) for c,m,f in
          [(BLUE,"o",BLUE),(OCHRE,"s","white")]]
    fig.legend(keys,["6 receivers (512 histories)","12 receivers (192 histories)"],frameon=False,
               ncols=2,loc="upper center",bbox_to_anchor=(.55,.99),fontsize=8.1,columnspacing=1.8,handletextpad=.25)
    finish(fig,out,"strength_direction")


def stocks(out):
    fixed = rows("adjustment_path.csv")
    stop = rows("dispersion_rule.csv")
    frac = 100*float(rows("rule_fraction.csv")[0]["mean_fraction"])
    fig, axs = plt.subplots(1,2,figsize=(6.8,3.04))
    fig.subplots_adjust(left=.122,right=.984,wspace=.42,bottom=.31,top=.88)
    for ax,loss,metric,title,ylabel in zip(axs,("funded_QLIKE","dispersion_MAE_bp"),
              ("funded_QLIKE","dispersion_vol_MAE_bp"),("A. Funded portfolio","B. Between-sector dispersion"),
              ("Change in QLIKE","Change in volatility MAE (bp)")):
        sequence = [next(r for r in fixed if r["loss"]==loss and r["rule"]==rule)
                    for rule in ("base","quarter","half","three_quarters","full")]
        m,lo,hi=np.array([[float(r[k]) for k in ("delta","lo20","hi20")] for r in sequence]).T
        x=np.arange(0,101,25)
        ax.axhline(0,color=".43",lw=.7)
        ax.grid(axis="y",color=".89",lw=.5); ax.set_axisbelow(True)
        ax.plot(x,m,color=BLUE,lw=1.05)
        ax.errorbar(x,m,yerr=[m-lo,hi-m],fmt="o",ms=4,color=BLUE,mfc="white",capsize=2.7,elinewidth=.9)
        d, = [r for r in stop if r["metric"]==metric]
        val,low,high=[float(d[k]) for k in ("delta","lo20","hi20")]
        ax.errorbar(frac,val,yerr=[[val-low],[high-val]],fmt="D",ms=4.8,color=OCHRE,
                    capsize=2.7,elinewidth=1.1,zorder=4)
        ax.set(title="",xlabel="Funded adjustment (%)",ylabel=ylabel,xticks=x,xlim=(-6,106))
        ax.set_title(title,fontsize=9.3,loc="left",fontweight="bold",pad=7)
    keys=[Line2D([],[],color=BLUE,marker="o",lw=1.1,ms=4,mfc="white"),
          Line2D([],[],color=OCHRE,marker="D",ls="",ms=5)]
    fig.legend(keys,["Fixed fraction","Stop at the dispersion forecast"],ncols=2,frameon=False,
               loc="lower center",bbox_to_anchor=(.5,.004),fontsize=8.1,columnspacing=1.8)
    finish(fig,out,"stock_decisions")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path,default=HERE.parent / "paper" / "tables")
    out=parser.parse_args().out
    out.mkdir(parents=True,exist_ok=True)
    create(out)
    for draw in (coupling,sector,direction,stocks):
        draw(out)


if __name__=="__main__":
    main()
