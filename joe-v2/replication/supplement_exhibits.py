"""Re-layout the eight supplement tables and redraw Figure T.1 from archived aggregates."""
import argparse
import csv
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
RULE = r"\\"


def tabular(name, columns, header, out):
    old = (HERE / "supp_source" / f"{name}.tex").read_text(encoding="utf8")
    body = old.split(r"\midrule", 1)[1].split(r"\bottomrule")[0]
    rows = []
    for line in body.strip().splitlines():
        line = line.strip()
        if not line.endswith(RULE):
            raise ValueError(f"Invalid archived row in {name}: {line}")
        rows.append([field.strip() for field in line[:-2].split("&")])

    def cell_parts(value, index):
        if index == 0 or value.startswith("$") or value == "---":
            return value, ""
        if value.startswith(r"\shortstack[r]{") and value.endswith("}"):
            value = value[len(r"\shortstack[r]{"):-1].replace(RULE, " ")
        pair = re.fullmatch(r"([+-]?[\d.]+)\s+(\([^)]*\)|\[[^]]*\])", value)
        if pair:
            return "$" + pair[1] + "$", "$" + pair[2].replace(", ", r",\,") + "$"
        if re.fullmatch(r"[+-]?\d[\d.,]*|\[[^]]+\]", value):
            number = value.replace(", ", r",\,") if value.startswith("[") else value.replace(",", "{,}")
            return "$" + number + "$", ""
        return value, ""

    result = [r"\begin{tabular}{@{}" + columns + r"@{}}\toprule", header]
    layout = {
        "finance": {0}, "sources": {0, 2}, "external": {0, 2},
        "decision_periods": {1, 7}, "list_forecasts": {1, 3},
        "list_boundaries": {2, 4}, "list_levels": {2}, "sector_decisions": set(),
    }
    for i, row in enumerate(rows):
        if i in layout[name] and i > 0:
            result.append(r"\midrule" if name == "decision_periods" and i == 7 else r"\addlinespace[.45ex]")
        if name == "decision_periods" and row[0] == "Transfer":
            row[0] = "All evaluation dates"
        if name == "decision_periods" and row[0] == "2018":
            row[0] = "2018 (development)"
        if name == "decision_periods" and row[0] == "2026":
            row[0] = "2026 through Oct."
        if name == "list_forecasts":
            row[0] = {"24 prices, slack":r"24 prices, $s=1$"}.get(row[0], row[0])
        values, intervals = zip(*(cell_parts(cell, j) for j, cell in enumerate(row)))
        result.append(" & ".join(values) + RULE)
        if any(intervals):
            result.append(" & ".join(intervals) + RULE)
            if i + 1 < len(rows):
                result.append(r"\addlinespace[.25ex]")
    result.append(r"\bottomrule\end{tabular}")
    (out / f"{name}.tex").write_text("\n".join(result) + "\n", encoding="utf8")


def plot(out):
    def load(name):
        with (HERE / "inputs" / f"{name}.csv").open(newline="") as stream:
            return list(csv.DictReader(stream))

    periods = ["2019", "2022", "2023", "2024", "2025", "2026", "transfer"]
    labels = periods[:5] + ["2026*", "Pooled"]
    y = np.arange(len(labels))[::-1]
    margins = load("protected_margins")
    dispersion = load("dispersion_sensitivity")
    with plt.rc_context({"font.family":"DejaVu Serif", "font.size":8.2, "pdf.fonttype":42,
                         "axes.spines.right":False, "axes.spines.top":False, "axes.spines.left":False,
                         "axes.linewidth":.6, "xtick.major.width":.6}):
        fig, axes = plt.subplots(1, 2, figsize=(6.45, 3.7), sharey=True)
        for ax in axes:
            ax.axhspan(-.43, .45, color=".946", zorder=-2)
            ax.axhline(.52, color=".72", lw=.6)
            ax.grid(axis="x", color=".89", linewidth=.48)
            ax.tick_params(axis="y", length=0, pad=5)
            ax.set_axisbelow(True)
            ax.set_ylim(-.5, 6.6)
        ax = axes[0]
        for method, label, color, marker, off in [
                ("J","Joint fit","#222222","o",.20),
                ("one","One response fixed","#396377","s",0),
                ("two","Two responses fixed","#996536","^",-.20)]:
            rows = {r["period"]:r for r in margins if r["method"] == method
                    and r["metric"] == "absolute_scenario_gap_to_P_bps"}
            ax.scatter([float(rows[p]["level"]) for p in periods], y + off, s=18, marker=marker,
                       color=color, facecolor="white" if method=="one" else color, label=label, zorder=3)
        ax.set_yticks(y,labels)
        ax.set_title("A   Stress response",loc="left",fontsize=10,fontweight="bold")
        ax.set_xlabel("Absolute distance from P (bp)")
        ax.legend(loc="upper left", bbox_to_anchor=(-.015,-.20), fontsize=7.4,
                  frameon=False, ncol=1, handlelength=1.4, borderpad=0,labelspacing=.32)
        ax = axes[1]
        ax.axvline(0, color=".32", lw=.85)
        for method, label, color, marker, off in [
                ("block_protected","Keep sector blocks","#222222","o",.14),
                ("member_only_match","Keep member variances","#396377","s",-.14)]:
            rows = {r["subset"]:r for r in dispersion if r["table"] == method
                    and r["metric"] == "absolute_vol_bps"}
            samples = [rows["all" if p=="transfer" else p] for p in periods]
            value, lo, hi = [np.array([float(r[key]) for r in samples]) for key in ["delta","lo20","hi20"]]
            ax.errorbar(value, y + off, xerr=[value-lo,hi-value], fmt=marker, color=color,
                        mfc="white" if off < 0 else color, ms=3.8, lw=.85, capsize=2.3,
                        label=label, zorder=3)
        ax.set_title("B   Dispersion forecast",loc="left",fontsize=10,fontweight="bold")
        ax.set_xlabel("Change in volatility MAE from P (bp)")
        ax.legend(loc="upper left", bbox_to_anchor=(-.015,-.20),fontsize=7.4,
                  frameon=False,ncol=1,handlelength=1.6,borderpad=0,labelspacing=.32)
        fig.subplots_adjust(left=.094,right=.98,top=.90,bottom=.32,wspace=.19)
        fig.savefig(out / "stock_reports.pdf", metadata={"CreationDate":None,"ModDate":None})
        plt.close(fig)


def main(out):
    out.mkdir(parents=True,exist_ok=True)
    tables = {
        "sources": ("rrrr", r" & & \multicolumn{2}{c}{Coefficient MSE (MCSE)}\\\cmidrule(l){3-4}Separation $\lambda$ & Dates & Total response & Source 1\\\midrule"),
        "external": ("rrrrr", r" & & \multicolumn{2}{c}{Level risk [simultaneous 95\% interval]} & Within-panel risk\\\cmidrule(lr){3-4}$N$ & $T$ & Member & Panel mean & Deviation (MCSE)\\\midrule"),
        "finance": ("lrrrrr", r"& \multicolumn{3}{c}{Observed variance forecast} & \multicolumn{2}{c}{Calibrated mean MSE}\\\cmidrule(lr){2-4}\cmidrule(l){5-6}SIC (stocks) & J QLIKE & P QLIKE & Diff.\ (\%) & Anchor & Midpoint\\\midrule"),
        "list_forecasts": ("lrrrr", r"& \multicolumn{3}{c}{Before validation} & Validation\\\cmidrule(lr){2-4}\cmidrule(l){5-5}Panel & Activation only & Continuous shift & Archived shifts & New histories\\\midrule"),
        "list_boundaries": ("llrrrr", r"& & \multicolumn{3}{c}{Fixed lists, AA minus AB} & Matched lists\\\cmidrule(lr){3-5}\cmidrule(l){6-6}Panel & Floor & Sector 2 & Equal mean & Half-difference & Equal mean\\\midrule"),
        "list_levels": ("lrrr", r"& \multicolumn{2}{c}{Absolute mean risk} & Paired contrast\\\cmidrule(lr){2-3}\cmidrule(l){4-4}Assignment & J & P & J minus P\\\midrule"),
        "sector_decisions": ("lrrrr", r"& \multicolumn{2}{c}{Volatility MAE (bp)} & \multicolumn{2}{c}{Released minus fixed (bp)}\\\cmidrule(lr){2-3}\cmidrule(l){4-5}Sector & Fixed & Released & Change & Simultaneous 95\% band\\\midrule"),
        "decision_periods": ("lrrrrrr", r"& \multicolumn{3}{c}{Adjustment (days)} & Funded QLIKE & \multicolumn{2}{c}{Dispersion MAE (bp)}\\\cmidrule(lr){2-4}\cmidrule(lr){5-5}\cmidrule(l){6-7}Period & None & Part & Full & Change vs.\ P & vs.\ P & vs.\ trailing\\\midrule"),
    }
    for name, (columns, header) in tables.items():
        tabular(name,columns,header,out)
    plot(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,default=HERE.parent/"paper"/"tables")
    main(parser.parse_args().out)
