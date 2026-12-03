"""Re-typeset main-table cells at their original precision."""
import csv
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
END = r" \\"


def scalar(cell):
    if cell == "---":
        return r"\textemdash"
    if cell.startswith(r"\("):
        return cell
    if cell.startswith("$"):
        return cell
    return "$" + cell.replace(" (", r"\;(") + "$"


def line(cells):
    return " & ".join(cells) + END


def split_mcse(cell):
    match = re.fullmatch(r"([+-]?[\d.]+) \(([\d.]+)\)", cell)
    assert match, cell
    return [scalar(x) for x in match.groups()]


def panel(label, columns):
    return r"\multicolumn{" + str(columns) + r"}{@{}l}{\emph{" + label + "}}" + END


def create(out):
    cells = json.loads((HERE / "data/published_cells.json").read_text(encoding="utf8"))
    tables = {}
    h = [r"& \multicolumn{2}{c}{Original MOM} & \multicolumn{2}{c}{Retention floor} & \multicolumn{2}{c}{$\Delta(J-P)$}" + END,
         r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(l){6-7}",
         line(["Response and loss", "$P_0$", "$J_{00}$", "$P_1$", "$J_{11}$", "Change", "MCSE"])]
    body = []
    for i, row in enumerate(cells["strength"]):
        if i == 2:
            body.append(r"\addlinespace[.45ex]")
        body.append(line([row[0], *map(scalar, row[1:5]), *split_mcse(row[5])]))
    tables["strength"] = ("lrrrrrr", h, body)

    h = [r"& \multicolumn{2}{c}{List assignment} & & \multicolumn{2}{c}{Synchronous $-$ opposite}" + END,
         r"\cmidrule(lr){2-3}\cmidrule(l){5-6}",
         line(["Fit", "Opposite", "Synchronous", "Row average", "Change", "MCSE"])]
    body = []
    for i, row in enumerate(cells["lists"]):
        if i in (0, 3):
            if i:
                body.append(r"\addlinespace[.55ex]")
            body.append(panel(["Mean of the two sectors", "Half-difference between sectors"][i//3], 6))
        fit = {"P": "$P$", "J": "$J$", "J-P": "$J-P$"}[row[1]]
        body.append(line([r"\quad " + fit, *map(scalar, row[2:5]), *split_mcse(row[5])]))
    tables["lists"] = ("lrrrrr", h, body)

    h = [r"& \multicolumn{2}{c}{Change in $J-P$ from synchronizing lists} & \multicolumn{2}{c}{Absolute risk, AA}" + END,
         r"\cmidrule(lr){2-3}\cmidrule(l){4-5}",
         line(["Floor", r"\shortstack{Raise shares on\\every list}", r"\shortstack{Raise shares only on\\positive-excess lists}", "$J_{AA}$", "$P_{AA}$"])]
    body = [line([row[0], *map(scalar, row[1:])]) for row in cells["list_retention"]]
    forecasts=json.loads((HERE/"data/fixed_prediction.json").read_text(encoding="utf8"))
    forecast_rows = [
        panel("A. Fixed assignments, AA minus AB",5),
        r"& \multicolumn{3}{c}{Before validation} & New panels" + END,
        r"\cmidrule(lr){2-4}\cmidrule(l){5-5}",
        line(["", "Activation only", "Continuous shift", "Archived shifts", "Full fit"]),
        line(["Change in $J-P$", *[scalar(m) for m,se in forecasts]]),
        line([r"\quad MCSE", *[scalar(se) for m,se in forecasts]]),
        r"\midrule", panel("B. Matched assignment probabilities, by retention floor",5)]
    tables["list_retention"] = ("lrrrr", forecast_rows + h, body)

    h = [line(["Loss or benchmark", "Risk difference", "Paired MCSE"])]
    body = []
    labels = ["Member levels", "Panel mean", "P, one classification", "P, crossed classifications",
              "Direct, one classification", "Direct, crossed classifications", "P benchmark", "Direct benchmark"]
    for i, row in enumerate(cells["count"]):
        if i in (0, 2, 6):
            if i:
                body.append(r"\addlinespace[.55ex]")
            body.append(panel({0: "Original fits, J minus P", 2: "Member loss after imposing a benchmark",
                               6: "Member loss from adding the second classification"}[i], 3))
        body.append(line([r"\quad " + labels[i], *map(scalar, row[1:])]))
    tables["count"] = ("lrr", h, body)

    h = [r"& \multicolumn{2}{c}{Finite network, estimate (MCSE)} & Conditional strong limit" + END,
         r"\cmidrule(lr){2-3}",
         line(["Preserved reports", "$N=8$, $m_N=5$", "$N=16$, $m_N=7$", r"$\lim\Delta/\pi_a$"])]
    body = [line([row[0], *map(scalar, row[1:])]) for row in cells["finite_network"]]
    tables["finite_network"] = ("lrrr", h, body)

    h = [r"& \multicolumn{2}{c}{Shared minus independent} & \multicolumn{1}{c}{Increment}" + END,
         r"\cmidrule(lr){2-3}\cmidrule(l){4-4}", line(["Response report", "$P$", "$J$", "$J-P$"])]
    body = []
    for i,row in enumerate(cells["roster_comparison"]):
        if i:
            body.append(r"\addlinespace[.7ex]")
        pairs = [re.fullmatch(r"\\\((.*?)\\;\\,\[(.*)\]\\\)", cell).groups() for cell in row[1:]]
        body.append(line([row[0], *["$"+m+"$" for m,band in pairs]]))
        body.append(line([r"\quad\small 95\% interval",
                          *[r"{\small $[" + band + "]$}" for m,band in pairs]]))
    tables["roster_comparison"] = ("lrrr", h, body)

    h = [r"& Funded & Sector & \multicolumn{2}{c}{Dispersion}" + END,
         r"\cmidrule(l){4-5}", line(["Forecast", "QLIKE", "MAE (bp)", "MAE (bp)", "QLIKE"])]
    body = []
    for i,row in enumerate(cells["stock_decisions"]):
        if i in (0,5,7):
            if i:
                body.append(r"\addlinespace[.5ex]")
            body.append(panel({0:"Preserve P's sector blocks",5:"Allow sector blocks to move",
                               7:"Separate target forecasts"}[i],5))
        body.append(line([r"\quad " + row[0], *map(scalar,row[1:])]))
    with (HERE / "data/release_sectors.csv").open(encoding="utf8",newline="") as f:
        release={row["metric"]: row for row in csv.DictReader(f)}
    body.extend([r"\addlinespace[.5ex]",panel("Full adjustment, released minus fixed sector blocks",5)])
    diff,interval=[],[]
    for metric,p in (("funded_QLIKE",4),("sector_vol_MAE_bp",1),("dispersion_vol_MAE_bp",1),("dispersion_QLIKE",4)):
        d,low,hi=[float(release[metric][k]) for k in ("delta","lo20","hi20")]
        if metric=="funded_QLIKE":
            assert max(map(abs,(d,low,hi))) < 1e-12
            diff.append("$0$"); interval.append(r"\textemdash")
        else:
            diff.append(scalar(f"{d:+.{p}f}"))
            interval.append(r"{\small $["+f"{low:.{p}f},\\,{hi:.{p}f}"+"]$}")
    body.append(line([r"\quad Paired change", *diff]))
    body.append(line([r"\quad\small 95\% interval", *interval]))
    tables["stock_decisions"] = ("lrrrr", h, body)
    for name,(columns,header,body) in tables.items():
        tex = [r"\begin{tabular}{@{}" + columns + r"@{}}\toprule", *header, r"\midrule", *body,
               r"\bottomrule\end{tabular}", ""]
        (out / (name+".tex")).write_text("\n".join(tex), encoding="utf8")
