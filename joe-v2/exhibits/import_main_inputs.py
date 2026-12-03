"""Extract the released aggregate values displayed in the main paper. No vendor data."""
import argparse
import csv
import hashlib
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
EDITION = HERE.parent
DATA = HERE / "data"
TABLES = ("strength", "lists", "list_retention", "count", "finite_network", "roster_comparison", "stock_decisions")


def run(stock, simulation):
    DATA.mkdir(parents=True, exist_ok=True)
    manifest = {}

    def source(root, file):
        path = root / file
        manifest[f"{root.name}/{file}"] = hashlib.sha256(path.read_bytes()).hexdigest()
        return path

    saved = {}
    for table in TABLES:
        raw = source(stock, f"paper/tables/{table}.tex").read_text(encoding="utf-8")
        block = raw.split(r"\midrule", 1)[1].split(r"\bottomrule", 1)[0].strip()
        saved[table] = [[cell.strip() for cell in line.split(r"\\")[0].split("&")]
                        for line in block.splitlines() if line.strip()]
    (DATA / "published_cells.json").write_text(json.dumps(saved, indent=2) + "\n", encoding="utf-8")
    forecasts = source(stock, "paper/tables/list_forecasts.tex").read_text(encoding="utf8")
    row, = [line for line in forecasts.splitlines() if line.startswith("80 prices &")]
    four = re.findall(r"\\shortstack\[r\]\{([+-]?[\d.]+)\\\\.*?\(([\d.]+)\)",row)
    assert len(four) == 4
    (DATA / "fixed_prediction.json").write_text(json.dumps(four,indent=2)+"\n",encoding="utf8")

    def extract(root, file, name, fields, keep):
        with source(root, file).open(encoding="utf-8-sig", newline="") as f:
            out = [{k: r[k] for k in fields} for r in csv.DictReader(f) if keep(r)]
        with (DATA / name).open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(out)

    extract(simulation, "replication/results/information.csv", "coupling.csv",
            ["report", "reported_rows", "rho_over_sqrt_N"],
            lambda r: r["report"] in ("expected", "moving_mix", "fixed_mix"))
    extract(simulation, "experiments/GAP_V2_Phase2_Strength_Direction_20261202/results/direction_paired.csv",
            "retention_effect.csv", ["design", "level", "estimate", "lower95", "upper95", "scheduled"],
            lambda r: r["loss"] == "member" and r["quantity"] == "I" and r["design"] in ("common6", "common12"))
    extract(stock, "alignment_audit/tables/outcomes.csv", "adjustment_path.csv",
            ["rule", "loss", "delta", "lo20", "hi20", "n"],
            lambda r: r["period"] == "transfer" and r["loss"] in ("funded_QLIKE", "dispersion_MAE_bp")
            and r["rule"] in ("base", "quarter", "half", "three_quarters", "full"))
    extract(stock, "decision_tables/decision_scores.csv", "dispersion_rule.csv",
            ["metric", "delta", "lo20", "hi20", "n"],
            lambda r: r["period"] == "transfer" and r["rule"] == "two_report" and r["compared"] == "P"
            and r["metric"] in ("funded_QLIKE", "dispersion_vol_MAE_bp"))
    extract(stock, "decision_tables/decision_counts.csv", "rule_fraction.csv", ["period", "mean_fraction"],
            lambda r: r["period"] == "transfer")
    extract(stock, "decision_tables/decision_scores.csv", "release_sectors.csv",
            ["period", "rule", "compared", "metric", "delta", "lo20", "hi20", "n"],
            lambda r: r["period"] == "transfer" and r["rule"] == "member_P" and r["compared"] == "full"
            and r["metric"] in ("funded_QLIKE", "sector_vol_MAE_bp", "dispersion_vol_MAE_bp", "dispersion_QLIKE"))
    (DATA / "input_sha256.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--stock", type=Path, default=EDITION.parent / "GAP_V2_Stock_Roster_Companion_20261202")
    cli.add_argument("--simulation", type=Path, default=EDITION.parent / "GAP_V2_Retention_and_List_Risk_20261202")
    args = cli.parse_args()
    run(args.stock, args.simulation)
