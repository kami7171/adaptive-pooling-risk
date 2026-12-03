"""Rebuild the submission exhibits from saved inputs and compare with the shipped files."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent

def digest(data):
    return hashlib.sha256(data).hexdigest()

def image_stream(data):
    # Matplotlib generates a fresh PDF creation date for this one archived figure.
    return re.sub(rb"/CreationDate \(D:\d{14}[^)]*\)", b"/CreationDate (normalized)", data)

def main(out):
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    figures = out / "tables"
    figures.mkdir()
    log = []
    with TemporaryDirectory(prefix="review-") as temp:
        tmp = Path(temp)
        env = dict(os.environ, PYTHONUTF8="1", MPLBACKEND="Agg", MPLCONFIGDIR=str(tmp/"mpl"))
        def run(script, *args):
            proc = subprocess.run([sys.executable, "-B", str(script), *map(str, args)],
                                  env=env, check=True, capture_output=True, text=True)
            log.append({"script":script.name, "stdout":proc.stdout.strip()})
        run(ROOT/"exhibits/build_main.py", "--out", figures)
        run(ROOT/"replication/supplement_exhibits.py", "--out", figures)
        run(ROOT/"exhibits/check_main.py")
        run(ROOT/"replication/check_supplement_exhibits.py")
        sim = ROOT/"archives/GAP_V2_Retention_and_List_Risk_20261202_Complete.zip"
        with ZipFile(sim) as z:
            (figures/"list_numbers.tex").write_bytes(z.read("tables/list_numbers.tex"))
        with ZipFile(ROOT/"archives/DecisionStudy.zip") as z:
            for name in ("exhibit.py","results/menu_bands.csv","results/restatement_contrasts.csv"):
                z.extract(name,tmp)
        run(tmp/"exhibit.py")
        (figures/"fixed_steps.pdf").write_bytes((tmp/"fixed_step_comparison.pdf").read_bytes())
        with (tmp/"results/restatement_contrasts.csv").open(encoding="utf8",newline="") as stream:
            rows = [r for r in csv.DictReader(stream) if r["comparison"] == "fixed_44 minus daily stop"]
        tex = (ROOT/"paper/proofs/fixed_step_study.tex").read_text(encoding="utf8")
        numeric_lines = [s for s in tex.splitlines() if " & $" in s]
        assert len(rows) == len(numeric_lines) == 3
        for row, line in zip(rows,numeric_lines):
            expected = [format(float(row[k]), ".4f" if i<3 else ".2f")
                        for i,k in enumerate(("delta_q","q_lo","q_hi","delta_bp","bp_lo","bp_hi"))]
            actual = [v.lstrip("+") for v in re.findall(r"[+-]?\d+\.\d+",line)]
            if expected != actual:
                raise ValueError("Restatement contrasts differ")
    ref = ROOT/"paper/tables"
    if {f.name for f in ref.iterdir()} != {f.name for f in figures.iterdir()}:
        raise ValueError("Exhibit inventory differs")
    checks = {}
    for file in sorted(figures.iterdir()):
        a,b = file.read_bytes(), (ref/file.name).read_bytes()
        mode = "byte comparison"
        if file.suffix == ".tex":
            a,b = (t.replace(b"\r\n",b"\n") for t in (a,b))
            mode = "text, line endings normalized"
        if file.name == "fixed_steps.pdf":
            a,b = image_stream(a),image_stream(b)
            mode = "PDF, creation date normalized"
        if a != b:
            raise ValueError("Mismatch: " + file.name)
        checks[file.name] = {"comparison": mode, "normalized_sha256": digest(a)}
    (out/"verification.json").write_text(json.dumps({"outputs": checks, "inline_T4_numbers":18,
          "mode":"saved data, display inputs and archived list-number macros", "commands":log},
          indent=2)+"\n",encoding="utf8")
    print(f"{len(checks)} exhibit files and 18 inline table values match.")
if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", required=True, type=Path,help="New directory for rebuilt tables and checks")
    main(cli.parse_args().out)

