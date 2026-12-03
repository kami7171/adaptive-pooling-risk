"""Check numeric cells against the accepted tables, then rebuild in a clean directory."""
import csv
import hashlib
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
EDITION = HERE.parent
original = json.loads((HERE/"data/published_cells.json").read_text(encoding="utf8"))


def cells(line):
    return [field.strip() for field in line.split("&")]


def numbers(fields):
    return re.findall(r"[+-]?(?:\d+\.\d+|\d+)", " ".join(fields))


def csv_rows(name):
    with (HERE/"data"/name).open(newline="",encoding="utf8") as f:
        return list(csv.DictReader(f))


def run():
    compared = 0
    with tempfile.TemporaryDirectory() as temp:
        clean = Path(temp)
        subprocess.run([sys.executable,"-B",str(HERE/"build_main.py"),"--out",temp],check=True)
        files = sorted(p.name for p in clean.iterdir())
        assert len(files)==11
        hashes = {}
        for file in files:
            src, shipped = (clean/file).read_bytes(), (EDITION/"paper/tables"/file).read_bytes()
            if file.endswith(".tex"):
                src, shipped = (x.replace(b"\r\n", b"\n") for x in (src, shipped))
            assert src==shipped, file
            hashes[file]=hashlib.sha256(src).hexdigest()
        for name, archive in original.items():
            tex=(clean/(name+".tex")).read_text(encoding="utf8")
            body=tex.rsplit(r"\midrule",1)[-1].split(r"\bottomrule")[0]
            rows=[cells(s) for s in body.splitlines() if " & " in s and not s.startswith(r"\multicolumn")]
            if name=="stock_decisions":
                rows = rows[:len(archive)]
            if name=="roster_comparison":
                for i,row in enumerate(archive):
                    m,band = rows[2*i:2*i+2]
                    for j,old in enumerate(row[1:],1):
                        assert numbers([old])==numbers([m[j],band[j]]),(name,i,j)
                        compared+=len(numbers([old]))
                continue
            assert len(rows)==len(archive),(name,len(rows),len(archive))
            start=2 if name=="lists" else 1
            for i,(row,new) in enumerate(zip(archive,rows)):
                assert numbers(row[start:])==numbers(new[1:]),(name,i,row,new)
                compared+=len(numbers(row[start:]))
        release=csv_rows("release_sectors.csv")
        assert all(r["period"]=="transfer" and int(r["n"])==1464 for r in release) and len(release)==4
        risk=(clean/"stock_decisions.tex").read_text(encoding="utf8")
        for row in release:
            if row["metric"]=="funded_QLIKE":
                assert max(abs(float(row[k])) for k in ("delta","lo20","hi20"))<1e-12
            else:
                p=4 if row["metric"]=="dispersion_QLIKE" else 1
                assert all(format(float(row[k]),f".{p}f") in risk for k in ("delta","lo20","hi20"))
        expected=json.loads((HERE/"data/fixed_prediction.json").read_text(encoding="utf8"))
        s=(clean/"list_retention.tex").read_text(encoding="utf8")
        assert all(m in s and se in s for m,se in expected)
        assert len(csv_rows("coupling.csv"))==30 and len(csv_rows("retention_effect.csv"))==8
        assert len(csv_rows("adjustment_path.csv"))==10 and len(csv_rows("dispersion_rule.csv"))==2
        for name in ("retention_effect.csv","adjustment_path.csv","dispersion_rule.csv"):
            for r in csv_rows(name):
                if name=="retention_effect.csv":
                    assert float(r["lower95"])<=float(r["estimate"])<=float(r["upper95"])
                else:
                    assert int(r["n"])==1464 and float(r["lo20"])<=float(r["delta"])<=float(r["hi20"])
        return {"original_main_tables":len(original),"original_numeric_entries_verified_by_row":compared,
                "fixed_assignment_prediction_and_MCSE_pairs":4,"release_minus_fixed_sector_metrics":4,
                "clean_rebuild_byte_identical":hashes}


if __name__=="__main__":
    print(json.dumps(run(),indent=2))
