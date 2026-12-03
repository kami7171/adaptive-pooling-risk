"""Replay archived statistical outputs in fresh staging folders. See README.md."""
import argparse
import csv
import hashlib
import io
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
ARCHIVES = HERE.parent / "archives"
SIM = "GAP_V2_Retention_and_List_Risk_20261202_Complete.zip"
STOCK = "GAP_V2_Stock_Roster_Companion_20261202.zip"
EXPECTED = {
    SIM: "30f96f3b74f60eacfa34bedbcad5d724801bd4925158bc72b354951659d9fdc7",
    STOCK: "69afe8c5a12d1542d14831a40494caf046ea2a86e20a55439da2cccf21221692",
}
SIM_TABLES = (
    "strength", "lists", "list_retention", "list_forecasts", "list_boundaries",
    "list_levels", "list_numbers",
)
LEGACY_TABLES = ("count", "sources", "finance", "external", "finite_network")
STOCK_TABLES = ("roster_comparison", "stock_decisions", "sector_decisions", "decision_periods")


def extract(archive, dest, wanted):
    for info in archive.infolist():
        name = info.filename
        if info.is_dir() or not wanted(name):
            continue
        parts = PurePosixPath(name).parts
        if ".." in parts or any(":" in part or "\\" in part for part in parts):
            raise ValueError(f"Unsafe archive member {name}")
        target = (dest / Path(*parts)).resolve()
        if not target.is_relative_to(dest):
            raise ValueError(f"Escaping archive member {name}")
        target.parent.mkdir(parents=True, exist_ok=True)
        with archive.open(info) as source, target.open("xb") as sink:
            shutil.copyfileobj(source, sink)


def sim_inputs(name):
    if name in ("build_exhibits.py", "build_list_exhibits.py"):
        return True
    if name.startswith("replication/"):
        return True
    if name.startswith("experiments/"):
        return "/results/" in name or (name.startswith("experiments/Displacement_By_List/")
                                       and name.endswith(".py"))
    return False


def stock_inputs(name):
    if name.startswith("paper/"):
        return False
    return name != "tables/roster_monthly_intervals.csv"


def archive_match(archive, name, generated, dest, report):
    # Distinct OS text line endings do not affect an exhibit. All other bytes must match.
    actual = generated.read_bytes().replace(b"\r\n", b"\n")
    reference = archive.read(name).replace(b"\r\n", b"\n")
    if actual != reference:
        raise ValueError(f"Archived exhibit disagrees: {name}")
    shutil.copyfile(generated, dest / generated.name)
    report[name] = hashlib.sha256(actual).hexdigest()


def replay(out):
    out.mkdir(parents=True, exist_ok=False)
    verified = {}
    for name, digest in EXPECTED.items():
        with (ARCHIVES / name).open("rb") as f:
            result = hashlib.file_digest(f, "sha256").hexdigest()
        if result != digest:
            raise ValueError(f"Input archive digest failed: {name}")
        verified[name] = result
    report = {"archives_sha256": verified, "python": platform.python_version(),
              "mode": "archived paths and aggregates, no new fitted panels", "commands": [],
              "release_exhibits_sha256_lf": {}}
    env = dict(os.environ, PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1", MPLBACKEND="Agg")
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONOPTIMIZE", None)
    exhibits = out / "archived_exhibits"
    exhibits.mkdir()
    with tempfile.TemporaryDirectory(prefix="isolated-", dir=out) as tmp:
        stage = Path(tmp).resolve()
        env["MPLCONFIGDIR"] = str(stage / "matplotlib_cache")
        env["NUMBA_CACHE_DIR"] = str(stage / "numba_cache")
        sim, stock = stage / "simulation", stage / "stocks"
        def run(folder, script, *args):
            command = [sys.executable, "-B", str(script), *map(str, args)]
            t0 = time.perf_counter()
            process = subprocess.run(command, cwd=folder, env=env, stdout=subprocess.PIPE,
                                     stderr=subprocess.STDOUT, encoding="utf-8", errors="replace")
            label = Path(script).stem
            (out / f"{label}.log").write_text(process.stdout, encoding="utf8")
            report["commands"].append({"cwd": folder.relative_to(stage).as_posix(),
                "script": Path(script).name, "args": [str(a).replace(str(stage), "<stage>") for a in args],
                "seconds": round(time.perf_counter() - t0, 2), "returncode": process.returncode})
            if process.returncode:
                raise RuntimeError(f"{label} failed. Inspect {label}.log.\n{process.stdout[-900:]}")
            return process.stdout

        with ZipFile(ARCHIVES / SIM) as z:
            extract(z, sim, sim_inputs)
            (sim / "tables").mkdir()
            run(sim, "build_exhibits.py")
            run(sim, "build_list_exhibits.py")
            run(sim / "replication", "test_reporting.py")
            run(sim / "replication", "reproduce.py", "saved", "--out", "../legacy-replay")
            for name in SIM_TABLES + LEGACY_TABLES:
                directory = sim / ("tables" if name in SIM_TABLES else "legacy-replay")
                archive_match(z, f"tables/{name}.tex", directory / (name + ".tex"), exhibits,
                              report["release_exhibits_sha256_lf"])
            midpoint = run(sim, HERE / "midpoint.py", "--study",
                           sim / "experiments/Displacement_By_List")
            row, = csv.DictReader(io.StringIO(midpoint))
            targets = {"panels":2048, "draws":65536, "validation":.003229621,
                       "gate":.001687819, "continuous":.003615621, "difference":.000577901,
                       "lo95":-.000045942, "hi95":.001201745}
            for field, expected in targets.items():
                if not math.isclose(float(row[field]), expected, rel_tol=0, abs_tol=1.1e-9):
                    raise ValueError(f"Midpoint check failed: {field}")
        with ZipFile(ARCHIVES / STOCK) as z:
            extract(z, stock, stock_inputs)
            (stock / "paper/tables").mkdir(parents=True)
            run(stock, "verify.py")
            run(stock, "verify_decisions.py")
            run(stock, "roster_exhibit.py")
            run(stock, "decision_exhibits.py")
            for name in STOCK_TABLES:
                path = f"paper/tables/{name}.tex"
                archive_match(z, path, stock / path, exhibits, report["release_exhibits_sha256_lf"])
            csvpath = "tables/roster_monthly_intervals.csv"
            archive_match(z, csvpath, stock / csvpath, exhibits, report["release_exhibits_sha256_lf"])
    (out / "verification.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    print(f"Passed {len(report['commands'])} commands and matched "
          f"{len(report['release_exhibits_sha256_lf'])} archived outputs. See {out}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="New directory for outputs and logs.")
    replay(parser.parse_args().out.resolve())
