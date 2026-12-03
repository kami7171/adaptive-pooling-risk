"""Post hoc diagnostic. Run with python -B verify_midpoint.py; requires numpy and scipy."""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from scipy.stats import t

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--study", required=True, type=Path, help="Extracted simulation archive's experiments/Displacement_By_List directory")
study = parser.parse_args().study.resolve()
sys.path.insert(0, str(study))
from predict import END, MET, surrogate

with (study / "results" / "primary_paths.csv").open(newline="") as stream:
    paths = [r for r in csv.DictReader(stream) if r["family"] == "X80" and r["slack"] == "0"]
assert len(paths) == len({r["seed"] for r in paths}) == 2048
validation = np.array([float(r["fixed"]) for r in paths])
continuous, gate = surrogate("X80")[0]
c = continuous[:, 0, MET.index("premium"), END.index("mean")]
g = gate[:, 1]  # Columns of the gate output: sector2, mean, halfspread.
mid = (c + g) / 2  # Paired integration draws for the two predictions.
assert np.isfinite(validation).all() and np.isfinite(mid).all() and c.mean() > g.mean()
assert len(mid) == 65536

# Independent validation panels and integration draws; two-sided Welch interval.
estimate = validation.mean() - mid.mean()
components = [v.var(ddof=1) / len(v) for v in (validation, mid)]
variance = sum(components)
df = variance**2 / sum(k**2 / (len(v)-1) for k, v in zip(components, (validation, mid)))
radius = t.ppf(.975, df) * np.sqrt(variance)
print("panels,draws,validation,gate,continuous,midpoint,difference,lo95,hi95")
print(f"{len(validation)},{len(mid)}," + ",".join(f"{x:.9f}" for x in
      (validation.mean(), g.mean(), c.mean(), mid.mean(), estimate, estimate-radius, estimate+radius)))
