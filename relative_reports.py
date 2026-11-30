"""Risk of reporting each response relative to the panel mean (saved simulated fits)."""
import csv
from pathlib import Path

import numpy as np


def evaluate(root):
    base = Path(root) / "saved" / "dynamic"
    with (base / "panel_results.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    ledger = {(int(r["N"]), int(r["T"]), int(r["rep"])): r for r in rows}
    if len(rows) != len(ledger) or len(ledger) != 4 * 512:
        raise ValueError("Expected the four full simulation cells.")
    out = []
    for n in (64, 256):
        for t in (2048, 8192):
            with np.load(base / "fits" / f"N{n}_T{t}.npz") as fits:
                truth = fits["truth"][:, :, 3]
                if truth.shape != (512, n):
                    raise ValueError(truth.shape)
                losses = {}
                for rule, name in (("joint", "post"), ("P", "P")):
                    error = fits[name][:, :, 3] - truth
                    centered = error - error.mean(axis=1, keepdims=True)
                    losses[rule] = n * t * np.mean(centered**2, axis=1)
                    expected = [
                        float(ledger[n, t, r]["ind_" + rule]) -
                        float(ledger[n, t, r]["grp_" + rule]) for r in range(512)
                    ]
                    np.testing.assert_allclose(losses[rule], expected, rtol=0, atol=2e-10)
            paired = losses["joint"] - losses["P"]
            out.append(dict(N=n, T=t, panels=len(paired), relative_J=losses["joint"].mean(),
                            relative_P=losses["P"].mean(), J_minus_P=paired.mean(),
                            paired_MCSE=paired.std(ddof=1)/np.sqrt(len(paired))))
    return out
