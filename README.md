# Replication materials for Enforcing Constraints after Adaptive Pooling: Estimation Risk in Dynamic Panels

For the revised article by Chengwen Tu and Xiaofei Xu, start with the [current edition and commands](joe-v2/README.md). The [current data-access and refitting guide](joe-v2/DATA_AND_REFIT.md) identifies the licensed inputs.

## First preprint

The original workflow below uses the first preprint's exhibit numbers and remains runnable from the repository root. Its original release is preserved at [8201097](https://github.com/kami7171/adaptive-pooling-risk/tree/8201097b4365d068a62b00aad8e1b20a0bd0e870).


These files accompany *Constraint Enforcement after Adaptive Pooling: Individual and Aggregate Risk Trade-offs*, by Chengwen Tu and Xiaofei Xu. Table and section numbers refer to the 35-page merged manuscript dated 30 November 2026 and its accompanying appendices. See the [exhibit index](docs/EXHIBITS.md) for a file-by-file guide and the [verification record](docs/VERIFICATION.md) for the runs checked for this distribution.

Both estimators start from the same fitted inputs and pooling weights. J enforces the full constraints jointly. P preserves the pooled response after any required interval clipping and refits the remaining coordinates on that slice. Code names such as `joint`, `ind`, and `grp` refer to J, average individual loss, and panel-mean loss, respectively.

## Start here

Use 64-bit CPython 3.12. Run commands at the repository root and use a new output directory for each run. On Windows, use `.venv\Scripts\python.exe` wherever the example uses `.venv/bin/python`.

```sh
python -m venv .venv
.venv/bin/python -m pip install -r requirements-replay.txt
.venv/bin/python verify_manifest.py
.venv/bin/python replay.py --out runs/replay
```

**Quick reproduction.** The last command checks the saved fitted arrays and all 2,048 dynamic panels, then regenerates Tables 1–3, the two main figures, risk decompositions and the saved group-report comparisons. It checks the original MOM weights and zero-strength cases and recomputes the paired differences from the saved outputs. It takes a few seconds. Table 3 uses stored Gaussian results in this route.

## Rerun the simulations

```sh
.venv/bin/python -m pip install -r requirements-refit.txt
.venv/bin/python analytical_checks.py --out runs/gaussian
.venv/bin/python local_checks.py --out runs/local
.venv/bin/python refit.py --scope one-per-cell --workers 4 --out runs/dynamic-check
.venv/bin/python refit.py --scope all --workers 4 --out runs/dynamic-full
```

- **Table 1 and Table 3.** `analytical_checks.py` recomputes the rational population enclosures, the large-panel constants, and 131,072 Gaussian replications at each of two panel sizes.
- **Appendices W, X and Y.** `local_checks.py` regenerates the frozen local Gaussian grids, the fixed-correlation calculation and the separate Y population diagnostic. These use the local Gaussian experiment or the specified population calculation.
- **Table 2.** `refit.py` generates the original time series from the stored seeds. It runs the pilot optimization, two scoring steps, covariance estimation, same-sample MOM and both full feasible fits. The first scope runs replication zero in each of four cells. The full scope runs all 512 replications per cell and estimates 327,680 receiver series. Failed panels are recorded at the original seed. Completed full-grid checks produce a newly aggregated Table 2.

RNG streams, designs and rules are recorded in `saved/dynamic/protocol.json`, `saved/dynamic/analysis_protocol.json` and the three protocols in `saved/boundaries/`. The dynamic seed uses `SeedSequence([26111371,N,T,rep])`. The Gaussian Table 3 seed root is 26111372. The W, X and Y Gaussian seed roots are 2026111605, 2026111606 and 2026111611. The separate Y population calculation uses 2026111612. For parallel fits, one BLAS thread per worker is recommended. Set `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1` and `MKL_NUM_THREADS=1` in your shell before running. On the reference Windows workstation, the Table 3 rerun took about 17 seconds, W–Y took about one minute, and the complete dynamic experiment took about eight minutes with 12 workers. Allow tens of minutes with four workers and at least 1 GB free for the dynamic run.

## Refit the VOLARE and VIX examples

Get both provider files as described in [Data access and input checks](docs/DATA.md). Place your own copies outside the repository or under the ignored `inputs/` directory. The paths below are examples.

```sh
.venv/bin/python -m pip install -r requirements-plot.txt
.venv/bin/python rv_refit.py --volare inputs/realized_variance_stocks_20261030.zip --vix inputs/VIX_History.csv --scope all --out runs/rv
.venv/bin/python code/rv/plot_path.py runs/rv
.venv/bin/python calibration_refit.py --volare inputs/realized_variance_stocks_20261030.zip --vix inputs/VIX_History.csv --scope all --workers 4 --out runs/calibration
```

The first refit reconstructs the rolling 2019 reports, all 72 fits, the forecast losses in Appendix Z and the observed portion of Table AA.2. The plotting command renders Figure Z.1. Use `--scope prepare` to verify the data and build the twelve windows, or `--scope first-month` to fit the first six-stock window. Use `code/rv/rv_saved_tables.py NEW_OUTPUT --data AUTHORIZED_RV_OUTPUT` to format Appendix Z from an existing authorized local run.

The second refit reconstructs the six earlier fitted endpoints and both frozen innovation supports from the provider files. It then runs the 128 paired seeds under each law and returns the known-truth coefficient risks in AA.1 and AA.2. The reference fit uses 504 trading dates from January 2018 through January 2020. The calibration seed is `SeedSequence([2026111707,rep])` and the two laws reuse the row indices. Use `--scope one-per-law` for the two replication-zero checks.

The rolling refit took about 75 seconds on the reference workstation. The full calibration took about six minutes with 12 workers. Allow about ten to twenty minutes for the calibration with four workers on comparable hardware. The rolling loss tables describe observed forecast errors in a fixed historical sample. The calibration measures coefficient MSE under stipulated generating laws. Keep both providers' data and the resulting local output directories private unless you have the necessary redistribution rights.

## This distribution

`replay.py` starts from saved fits. The refit commands start from the frozen seeds or locally supplied provider files. The [verification record](docs/VERIFICATION.md#coverage-of-the-checks) identifies the checks with narrower coverage. It includes the saved diagnostics in Appendices S/T and AC/AD, the separate historical checks in Z.5, and the earlier development exercises in Z.6.

`SHA256SUMS.txt` identifies all files in the distribution. The public saved data cover the synthetic designs, including the smallest cell's interval containing zero, sign reversals and cancellation examples, zero-strength cases, and the numerical certification ledgers. The provider workflow operates locally. The package supplies the designs and verification hashes for the provider workflow. Authors' raw provider files, derived forecast paths, estimated carriers, residual supports and provider-based calibration panel ledgers are held outside this distribution.
