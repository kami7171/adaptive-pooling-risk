# Data access and refitting

Use the pinned packages in requirements.txt and 64-bit CPython 3.12. Run heavy fits with one BLAS thread per worker. Extract each study into a separate short path. Use clean output directories and retain the original seed schedules. The exhibit numbering in the paper is mapped in the main README.

## Synthetic experiments

Extract `archives/GAP_V2_Retention_and_List_Risk_20261202_Complete.zip` to a new directory. The first command below is run there. The following commands start in the specified experiment directory. Run each study in an independent copy to isolate its outputs. The optional simulation-path archives supply the original path fits for rescoring. Leave the raw fit directory empty when conducting a new fit.

```sh
cd replication
python -B reproduce.py synthetic --out ../new-synthetic --workers 2
```

From `experiments/GAP_V2_Phase2_Strength_Direction_20261202/`:

```sh
python -B code/run.py schedule
python -B code/run.py raw --workers 2
python -B code/run.py score --workers 2
python -B code/summarize.py
```

From `experiments/GAP_V2_Phase2_Finite_Panels_20261202/`:

```sh
python -B code/run.py --out raw_new --workers 2
python -B code/analyze.py --raw raw_new --out fresh_results
```

From `experiments/Displacement_By_List/`:

```sh
python -B fresh.py full ../new-displacement --workers 2
```

The experiment directories contain the original parameter configurations and paired design seeds. The final experiment carries forward the frozen development inputs for its predictions and uses the scheduled fresh panels for validation. Check worker counts and available storage before running the full grids.

## Stocks, variance proxies and portfolio weights

Obtain the four October 2026 stock archives under the [VOLARE provider terms](https://volare.unime.it/download). Keep their ZIP filenames and contents intact. The complete file inventory and per-file digests are in `parent_study/tables/inventory_files.csv` in the stock archive. Use the November 2026 vintage of [Cboe VIX History](https://www.cboe.com/tradable_products/vix/vix_historical_data/), reference SHA-256 `d4e2b1199951501b7757814b6e1c2356394922a7ea8ef16d85c3a4596e6e2c2d`. The stock experiments read the dates and closes. Current downloads may have additional observations. Compare the reference fingerprint and historical coverage before claiming an exact refit. Individual market observations, fitted stock paths and daily covariance or return histories are processed locally with authorized copies.

The historical holdings weights are derived from publicly filed September Form 13F holdings available before each evaluation year. The stock archive supplies accession numbers, the selected weights, filing dates and checksums. The decision study includes the as-filed cross-check and restated 2024 filing for the affected 2025 comparison. Filing records can be retrieved from [SEC EDGAR](https://www.sec.gov/edgar/search/).

Extract the stock archive in a new working directory. Create private scratch directories and substitute your own input and output paths for the placeholders. From its root:

```sh
python -B parent_study/rebuild.py --raw /authorized/volare --vix /authorized/VIX_History.csv --work /private/base --out /private/base-tables
python -B study.py --work /private/base --private /private/daily
python -B summarize.py --private /private/daily --out tables
python -B policy.py --baseline parent_study --work /private/base --private /private/daily --out tables
python -B dispersion.py --work /private/base --private /private/daily --out tables
python -B sensitivity.py --private /private/daily --out tables
python -B dependence.py --private /private/daily --out tables
python -B roster_exhibit.py --private /private/daily/policy.npz
python -B alignment_audit/audit.py --parent . --base /private/base --cache /private/daily --private /private/alignment --out alignment_audit/tables
python -B decisions.py --base /private/base --daily /private/daily --private /private/new-decisions --out decision_tables
python -B decision_uncertainty.py --private /private/new-decisions --out decision_tables
python -B verify.py --private /private/daily --work /private/base
python -B verify_decisions.py
python -B decision_exhibits.py
```

Extract `archives/DecisionStudy.zip` separately and run from its root with the same private inputs:

```sh
python -B fixed_step.py --daily /private/daily --covariance /private/base/cov.npz --history /private/new-decisions/decision_losses.npz --weights original_methods/weights.csv --out results
python -B continuous.py --daily /private/daily --covariance /private/base/cov.npz --history /private/new-decisions/decision_losses.npz --weights original_methods/weights.csv --out results
python -B restatement_score.py --source original_methods --base /private/base --weights original_methods/weights.csv --amended holdings/restatement_SEC_2024Q3.csv --history /private/new-decisions/decision_losses.npz --out results
python -B exhibit.py
```

For the six-stock historical comparison and the two conditional coefficient calibrations, see `replication/financial/DATA.md` in the simulation archive and the [version-one release at its original commit](https://github.com/kami7171/adaptive-pooling-risk/tree/8201097b4365d068a62b00aad8e1b20a0bd0e870). The rolling forecast uses the 251 dates of 2018 for scaling. The separate conditional coefficient calibration uses 504 dates to fix the reference scales.
