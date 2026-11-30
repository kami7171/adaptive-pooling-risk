# Data access and input checks

For the 2019 retrospective report archive and the two conditional calibration laws, supply the following files.

1. **VOLARE Stocks Realized Variance.** Sign in or request access on the [provider download page](https://volare.unime.it/download). Obtain `realized_variance_stocks_20261030.zip` or ask the provider for the 30 October 2026 stock realized-variance vintage. Keep the ZIP intact. The code reads the member whose filename starts with `realized_variance_stocks_` and ends with `.csv`, using the `date`, `symbol` and `rv1` columns. The authors' archive SHA-256 is `91310bcb680b0d9fa60d34681a87df196c79ad889fca5a68095c81fb834ee399`.
2. **Cboe VIX History.** Download the daily VIX History CSV from the [Cboe historical data page](https://www.cboe.com/tradable-products/vix/vix-historical-data). The code reads `DATE` in month/day/year format and `CLOSE`, squares the decimal close and uses the preceding stock trading date in the recursion. The reference file SHA-256 is `d4e2b1199951501b7757814b6e1c2356394922a7ea8ef16d85c3a4596e6e2c2d`. Cboe can append newer dates, which changes the file hash even when the selected observations are identical.

The two archives are obtained separately under their providers' terms. Access credentials are used at the providers' own sites. The commands take local paths as arguments.

| Design | Stock dates and units | Scaling and checks |
|---|---|---|
| Appendix Z and AA.2(A) | ADBE, CRM, GOOGL, META, MSFT and ORCL, 503 dates from 2 January 2018 through 31 December 2019 | Normalize separately by the 251-date 2018 means, leaving 252 report dates. Verify nine array hashes and the twelve 251-date windows, each with 52 pilot and 198 main transitions. |
| Appendix AA calibration | Same stocks, 504 dates from 2 January 2018 through 2 January 2020 inclusive | Use each series' fixed arithmetic mean on all 504 reference dates, with 503 lagged VIX values, 91 pilot and 412 main transitions. Refit the original carrier and final maps and verify the resulting endpoints, sources, scales, starts and both 412-row innovation supports. |

The frozen numerical digests in `checks/rv_input_hashes.json` and `checks/cal_input_hashes.json` are decisive for the packaged commands. They also detect accidental date, series, or scale changes. If a later data release changes rows in the study window, obtain the reference observations from the provider. A materially different input or numerical platform that changes an Appendix AA endpoint will fail the exact fingerprint check. That failure calls for comparing the input and fit diagnostics to the frozen design.

`saved/rv/` contains only the fixed calendar and design metadata. `saved/calibration/` contains only the fixed design. The complete provider archive, normalized series, forecasts, fitted carriers and the calibration inputs and per-replication results derived from these data are excluded from the public distribution. Generating these files on your machine does not change the terms under which you obtained the data. Keep them in an untracked run directory.
