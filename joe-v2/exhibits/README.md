# Main tables and figures

From the edition root, run the following commands with Python, NumPy and Matplotlib. They typeset the retained estimates and regenerate four vector figures. The check repeats the build in a temporary directory, verifies each original numerical table row at its published precision and compares the regenerated files with those in the paper. The packaged PDFs were generated with Matplotlib 3.11.2 and its bundled DejaVu Serif fonts. Other rendering versions can change a PDF's bytes.

~~~sh
python -B exhibits/build_main.py
python -B exhibits/check_main.py
~~~

The data directory contains display-level numerical inputs. The file input_sha256.json identifies each source in the previous releases. The script import_main_inputs.py refreshes the snapshots from those releases if available. The input for the printed values is the previously accepted TeX table, so this is a display replay. The simulation and stock workflows in the replication entry point document how to calculate scientific estimates.

The first two figures use population covariance values and analytic sector risk coefficients. The third figure gives paired pointwise Monte Carlo intervals and identifies the prespecified primary comparison. The last figure uses the dated study's paired, pointwise HAC(20) intervals. The stock table also shows the loss change and interval for releasing sector blocks at the very same funded forecast. All quantities are reported in the metric's natural units. The stock roster intervals measure variation across months on the fixed archive.
