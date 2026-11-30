# Verification record

## Manuscript version

The exhibit index refers to the approved 35-page `GAPD_Merged_Main.pdf`, dated 30 November 2026. Its SHA-256 is `92c582cfe0f29bd5c49fc1a1fbdf5b5f768a8ee50fa6b824198ca941da27bbb0`. The short proof appendix is `GAPD_Merged_Supplement.pdf`. The long companion is `GAPD_Merged_Technical_Companion.pdf`.

## Checks

The runs used CPython 3.12.14 on Windows x64 with the versions in the requirements files. The scientific and plotting dependencies were also installed from PyPI in a new virtual environment. Computations used explicit local data paths and new output directories.

| Result | Check |
|---|---|
| Quick replay | All four dynamic cells and 2,048 fitted panels checked. Tables 1–3 and S.2 match the numerical entries in the manuscript source at printed precision. The relative-response decomposition in §7.1 was recomputed from the receiver errors. |
| Full Table 2 refit | Regenerated all 2,048 time-series panels and refit 327,680 receiver series with the original seeds. All simulated input hashes matched. All 2,048 paired risk records passed, the recalculated Table 2 matched the quick replay exactly, and 215 zero-strength panels were retained. There were no recorded pilot failures or target clips. |
| Main Figures 1–2 and Appendix AB | The plotted coordinates and page drawing instructions match the manuscript figures. Figure 2 in the manuscript embeds a font, while the script uses a standard PDF font. The two roots are 0.7211769964 for deviations and 1.1878314535 for average individual MSE. |
| Table 1 and Table 3 | Fresh rational computation reproduced the population enclosures. Both Gaussian cells were rerun with 131,072 draws each and matched the stored summaries. The large-panel constants also matched. |
| Appendices W, X and Y | Regenerated 27 W, 10 X and 24 Y local Gaussian rows and 12 Y fixed-correlation rows with the original scripts and seeds. The checked CSV entries matched the stored values. The Y population diagnostic ran separately. |
| Appendix Z and AA.2(A) | Reran all twelve rolling fits from the two provider files, with 72 admitted carriers, 1,512 stock-date reports and all 252 group dates. The six Z table bodies match the manuscript source. Figure Z.1 matches the frozen PNG. The four SIC paired comparisons match Panel A at printed precision. |
| Appendix AA.1 and AA.2(B) | Rebuilt the 504-date reference fit and verified the numerical fingerprints of both innovation supports. Reran all 256 panels, each with six receiver fits. All passed the frozen admission criteria. Compared every paired risk and status to the earlier authorized ledger. The largest absolute difference in checked unscaled losses, differences, standard errors and interval endpoints was about `1.3e-18`. |

The rolling experiment fixes the 2018 formation scales. The conditional calibration uses the fixed **504-date** reference means. The original code and the array fingerprints verify this distinction.

## Coverage of the checks

The archived certificates and diagnostics in Appendices S and T include more specialized checks than the refit wrappers run. The archived named-group and subset sensitivity analyses are checked from their saved ledgers. Earlier development exercises summarized in Z.6 and the separate historical implementation comparisons in Z.5 are referenced by the paper but were not rerun for this distribution. The tested platform is Windows x64. The instructions are portable Python, with other operating systems subject to differences in platform arithmetic and numerical libraries.
