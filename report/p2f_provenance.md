# Provenance and reproducibility audit for project2_final.tex (2026-12-15)

Paths are relative to `tiling/` unless they start with `report/`. `RAW` = `results/raw/`. "Re-run" means the script was executed into a scratch directory (not the report) and compared byte-for-byte (`cmp`) with the file the report uses.
`report/` is entirely untracked (not in any git repository history); every `.tex`, figure copy and this file therefore exist only outside git. `tiling/` is tracked.

## Commands used for the re-runs
```
# main/combined analysis (tables 1-9, figs 1,3,5,7,8, l2 check); command reconstructed from the .src.json source lists (the original command line was not recorded)
python3 -I analysis/analyze_sweep.py RAW/sweep_20261210_221724 --out-root <scratch> --ext RAW/sweep_ext_T_20261214_175823 \
  --neon-defaults RAW/neon_defaults_20261214_181419 --neon-block RAW/neon_block_n2048_20261214_181419 --neon-block RAW/neon_block_nc_n2048_20261214_181419 \
  --ecore RAW/ecore_gemm_20261214_181951 --ecore-preds model/predictions_frozen_ecore_v1.csv --out-name final
python3 -I analysis/l2_bound_check.py <scratch>/final
python3 analysis/energy_report.py --repeat-dir RAW/energy_pcore_repeat_20261215_041425 --out <scratch> --fig-dir <scratch> --tex-dir <scratch>
python3 analysis/energy_ecore_rerun.py --out <scratch> --tex-dir <scratch>
```

## Table and figure map
Status: MATCH = byte-identical to the report file (or, for CSV-fed tables with no script, every cell equals the value rendered from the cited CSV). "Raw dir committed" = every file in the directory is in `git ls-files` (none modified). "Sidecar" = `.src.json` sha256 of every source re-hashed.

| Report item | File | Generator and command | Input raw dir(s) | Raw committed | Sidecar sha256 | Re-run result |
|---|---|---|---|---|---|---|
| fig:loop | figures/fig1_loop_orders_novec.png | analyze_sweep.py (above) -> `analysis/out/final_20261214/`, then copied | sweep_20261210_221724, sweep_ext_T_20261214_175823 | yes | match for all but one file (see note A) | MATCH (report copy = analysis output = regenerated) |
| fig:heat | figures/fig3_tiled_heatmap_d.png | same | same | yes | note A | MATCH |
| fig:pred | figures/fig5_prediction_vs_empirical.png | same | same + model/predictions_frozen_v1.csv | yes | note A | MATCH |
| fig:kern | figures/fig7_neon_vs_tiled_ikj_accel.png | same | + neon_defaults, ecore_gemm | yes | note A | MATCH |
| fig:blocking | figures/fig8_neon_blocking_heatmap.png | same | + neon_block_n2048, neon_block_nc_n2048 | yes | note A | MATCH |
| fig10 | figures/fig10_energy_vs_T.png | energy_report.py --repeat-dir ... | energy_20261214_201616, energy_pcore_repeat_20261215_041425 | yes | match | MATCH |
| tab:loop | sections/p2f_tab_loop.tex | `analysis/make_report_tables.py` (`--check` diffs against report/sections); reads `final_20261214/table1_novec_largest_common_n.csv` | as above | yes | sidecar `analysis/out/report_tables_20261215/p2f_tab_loop.tex.src.json` | SCRIPT/MATCH (byte-identical, sha256) |
| tab:vec | p2f_tab_vec.tex | `analysis/make_report_tables.py` (`--check` diffs against report/sections); reads `final_20261214/table2_default_vs_novec.csv` | as above | yes | sidecar `analysis/out/report_tables_20261215/p2f_tab_vec.tex.src.json` | SCRIPT/MATCH (byte-identical, sha256) |
| tab:pow2 | p2f_tab_pow2.tex | `analysis/make_report_tables.py` (`--check` diffs against report/sections); reads `final_20261214/table4_best_T.csv` | as above | yes | sidecar `analysis/out/report_tables_20261215/p2f_tab_pow2.tex.src.json` | SCRIPT/MATCH (byte-identical, sha256) |
| tab:bestT | p2f_tab_bestT.tex | `analysis/make_report_tables.py` (`--check` diffs against report/sections); reads `final_20261214/table4_best_T.csv`, `table5_pred_vs_empirical.csv` | as above | yes | sidecar `analysis/out/report_tables_20261215/p2f_tab_bestT.tex.src.json` | SCRIPT/MATCH (byte-identical, sha256) |
| tab:agg | p2f_tab_agg.tex | `analysis/make_report_tables.py` (`--check` diffs against report/sections); reads `final_20261214/table5c_pred_vs_empirical_aggregate.csv` | as above | yes | sidecar `analysis/out/report_tables_20261215/p2f_tab_agg.tex.src.json` | SCRIPT/MATCH (byte-identical, sha256) |
| tab:l2 | p2f_tab_l2.tex | `analysis/make_report_tables.py` (`--check` diffs against report/sections); reads `final_20261214/l2_bound_check.csv` (l2 CSV itself made by `l2_bound_check.py`) | as above | yes | sidecar `analysis/out/report_tables_20261215/p2f_tab_l2.tex.src.json` | SCRIPT/MATCH (byte-identical, sha256) |
| tab:kern | p2f_tab_kern.tex | `analysis/make_report_tables.py` (`--check` diffs against report/sections); reads `final_20261214/table7_neon_vs_tiled_ikj_accel.csv` | as above | yes | sidecar `analysis/out/report_tables_20261215/p2f_tab_kern.tex.src.json` | SCRIPT/MATCH (byte-identical, sha256) |
| tab:ecore | p2f_tab_ecore.tex | `analysis/make_report_tables.py` (`--check` diffs against report/sections); reads `final_20261214/table9_ecore_pred_vs_best.csv` | + ecore_gemm | yes | sidecar `analysis/out/report_tables_20261215/p2f_tab_ecore.tex.src.json` | SCRIPT/MATCH (byte-identical, sha256) |
| tab:anchor | p2f_tab_anchor.tex | `analysis/make_report_tables.py` (`--check` diffs against report/sections); reads `final_20261214/table_anchor_consistency.csv` | sweep + ext | yes | sidecar `analysis/out/report_tables_20261215/p2f_tab_anchor.tex.src.json` | SCRIPT/MATCH (byte-identical, sha256) |
| tab:energy | p2f_tab_energy.tex | energy_report.py (above) | energy_20261214_201616 (+ final_20261214 tables) | yes | match | MATCH |
| tab:energykern | p2f_tab_energy_kern.tex | energy_report.py | same | yes | match | MATCH |
| tab:energype | p2f_tab_energy_pe.tex | energy_ecore_rerun.py (default args) | energy_ecore_rerun_20261215_001636, energy_20261214_201616, ecore_gemm_20261214_181951 | yes | match | MATCH |
| tab:hw | inline in sections/p2f_platform.tex (not an \input) | typed by hand from `RAW/sweep_20261210_221724/env_default.txt` | that dir | yes | n/a | HAND-WRITTEN (no script); values 131072/16777216/65536/4194304 equal the sysctl lines |

Update 2026-12-15: the nine main-sweep tables (loop, vec, pow2, bestT, agg, l2, kern, ecore, anchor) are now generated by `analysis/make_report_tables.py` (`python3 analysis/make_report_tables.py OUTDIR`; `--check` diffs against `report/sections`, exit 1 on mismatch). Output committed in `analysis/out/report_tables_20261215/`. All nine are byte-identical to the report files (sha256 compared); tab:hw remains hand-written. The "HAND-WRITTEN" counts below are superseded: 9 tables moved to SCRIPT/MATCH, leaving only tab:hw hand-written.

Counts over the 6 `\includegraphics` figures and 12 `\input` tables (18 items) plus inline tab:hw: as of the update above: 18 SCRIPT/MATCH (5 final-sweep figures, fig10, 3 energy tables, 9 main-sweep tables), 1 HAND-WRITTEN (tab:hw), 0 DIFF. (Original audit: 9 MATCH, 10 HAND-WRITTEN.)

Note A (sidecar mismatch, not a data mismatch). Every `final_20261214/*.src.json` lists `RAW/sweep_ext_T_20261214_175823/README.txt` with sha256 `85f175dd...`; the file now hashes to `82ae7080...` because a CORRECTION line (46 configs, not 44) was appended in commit cca9c7f after the analysis ran. The sweep CSVs are unchanged and the regenerated outputs are byte-identical, so no number is affected. The regenerated `summary.txt` differs from the committed one only in its timestamp and this README hash line.

Other sidecar findings: all sidecars of `energy_20261214`, `energy_ecore_rerun_20261215`, `energy_pcore_repeat_20261215`, `footprint_exact_check` match. The 22 mismatches in untracked `analysis/out/sweep_20261210_221724/` are expected (it analysed the sweep while it was only 640/800 done, STATUS: PARTIAL; the raw files were later resumed). Not used by the report.

## Numbers in p2f_*.tex sections not covered by p2f_number_audit.md
Best-effort scan (numeric literals in the ten non-table section files; comments, cite/ref/label arguments, `\texttt{}` contents, headings and 19xx/20xx years skipped; a literal counts as covered if the same digit string occurs anywhere in the audit, which is a weak test and can hide misses).
Not found in the audit:
- p2f_related: 20000 and 8000 (Catalan's BLIS problem sizes, from the cited paper, not our data).
- p2f_platform: 65536 and 4194304 (E-core L1D and L2 bytes in tab:hw; the audit cites `env_default.txt` for this table but does not list these two values; verified against that file here).
- p2f_model: 384, 48, 72, 160 (members of the T grid listing; the grid is `model/sweep_grid.json`).
- p2f_results: 384 (K_c sweep value at n=2048; source `table8_neon_blocking_n2048.csv`); 2.5 is a LaTeX `\tabcolsep` length, not data.
- p2f_discussion: 8000 (B stride = 1000 x 8 B, derived).
No result number outside these was found uncovered.

## Files the report depends on that exist only outside git
- All of `report/` (main .tex, `sections/p2f_*.tex`, `figures/*.png` copies, `refs.bib`, this file, the audit and merge logs): untracked, no history.
- (Resolved 2026-12-15) The generator for the 9 final-sweep `p2f_tab_*.tex` tables is `tiling/analysis/make_report_tables.py`. The `final_20261214` CSVs it reads are tracked.
- Untracked in `tiling/`, not used by the report: `analysis/out/sweep_20261210_221724/` (partial analysis), `results/raw/energy_smoke_20261214_201040/` (smoke run).
- The original `analyze_sweep.py` command line for `final_20261214` was not recorded; the one above reproduces it byte-for-byte.
