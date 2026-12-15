# TEAM_PLAN: COMP 554 Project 2 (Tiling MMM on Apple M4 Pro)

Hard deadline: code, runs and final report done in 3 days (Dec 10-13, 2026).
Team: Aneesh (vt20), Shashank T N (st160), Dhyana Suresh (ds237). The work is shared; the benchmark runs happen on Aneesh's M4 Pro Mac because it is the target machine.
Dhyana Suresh and Shashank T N together did five pieces of work: plan audit, literature/GEMM recheck, intro/background/related-work/limitations drafts, footprint-derivation cross-check and NEON code review.

## Final scope

| In scope | Detail |
|---|---|
| B | 6 naive loop orders (ijk..kji) + corrected 1-level tiled MMM with edge handling |
| O1 (lead) | Analytical tile-size model: 128 B lines, 16 KB pages, associativity/TLB parameters taken from microbenchmarks. Predictions are frozen (committed, hashed) BEFORE the sweep. Report predicted vs. empirical best T |
| O2 | Energy and GFLOPS/W vs. T via `sudo powermetrics` |
| Kernel | 2-level tiling + register blocking + NEON micro-kernel |
| Reference | Accelerate (single thread) as upper bound only (AMX/SME, not same hardware) |

CUT (must appear in the report's Limitations / Threats-to-Validity as explicit cuts, not silent omissions):
- Cache-oblivious recursive kernel (was O3 in the preliminary report)
- NOTS `perf` cross-check (was O4)
- Instruments / `xctrace` PMU counters
- E-core runs: only if time allows; if skipped, say so too.

## Workstreams

The team (Aneesh, Shashank T N, Dhyana Suresh) shares the work. Tasks are grouped by workstream, not by person.

| Workstream | Tasks | Constraint |
|---|---|---|
| Implementation and runs (on the M4 Pro Mac) | Kernels, harness, all runs and CSVs, CSV-to-figure/table scripts in `tiling/analysis/`, model implementation, frozen-prediction file | Prose claims stay within what the CSVs show |
| Reference and prose support (plan audit, literature recheck, drafts, footprint cross-check, NEON code review; done by Dhyana Suresh and Shashank T N together) | Reference verification, literature recheck, drafting non-results prose (Intro, Background, Related Work, Limitations). | No result number is produced, estimated or "sanity-checked" this way |
| Independent review (any team member who did not produce the item) | Reproduce one run from `tiling/README.md`, check every report number against `tiling/results/raw/` CSVs, proofread | Review notes only; results are not edited during review |
| Coordination | Mac checklist below, `sudo` password entry for `powermetrics`, scope and report-file approval, final submission | |

## Rules for all contributors

```
1. No number enters the report unless it traces to a file in tiling/results/raw/
   (CSV + exact command, compiler version, flags, git commit, date, power state).
2. Prose support never produces or estimates results. It may only restate numbers we give it.
3. Do not claim "first". Cite Catalan et al. (FGCS 2026) and Bhan (arXiv 2606.25426)
   as closest work. Gap claims stay hedged ("in our reading") until the lit recheck lands.
4. Every kernel is verified against a reference (max-abs / relative error) before it is timed.
5. O1 predictions are frozen BEFORE the main sweep: file + git commit hash + timestamp.
6. Cuts and unmeasured items are stated as limitations. Unverified citations are marked UNVERIFIED, not guessed.
7. Do not edit report/ preliminary files. New report = new file (see below).
```

## Day-by-day schedule

### Day 1 (Dec 10): foundations + frozen predictions
Implementation and runs (Mac):
- [ ] `tiling/` layout (src, bench, model, scripts, results/raw, analysis, Makefile); log compiler version/flags.
- [ ] Harness: timer, warm-up, >=5 repeats, median/min/IQR, correctness check, CSV output with metadata, CLI args n/T/dtype/kernel.
- [ ] 6 naive orders + corrected 1-level tiled kernel with `n % T` handling; correctness-checked.
- [ ] Microbenchmarks for associativity / TLB reach / effective cache sizes (pointer-chase style) -> `results/raw/micro_*.csv`.
- [ ] Model v0 (`tiling/model/`) -> **predictions frozen**: `tiling/model/predictions_frozen.csv` + git commit hash, before any full sweep. Pilot sweeps must not feed the model after the freeze (document if they did).
- [ ] Pilot sweeps (small n grid) to check harness/noise only.

Dhyana Suresh and Shashank T N: reference check and literature recheck. Start the Intro/Background/Related Work drafts.
Review: clone repo, try README build steps as soon as the harness lands; report friction.

### Day 2 (Dec 11): main data
Implementation and runs (Mac):
- [ ] Main sweep: n in 64..4096 (powers of two and non-powers), T range, float and double, single thread, naive + tiled.
- [ ] 2-level + register-blocked NEON micro-kernel; correctness first, then sweep.
- [ ] Accelerate single-thread reference runs (label clearly as AMX/SME reference).
- [ ] Energy runs: `sudo powermetrics` wrapper, idle baseline, long runs per T, randomized order, cool-down gaps (O2).
- [ ] E-core runs (QoS background) only if everything above is done.

Dhyana Suresh and Shashank T N: footprint-derivation check as soon as model description is final; NEON code review once the NEON code is shared; finish the drafts.
Review: check the refs/bib diff against sources; start checklist of "report claims to verify".

### Day 3 (Dec 12-13): analysis, writing, ship
Implementation and runs (Mac, morning):
- [ ] `tiling/analysis/` scripts: CSV -> every figure and table (predicted vs. best T, GFLOPS vs. n/T, GFLOPS/W vs. T). Re-runnable with one command.
- [ ] Prediction error table using the FROZEN file only.
Team (afternoon):
- [ ] Write Results/Discussion/Limitations in `report/project2_final.tex` (numbers via `\RESULT{}` placeholders filled from CSVs by the analysis scripts).
- [ ] Review: number-vs-CSV audit, proofread, reproduce one run.
- [ ] Build PDF (`pdflatex; bibtex; pdflatex x2`), no undefined refs/citations; confirm limitations list the cuts.
- [ ] Submit (confirm format and deadline with the course; team roles/deadline were never recorded in the repo).

## Hand-off points and file paths

| From -> To | Artifact / path | When |
|---|---|---|
| Implementation -> everyone | `tiling/results/raw/*.csv` (+ command/metadata files) | continuously, after each run |
| Implementation -> everyone | `tiling/model/predictions_frozen.csv` + commit hash | end of Day 1 |
| Implementation -> reference/prose support (Dhyana Suresh and Shashank T N) | model description (md/tex), NEON source `tiling/src/neon.c` | Day 1 eve / Day 2 |
| Reference/prose support (Dhyana Suresh and Shashank T N) -> team | verified BibTeX (p2_ keys), lit list: send as text notes | Day 1-2 |
| Reference/prose support (Dhyana Suresh and Shashank T N) -> team | LaTeX fragments for non-results sections | Day 2 |
| Implementation -> report | figures/tables: `tiling/analysis/out/*.pdf`, `*.tex` | Day 3 AM |
| Review -> team | review notes `tiling/docs/review_notes.md` | Day 2 PM and Day 3 |

Report file: the final report is LaTeX IEEEtran in `report/`; the preliminary one is `report/project2_tiling.tex`. **Proposal: create a new `report/project2_final.tex`** (and `refs` additions under `p2_` keys) only after the team approves; leave the submitted preliminary files untouched.

## Mac checklist (run on Aneesh's M4 Pro), before any timed or energy run
- [ ] Charger plugged in; Low Power Mode OFF; note battery/power state in run metadata.
- [ ] Close all other apps (browsers, Slack, IDEs, Spotlight indexing idle); disable notifications; no Time Machine / updates running.
- [ ] Note thermal state; let the machine cool between long runs.
- [ ] Be at the keyboard for the `sudo` password for `powermetrics` (run `sudo -v` first; consider `sudo -v` refresh so long sweeps do not stall). Never put the password in files or shell history.
- [ ] Screen locked/idle behavior set so the Mac does not sleep during sweeps (`caffeinate -dims`).
- [ ] Record `clang --version`, `sw_vers`, `sysctl hw.cachelinesize vm.pagesize hw.l1dcachesize hw.l2cachesize` into each run's metadata.
- [ ] macOS cannot hard-pin cores: P/E steering is by QoS only; say so in methodology.

## Risks (3-day version)
- Time: if behind at end of Day 2, drop E-core runs first, then trim the n/T grid; never trim the frozen-prediction or correctness steps.
- `powermetrics` noise: report energy only as relative differences between our own runs.
- Model fails to predict well: report it honestly; a negative result is acceptable, a post-hoc-fit prediction is not.
