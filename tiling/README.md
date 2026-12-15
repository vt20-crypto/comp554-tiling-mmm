# tiling/ - Project 2 implementation workspace (M0-M2)

Row-major n x n `C += A*B` kernels (double and float) plus a benchmark/correctness
harness for Apple M4 Pro. Status: naive loop orders, corrected 1-level tiled MMM,
Accelerate reference, harness, tests. No benchmark results are recorded here yet;
`results/raw/smoke/` is a battery-powered pipeline smoke test, not a result.

## Build
Run from `tiling/`:
```
make              # bin/mmm_bench        (-O3 -mcpu=apple-m4 -std=c11 -Wall -Wextra, no -ffast-math)
make NOVEC=1      # bin/mmm_bench_novec  (adds -fno-vectorize -fno-slp-vectorize)
make asm          # build/asm/naive_orders_{default,novec}.s, tiled_default.s, neon_default.s
make BINDIR=d BUILDDIR=e ...   # override output dirs (defaults bin, build)
```
Both link `-framework Accelerate` with `-DACCELERATE_NEW_LAPACK`. The build variant
is compiled in (`BUILD_VARIANT`) and written to every CSV row.

## Test
```
make test            # default binary
make NOVEC=1 test    # NOVEC binary
```
Runs the harness with `--check 1` on: 6 naive orders + accel x {d,f} x n in
{1,2,3,7,16,17,63,64,65,100,129,256}; tiled x T in {1,7,16,32,48,64,100} x {d,f} x same n
(includes T > n); NEON x {d,f} x 9 (mc,kc,nc) combos (defaults, tiny, non-multiples of MR/NR, larger than n) x
n in {1,2,3,7,16,17,63,64,65,100,129,256,257,515}; and a negative control, `broken_skipk` (ikj that skips the last k,
test-only), which must FAIL the check (n >= 2). Exit status is non-zero on any failure.

## Run
```
export VECLIB_MAXIMUM_THREADS=1      # scripts must export this; the harness also setenv()s it
bin/mmm_bench --kernel ikj --n 512 --dtype d --reps 7 --warmup 2 --qos p --check 1 --out results/raw/x.csv
```
Options: `--kernel` ijk|ikj|jik|jki|kij|kji|tiled|neon|accel (+ test-only broken_skipk);
`--n`; `--T` (tile size, required >= 1 for `tiled`, ignored otherwise, recorded as 0);
`--mc/--kc/--nc` (neon only, 0 = default, see below); `--dtype d|f`; `--reps R` (default 5); `--warmup W` (default 1); `--qos p|e|none`;
`--out file.csv` (appends); `--check 0|1`; `--min-ms M` (default 100; 0 = one call per rep, as in the pilot).

Method: A, B, C allocated 16 KiB-page-aligned (posix_memalign 16384), so their bases are identical mod page and relative cache-set offsets are known; base addresses are recorded in the summary CSV and stdout; A, B from a splitmix64 PRNG in
[-1,1] with fixed seeds (deterministic); C is zeroed with memset before every warm-up and
measured batch, outside the timed region; timer is `clock_gettime_nsec_np(CLOCK_UPTIME_RAW)`;
GFLOPS = 2n^3 / ns.
**Min-time reps (`--min-ms M`)**: before measuring, `inner` (back-to-back kernel calls per timed rep) is calibrated by timing
batches, scaling by 1.1*M/elapsed until one batch takes >= M ms (cap 2^28); the calibration batches double as warm-up.
Each rep times `inner` consecutive calls and records total/inner (rounded to ns) as the per-call time; `inner` is
fixed per invocation and written to the CSV. C is zeroed once before each batch, so inside a batch the kernel does
`C += A*B` repeatedly (values grow, no overflow at these sizes; timing is data-independent for these kernels). The
correctness check runs afterwards on a separate, freshly zeroed single call, not on the timed C. `tests/run_tests.sh`
uses `--min-ms 0`. Added after the pilot failed the noise gate (IQR/median > 5% in 33/72 configs).
QoS: `p` = QOS_CLASS_USER_INTERACTIVE, `e` = QOS_CLASS_BACKGROUND via
`pthread_set_qos_class_self_np`. macOS cannot hard-pin cores; QoS only steers scheduling.
The `accel` kernel is `cblas_{d,s}gemm` with beta=1, single-threaded; it uses AMX/SME, so it
is an upper-bound reference, not same-hardware as the NEON/scalar kernels.

## CSV schema
Per-rep file (`--out X.csv`): `kernel,dtype,n,T,rep,ns,gflops,qos,build,inner,mc,kc,nc`
(header written if the file is new/empty; rows appended).
Summary file (`X_summary.csv`, one row per invocation):
`kernel,dtype,n,T,reps,warmup,qos,build,median_ns,min_ns,q1_ns,q3_ns,iqr_ns,median_gflops,max_gflops,check_err,check_pass,addr_A,addr_B,addr_C,inner,min_ms,mc,kc,nc`.
`mc,kc,nc` are the NEON blocking parameters after defaults (0 for all other kernels). They were appended to the
schema after the first full sweep (`results/raw/sweep_20261210_221724/`, old schema without them); the harness refuses to append
to a CSV whose header differs, so old and new schemas cannot be mixed in one file.
Quartiles use linear interpolation (numpy default); `check_*` are `NA` when `--check 0`.
The same summary is printed to stdout. Environment/provenance is captured separately by
`scripts/env_capture.sh OUTFILE [1=NOVEC]` (date, clang version, flags, git commit + dirty flag,
sysctl cache/core values, `pmset -g batt`, `pmset -g therm`, `sw_vers`). Store one per run batch.

## Correctness criterion
After the timed reps, on a separate freshly zeroed single call (C holds exactly one `A*B`), compare with Accelerate
(`cblas_dgemm`/`sgemm`, beta=0) in the same precision:

    err = max_ij |C - Cref| / ( n * eps * max|A| * max|B| )      (eps = DBL_EPSILON or FLT_EPSILON)

PASS iff `err <= 10` (NaN fails); exit status 1 on failure, error value printed.
Justification: rounding error of a length-n dot product is bounded by roughly
n*u*sum|a||b| with u = eps/2; two different summation orders may differ by about twice that,
so legitimately reordered kernels land at O(1) or below in this normalisation (the typical
error for random data is much smaller). A threshold of 10 leaves margin yet is many orders of
magnitude below a real bug: the skip-last-k kernel gives err ~ 1e13 (double) and ~ 3e4 (float)
at n=256. Observed: in-order kernels typically match Accelerate to err = 0 (identical rounding),
so a 0 is not by itself suspicious; the negative control shows the check is not vacuous.
Limits: a kernel can pass only for the inputs tested (random in [-1,1]); n = 1 is trivially exact.

## Layout
`src/` kernels (`naive_orders.c`, `tiled.c`, `neon.c`, `accel_ref.c`, test-only `broken.c`, `kernels.h`);
`bench/mmm_bench.c`; `tests/run_tests.sh`; `scripts/env_capture.sh`; `results/raw/`;
`model/`, `analysis/` (empty so far).

## Sweep size: 810 planned vs 800 run
`results/raw/sweep_20261210_221724/sweep.log` prints `plan: 810 configs after static caps (30 skipped)`; the 800 configs actually run are 810 minus 10 *dynamic-cap* skips
(`skipped.csv`: 30 `static cap` + 10 `dynamic cap > 120.0s` = 40; all 10 are NOVEC jki/kji at double n=1536, 2000, 2048 and float n=2000, 2048; log: `after dynamic caps: 800 configs`).

## Energy measurement (objective O2: energy per GFLOP vs T)
Results (three runs, all via `analysis/energy_analyze.py` -> `energy_summary.csv`):
- original run: `results/raw/energy_20261214_201616/` (56/56 configs, one run each), `analysis/energy_report.py` -> `analysis/out/energy_20261214/` (also draws `fig10_energy_vs_T.png`, with the P-core repeat as bars on the n=1000 panels; it no longer writes `report/sections/p2f_tab_energy_pe.tex`, which comes from `energy_ecore_rerun.py`; the old P-vs-E table goes to `analysis/out/energy_20261214/p2f_tab_energy_pe_superseded.tex`);
- E-core re-run: `results/raw/energy_ecore_rerun_20261215_001636/` (5 configs x 3), `analysis/energy_ecore_rerun.py` -> `analysis/out/energy_ecore_rerun_20261215/` (reliability rule; all five UNRELIABLE, so no E-vs-P energy conclusion);
- P-core repeat: `results/raw/energy_pcore_repeat_20261215_041425/` (tiled, n=1000, 11 configs x 3, config `scripts/energy_configs_pcore_repeat.csv`), `analysis/energy_pcore_repeat.py` -> `analysis/out/energy_pcore_repeat_20261215/` (spread, distinguishability rule, original-vs-repeat, Spearman).
The text below describes the tooling.
Files: `scripts/energy_run.py` (driver, root), `analysis/energy_analyze.py`, `scripts/energy_configs_draft.csv` (DRAFT; final T list
chosen after the sweep analysis), `tests/test_energy_analyze.py` (parser test on a hand-written SYNTHETIC powermetrics sample).
Per config: 20 s idle baseline, bench run (`--min-ms 10000 --reps 3 --warmup 1 --qos p|e --check 1`, `VECLIB_MAXIMUM_THREADS=1`),
20 s cool-down, in shuffled order (seed recorded). One `powermetrics -i 200 -s cpu_power,gpu_power --format plist | gzip -c > powermetrics.plist.gz`
process covers the whole session; every phase start/end is logged to `markers.csv` in CLOCK_REALTIME ns (`time.time_ns()`).
powermetrics power is Apple's modelled estimate: use for relative comparison on this machine only.

Dry run (no sudo, runs nothing): `scripts/energy_run.py scripts/energy_configs_draft.csv --dry-run`
Real run -- in your own Terminal, plugged in, other apps closed, after `make` and `make NOVEC=1` as yourself, and ONLY after the
full sweep has finished (it must not overlap any other benchmark):
```
cd ~/Documents/GitHub/comp554/tiling
sudo scripts/energy_run.py scripts/energy_configs_final.csv --out-dir results/raw/energy_$(date +%Y%m%d_%H%M%S)
python3 analysis/energy_analyze.py results/raw/energy_<stamp>      # writes energy_summary.csv with metric definitions in its header
```
Expected duration for the 52-config draft: see the dry-run ESTIMATED line (about 85 min); it is a lower bound if a single call of
a slow kernel exceeds 10 s (e.g. ikj n=3000). Every output dir is chowned to the invoking user right after creation and a pre-flight check aborts (exit 5) before powermetrics
starts if that user cannot write in `bench/` (the first smoke test failed with `Permission denied` because `bench/` was root-owned).
Smoke test (1 config, ~2 min): `sudo scripts/energy_run.py scripts/energy_configs_final.csv --limit 1 --out-dir results/raw/energy_smoke_$(date +%Y%m%d_%H%M%S)`
then `python3 analysis/energy_analyze.py <dir>` (and `--idle-only` to print idle-window stats and how many samples carry gpu/ane power).
powermetrics plist layout (verified on the real smoke capture), size and time-alignment notes are in the `energy_analyze.py` docstring:
47 KB/sample raw (dominated by `processor.clusters`), so the stream is gzip-compressed (~24x) at 200 ms.

## NEON Goto/BLIS kernel (`src/neon.c`, `--kernel neon`)
Two-level cache-blocked GEMM with packing and an intrinsics micro-kernel, `C += A*B`, double and float.
- Loops: the five BLIS loops jc(NC) / pc(KC) / ic(MC) / jr(NR) / ir(MR). B is packed into a KC x NC panel of NR-wide
  micro-panels, A into an MC x KC block of MR-tall micro-panels; both zero-padded at the edges. Packing buffers are
  16 KiB-aligned, allocated once and cached across calls (not thread-safe), freed by `mmm_neon_release()` at harness exit.
- Micro-kernel (`vfmaq_laneq`): double MR x NR = 8 x 4 (16 accumulator V-registers); float 8 x 8 (16 accumulators).
  Partial edge tiles run the full kernel into a zeroed local tile and add the valid corner to C with scalar code.
- Parameters `--mc --kc --nc` (0 = default). Defaults are INITIAL CHOICES derived from the cache sizes, to be tuned by
  a sweep: double MC/KC/NC = 256/256/2048, float 512/256/2048 (rationale in the `neon.c` header). MC is rounded up to a
  multiple of MR and NC to NR, then clamped to the problem size; KC is clamped to n. The CSV records the requested values.
- `--T` is ignored (recorded as 0). `NOVEC=1` does not devectorize the intrinsics micro-kernel (`mmm_bench_novec`
  still contains the NEON micro-kernel vectorized), but the surrounding C code (packing, driver) is compiled with
  `-fno-vectorize` (`neon_default.s` vs a NOVEC `-S` differ). Compare NOVEC builds only for the C-loop kernels.
- Supported inputs: single-threaded, C not overlapping A/B, n > 0, block parameters in a normal range. Not guarded
  (documented, not fixed; code frozen after measurement): signed overflow in `roundup()` for ~INT_MAX MC/NC and
  unchecked `size_t` allocation arithmetic for impossible n.
- Asm check (`make asm` -> `build/asm/neon_default.s`): the micro-kernel is inlined; its k-loop has 16 `fmla` per
  iteration, 16 accumulators in v0-v7/v16-v23, no stack access in the loop.

## Report tables
`python3 analysis/make_report_tables.py OUTDIR` regenerates the nine main-sweep report tables (`p2f_tab_{loop,vec,pow2,bestT,agg,l2,kern,ecore,anchor}.tex`) from `analysis/out/final_20261214/` CSVs; `--check` diffs them against `report/sections` (exit 1 on mismatch). Committed output: `analysis/out/report_tables_20261215/`.

History was rewritten on 2026-12-15; map old commit hashes recorded in raw metadata via docs/commit_map_rewrite_20261215.txt.
