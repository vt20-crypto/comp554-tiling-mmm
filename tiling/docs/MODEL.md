# Analytical tile-size model v0 (`model/tile_model.py`)

Status: v0 is FROZEN before any sweep. Microbenchmarks (`bench/memlat.c`) have NOT been run (the Mac was on battery,
power gate), so L1D associativity and dTLB entries are unknown parameters in v0. v1 will be frozen after the
microbenchmarks and before the sweep, as `model/predictions_frozen_v1.csv`. Nothing in v0 was tuned on timing data.

## Subject: `src/tiled.c`
Loops `ii, jj, kk` over T-sized tiles; inside a tile, `i, k, j` (unit stride on B and C rows, A element held in a register).
One tile iteration touches an A tile (rows ii.., cols kk..), a B tile (rows kk.., cols jj..) and a C tile (rows ii.., cols jj..),
each up to T x T elements of `s` bytes (8 double, 4 float), row stride `n*s` bytes. B tile is reused T times (once per i),
the A element once per j-loop, C row once per k.

## Parameters (read from files, never typed)
- `hw.perflevel0.l1dcachesize` (131072), `l2cachesize` (16777216), `hw.cachelinesize` (128), `hw.pagesize` (16384):
  parsed from `results/raw/model_v0/env.txt` (an `env_capture.sh` record).
- L1D associativity `w`, L1 dTLB entries `e`: from `--knees knees.json` (output of `analysis/memlat_knees.py`). Absent in v0.
- Grid (n, T, dtype): `model/sweep_grid.json`, shared with `scripts/sweep.py`.
- `USABLE_FRACTION = 1.0`: pure theoretical bound; real caches (pseudo-random replacement, other data) will not reach it.
  Not calibrated on sweep data. The sensitivity values `w in {4,8,16}`, `e in {64,256}` in v0 are ASSUMPTIONS used only to
  show how the answer would move; they are not measurements and not the headline prediction.

## Terms
1. **Line-granular footprint.** A tile row of T elements spans `ceil((c + T*s)/128)` lines where c is the start offset in the
   line. Tile column starts are multiples of `T*s`, so c takes each multiple of `g = gcd(T*s,128)` equally often; the model
   uses the exact mean over those offsets (`exp_lines_row`), e.g. T=64 double: 4.0 lines, T=72 double: 5.0, T=12 float: 1.25.
   - `W3(T) = 3 * T * E(T) * 128` bytes: A+B+C tiles (the project's 3T^2 bound made line-granular).
   - `Wb(T) = (T+2) * E(T) * 128`: the reuse-critical set of i-k-j (B tile + one C row + one A row segment).
   Sanity: the unrounded bound 3T^2*s <= 128 KiB gives T <= 73 (double) and 104 (float), matching the project notes; line-granular
   W3 gives 68 and 96. Tiles must also satisfy `T*s >= 128` (one full line per tile row): T >= 16 double, >= 32 float.
2. **Conflict term (needs `w`).** With `w` ways, sets = `L1/(w*128)`. For row stride `n*s` the tile rows map to line indices
   `floor(r*n*s/128)`; for power-of-two n only few sets are reachable (e.g. n=1024 double: stride 64 lines, 128 sets => 2
   sets). The model simulates the lines-per-set histogram of a T x T tile exactly (virtual addresses, tile at origin) and
   requires `3*maxocc <= w` for W3 (A, B, C worst-case congruent set patterns; bases of the three malloc'd arrays are unknown,
   so this is deliberately pessimistic) and `maxocc + 2 <= w` for Wb. With `w` unknown the headline ignores this term and
   the CSV gives `sens_W3_conf_w{4,8,16}`; `none` means no grid T satisfies it, i.e. conflict misses are predicted at every T.
3. **TLB term (needs `e`).** Distinct 16 KiB pages touched by a T x T tile (exact, `pages_tile`): rows are in distinct pages
   once `n*s >= 16384` (n >= 2048 double, >= 4096 float), so pages ~= T. Requires `3*pages <= e` (W3) or `pages + 2 <= e` (Wb).
   Unknown `e` in v0 => sensitivity columns `sens_W3_tlb_e{64,256}`.
4. **L2 bound.** Largest grid T with `W3 <= 16 MiB` (capacity only; L2 associativity unknown; L2 is shared by 5 P cores
   but the sweep is single-threaded).

## Output (`predictions_frozen_v0.csv`, one row per (n, dtype))
`T_pred_L1_W3` / `T_pred_L1_Wb`: largest grid T (T <= n) satisfying all active constraints (`constraints` column says which:
v0 = `cap`). `T_lo_W3..T_hi_W3` and `n_feasible_W3`: the feasible range (grid points). `T_cap_only_*`: capacity-only answers.
`T_bound_L2_W3`: L2-level bound. `status_W3=infeasible` would mean no grid T fits. Two footprint definitions are frozen on
purpose: which one predicts the empirical best T better is itself a result.
`model/tile_detail_v0.csv` has the per-(n,dtype,T) intermediates (E, W3, Wb, pages, max set occupancy).
`predictions_frozen_v0.meta.txt` records input hashes and the predictions' sha256.

## Known limits / threats to validity
- Footprint says what fits, not what is fastest: loop overhead at small T, vectorization efficiency, and hardware
  prefetching are not modelled, so measured best T can sit below the capacity bound. The model predicts a bound, and the
  comparison with the sweep will show how tight it is.
- Only the tile at origin (0,0) is simulated for conflicts; non-power-of-two n shift tiles relative to set boundaries.
- L1 index bits are assumed to lie within the 16 KiB page (true only if `L1/w <= 16 KiB`, i.e. w >= 8); otherwise the L1 is
  physically indexed above the page offset and virtual simulation is only approximate. L2 is physically indexed.
- Edge tiles (n % T != 0), the second-level TLB, A/B/C base alignment, and the OS/other-process cache pollution are ignored.
- Pilot sweeps must not feed the model after the freeze (v1 may use microbenchmark outputs only).

## Microbenchmark methodology and honesty notes (`bench/memlat.c`, `analysis/memlat_knees.py`)
Pointer chase over a random cyclic permutation (Sattolo; each chain verified to be one full cycle), dependent loads, median
of >= 5 reps (7 default), QoS USER_INTERACTIVE. Modes: `size` (4 KiB..64 MiB, one node per 128 B line), `assoc` (K lines at
stride S; S = 4..64 KiB for L1, 128 KiB..2 MiB with `--l2`), `tlb` (one line per 16 KiB page, 8..8192 pages, with a
same-line-count contiguous `packed` control; the paged-minus-packed delta isolates TLB cost). Knees are detected by plateau
clustering with printed thresholds; the output is a bracket on the sweep grid, not a point value. Uncertainty: hardware
prefetchers (random order largely defeats them but not entirely), the SLC between L2 and DRAM, pseudo-random replacement
(rises are gradual, so associativity is +-1), physical-page mapping for strides >= 16 KiB (L2 set conflicts are not
controlled by virtual stride), and TLB walks competing for cache. None of this has been measured yet.

## v1 (frozen before any pilot/sweep; inputs = `results/raw/memlat_v1/` only)
- Inputs: `results/raw/memlat_v1/knees.json` (memlat run on AC power) and the sysctl record `results/raw/model_v0/env.txt`.
  Command: `python3 model/tile_model.py --env results/raw/model_v0/env.txt --knees results/raw/memlat_v1/knees.json
  --ways-key l1_ways_est_maxstep --alloc page_aligned --version v1 --out model/predictions_frozen_v1.csv
  --detail model/tile_detail_v1.csv --meta model/predictions_frozen_v1.meta.txt`.
- **L1 associativity key.** The primary rule in `memlat_knees.py` gave `l1_ways_est = 4` (first knee K=5), but the same K=4->5
  step (0.20->0.67 ns) also appears at the control stride S = 4 KiB where no set conflict is possible, and at every stride, so that
  value is contaminated by a non-associativity effect (K = 1, 2, 4, 8 chains are anomalously fast, ~0.1-0.2 ns). A secondary
  rule (largest single latency step per stride >= 16 KiB) was added to the analyzer AFTER seeing this microbenchmark data (no sweep
  data exists): it gives K = 9 at S = 16, 32, 64 KiB (3/3), ways = 8, consistent with S = 8 KiB (2 sets x 8 ways -> knee K = 17).
  v1 uses the secondary value (8). Both values are in `knees.json`; the primary (4) remains visible as `sens_W3_conf_w4`.
  Replacement is pseudo-random, so +-1 applies. L2 associativity was NOT determined (knees inconsistent across strides).
- **Allocation control.** The harness now allocates A, B, C with `posix_memalign(16384)`, so the three bases are identical mod page and the
  relative set offsets are known; base addresses are written to the summary CSV (`addr_A/B/C`). The v0 "unknown base offsets" pessimism is
  replaced by an explicit simulation: for A(ti,tk), B(tk,tj), C(ti,tj) the model sums per-set line counts (`unionmax{w}`) over 4^3
  evenly spaced tile-index triples and reports `frac_fit{w}`, the fraction of triples whose worst set holds <= w lines (columns in
  `tile_detail_v1.csv`). The headline feasibility rule is unchanged (`3*maxocc <= w` for the origin tile triple, which is exactly the
  union occupancy of triple (0,0,0) under page-aligned buffers; i.e. exact, not an upper bound, for that triple).
- **VIPT.** The L1 is alias-free (index bits inside the page offset, so the virtual page-offset bits determine the L1 set) iff
  L1_size/ways <= page size. With the measured w = 8: 131072/8 = 16384 B = page size, so the condition holds with equality, and the
  L1 conflict term is exact for virtual addresses (given w = 8 is right; w = 4 would give 32 KiB > page and it would not hold).
  The L2 is physically indexed (16 KiB pages map arbitrarily to physical frames), so the L2 conflict term remains an approximation
  (the model only applies a capacity bound at L2).
- dTLB: `l1_dtlb_entries_est_lo = 128` (bracket 128..192 entries from the delta knee) is used as e; second-level TLB bracket 3072..4096 is not used.

## Threat to validity: anomalously fast short pointer-chase chains, and the choice of w = 8 (added 2026-12-10)
Very short pointer-chase chains (K <= 8 lines) measured 0.1-0.2 ns per load in `results/raw/memlat_v1/`, which is below any
plausible L1 hit latency. We **hypothesise** this is load-address/value prediction (or a similar mechanism) on M-series
cores; the literature for this is to be verified in the literature recheck, and nothing is cited here yet. The mechanism is
therefore unconfirmed. Consequence: the primary associativity rule (first knee, giving w = 4 at K = 5) is treated as a
measurement artifact, and the secondary max-step rule (w = 8) was adopted for v1.

Order of events, for the record: the max-step rule was added to `analysis/memlat_knees.py` AFTER seeing the memlat data and
BEFORE any sweep data existed. The v1 predictions CSV (`model/predictions_frozen_v1.csv`, frozen) keeps the w = 4 result as
the sensitivity column `sens_W3_conf_w4`. This is a researcher degree of freedom (a rule chosen after seeing microbenchmark
data) and is listed as a threat to validity. If w = 4 were correct, the L1 would also no longer be alias-free under the
VIPT argument above (131072/4 = 32 KiB > the 16 KiB page), so the L1 conflict term would only be approximate.

## Footprint-derivation cross-check (added 2026-12-15; documentation only, model and frozen predictions untouched)
An independent derivation of the footprint terms (done by Dhyana Suresh and Shashank T N)
was compared with `model/tile_model.py`. Exact-count evidence is POST-HOC (`analysis/footprint_exact_check.py`, outputs in
`analysis/out/footprint_exact_check/`); it was not used to revise any frozen prediction.

Agreement: line-granular per-row count (`tile_model.py:32-36`), W3 = L(N_A+N_B+N_C) (`:38-39`), Wb = B tile + A row + C row
(`:41-42`), the per-set histogram of line indices mod S with S = L1/(w*L) = 128 (`:44-50, 85-87`; simulated directly, no closed
form for p_set), VIPT condition S*L = 128*128 = 16384 = page size (`predictions_frozen_v1.meta.txt` line 4), TLB page unions
(`:75-80`, rows' shared pages are deduplicated by the set) with 3*pages <= e (T <= floor(e/3)) and pages+2 <= e (T <= e-2) (`:102`).
The "maxocc+2" shortcut is valid: the longest row segment on the grid is 33 lines <= S = 128 (T=512 double), so the A row and C row
each add at most one line per set. Full-width/T>n: T>n is excluded (`:94`); among full interior tiles with T<=n (including T=n) the
row-sum equals the distinct-line count in all 552 (n,dtype,T) rows (0 overcount rows).

Discrepancies that are real:
1. Offset averaging (`:32-36`): E(T) averages the start offset over tile-column starts only. Row offsets
   (delta_0 + r*n*s) mod L also vary when L does not divide n*s (n=1000 double: 8000 mod 128 = 64). Example n=1000 double T=16: model W3 =
   6144 B, exact mean over tile positions 9216 B. Of 456 grid rows with T*s >= L, 66 have exact-mean W3 != model (|diff| max 0.75, signed
   range -0.20..+0.75; nonzero rows are n=1000, 3000 (both dtypes), 2000 (float) plus a few single rows elsewhere). Edge tiles
   (n % T != 0) are excluded from the exact positions, as in the model.
2. Origin-tile-only page and conflict counts (`:44-50, :75-80`): exact worst page count over all positions exceeds the origin value in 112 of the
   456 rows (max +384 pages, n=4096 double T=384: rows straddle a page boundary at non-zero column starts).
Effect on predictions (report only): replacing the frozen capacity term by the exact mean, the exact worst-position counts, and/or
the exact page counts changes 0 of the 64 predicted T (32 (n,dtype) x {W3, Wb}); the frozen rule reproduces all 64 frozen values.
Not checked: conflict histograms at non-origin tile positions beyond the existing v1 `unionmax`/`frac_fit` columns.
