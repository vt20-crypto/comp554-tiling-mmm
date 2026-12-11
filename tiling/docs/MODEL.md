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
