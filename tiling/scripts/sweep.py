#!/usr/bin/env python3
"""Main sweep driver for Project 2. Run from anywhere; paths resolve relative to tiling/.

  scripts/sweep.py --pilot                 small subset (needs AC power; saves raw output; prints runtime estimate)
  scripts/sweep.py --estimate              calibrate (timed, AC only) and print the full-sweep estimate, run nothing else
  scripts/sweep.py                         FULL sweep (AC only) -- do not start without a go-ahead
  scripts/sweep.py --resume DIR            continue a partial run from DIR/sweep.csv (skips finished configs)
  scripts/sweep.py --dry-run               print the plan (counts, caps) only; no build, no timing
  scripts/sweep.py --plumbing              tiny n (<=24), reps 1, for wiring tests; allowed on battery, NOT results

Steps: make, make test, make NOVEC=1, make NOVEC=1 test (abort on failure) -> env_capture (default + NOVEC) ->
calibrate -> randomized run order -> per-config harness call with --qos p --check 1 and VECLIB_MAXIMUM_THREADS=1.

Config sets (grid in model/sweep_grid.json; the same file feeds the model):
  tiled  : default build, T grid, T <= n, both dtypes
  naive  : NOVEC build, all six orders (textbook comparison); default build, ijk and ikj only
  accel  : default build, Accelerate reference (single thread; AMX/SME => upper bound, not same hardware)
Caps for naive orders (the tiled kernel is NEVER capped except T <= n):
  static  : orders ijk,jik,jki,kji (strided inner loop) n <= 2048; ikj,kij n <= 4096
  dynamic : a naive config is skipped when (warmup+reps) * 2n^3 / calibrated_rate(n) > --max-config-seconds
            (default 120 s). Skips are written to skipped.csv with the reason; they must be listed as limitations.
Hygiene: warm-up 1, reps 7 (5 if one rep is estimated > 1 s), randomized order (--seed, recorded),
cool-down sleep after each config (--cooldown, default 2 s) and a thermal/AC check every config
(pmset -g therm CPU_Scheduler_Limit < 100 => wait; AC lost => abort).
"""
import argparse, csv, datetime, json, math, os, random, re, shlex, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
TILING = os.path.dirname(HERE)
GRID = json.load(open(os.path.join(TILING, "model", "sweep_grid.json")))
SLOW = {"ijk", "jik", "jki", "kji"}
ORDERS = ["ijk", "ikj", "jik", "jki", "kij", "kji"]
WARMUP = 1          # default; overridden by --warmup
MIN_MS = 100.0      # default; overridden by --min-ms
OVERHEAD_S = 0.5    # per-config fixed cost assumed in estimates (process start, RNG init, check); checked against the pilot

def sh(cmd, **kw):
    return subprocess.run(cmd, shell=isinstance(cmd, str), capture_output=True, text=True, **kw)

def on_ac():
    out = sh("pmset -g batt").stdout
    return "AC Power" in out, out.strip().splitlines()[0] if out else "?"

def thermal_limited():
    out = sh("pmset -g therm").stdout
    m = re.search(r"CPU_Scheduler_Limit\s*=\s*(\d+)", out)
    return (m is not None and int(m.group(1)) < 100), (m.group(0) if m else "no CPU_Scheduler_Limit line")

def binary(build):
    return os.path.join(TILING, "bin", "mmm_bench" + ("_novec" if build == "novec" else ""))

def plan(pilot, plumbing):
    ns, Ts, dts = GRID["n"], GRID["T"], GRID["dtypes"]
    if pilot:
        ns, Ts = [128, 256, 512], [16, 32, 64]
    if plumbing:
        ns, Ts = [16, 24], [8, 16]
    cfg = []
    for d in dts:
        for n in ns:
            for T in Ts:
                if T <= n: cfg.append(("default", "tiled", d, n, T))
            cfg.append(("default", "accel", d, n, 0))
            for k in ("ijk", "ikj"): cfg.append(("default", k, d, n, 0))
            for k in ORDERS: cfg.append(("novec", k, d, n, 0))
    return cfg

def static_cap_ok(kernel, n):
    if kernel in SLOW: return n <= 2048
    if kernel in ("ikj", "kij"): return n <= 4096
    return True

def run_harness(build, kernel, d, n, T, reps, warmup, out, timeout=None, check=1, min_ms=0.0):
    cmd = [binary(build), "--kernel", kernel, "--n", str(n), "--dtype", d, "--reps", str(reps),
           "--warmup", str(warmup), "--qos", "p", "--check", str(check), "--min-ms", str(min_ms), "--out", out]
    if kernel == "tiled": cmd += ["--T", str(T)]
    env = dict(os.environ, VECLIB_MAXIMUM_THREADS="1")
    return sh(cmd, env=env, timeout=timeout), cmd

def read_summary(path):
    if not os.path.exists(path): return []
    with open(path) as f: return list(csv.DictReader(f))

def calibrate(outdir):
    """Time every kernel class at n=256 and n=512 (1 warm-up, 1 rep). Returns {(build,kernel,d): (r256,r512) GFLOPS}."""
    cal = {}
    path = os.path.join(outdir, "calibration.csv")
    classes = [("default", "tiled", d) for d in "df"] + [("default", k, d) for k in ("accel", "ijk", "ikj") for d in "df"] \
              + [("novec", k, d) for k in ORDERS for d in "df"]
    for (b, k, d) in classes:
        rates = []
        for n in (256, 512):
            r, cmd = run_harness(b, k, d, n, 32, 1, 1, path)
            if r.returncode != 0: sys.exit(f"calibration failed: {' '.join(cmd)}\n{r.stdout}{r.stderr}")
            row = read_summary(path.replace(".csv", "_summary.csv"))[-1]
            rates.append(float(row["median_gflops"]))
        cal[(b, k, d)] = tuple(rates)
    return cal

def rate_at(cal, key, n, mode):
    r256, r512 = cal[key]
    if mode == "const": return max(r256, r512)           # optimistic: no degradation with n
    alpha = min(0.0, math.log(r512 / r256) / math.log(2))  # power-law extrapolation, never allowed to improve
    return r512 * (n / 512.0) ** alpha

def est_seconds(cal, cfg, reps, mode, cooldown):
    b, k, d, n, T = cfg
    key = (b, k, d)
    flop = 2.0 * n ** 3
    tk = flop / (rate_at(cal, key, n, mode) * 1e9)           # one kernel call, seconds
    tr = max(tk, 1.1 * MIN_MS / 1e3)                          # one timed rep: inner calls take >= ~1.1*min_ms
    calib = tk + 1.1 * MIN_MS / 1e3                           # inner-count calibration batches (also warm-up)
    return calib + (WARMUP + reps) * tr + OVERHEAD_S + cooldown

def reps_for(cal, cfg):
    b, k, d, n, T = cfg
    if cal is None: return 7
    return 7 if 2.0 * n ** 3 / (rate_at(cal, (b, k, d), n, "const") * 1e9) < 1.0 else 5

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pilot", action="store_true"); ap.add_argument("--estimate", action="store_true")
    ap.add_argument("--dry-run", action="store_true"); ap.add_argument("--plumbing", action="store_true")
    ap.add_argument("--resume"); ap.add_argument("--out-dir"); ap.add_argument("--seed", type=int, default=554)
    ap.add_argument("--cooldown", type=float, default=2.0); ap.add_argument("--max-config-seconds", type=float, default=120.0)
    ap.add_argument("--min-ms", type=float, default=100.0, help="min wall time per timed rep (harness --min-ms)")
    ap.add_argument("--warmup", type=int, default=1, help="warm-up batches per config")
    ap.add_argument("--T-list", help="comma list overriding the T grid of model/sweep_grid.json (pruning; recorded in command.txt)")
    ap.add_argument("--yes-full", action="store_true", help="required to start the FULL sweep")
    a = ap.parse_args()

    global WARMUP, MIN_MS, GRID
    WARMUP, MIN_MS = a.warmup, a.min_ms
    if a.T_list: GRID = dict(GRID, T=[int(x) for x in a.T_list.split(",")])
    ac, acline = on_ac()
    cfgs = plan(a.pilot, a.plumbing)
    # static caps
    skipped = [(c, "static cap") for c in cfgs if c[1] != "tiled" and not static_cap_ok(c[1], c[3])]
    cfgs = [c for c in cfgs if (c, "static cap") not in skipped]
    print(f"power: {acline!r}  AC={ac}")
    print(f"plan: {len(cfgs)} configs after static caps ({len(skipped)} skipped)  "
          f"[tiled {sum(c[1]=='tiled' for c in cfgs)}, naive {sum(c[1] in ORDERS for c in cfgs)}, accel {sum(c[1]=='accel' for c in cfgs)}]")
    if a.dry_run:
        for c, why in skipped: print("  skip", c, why)
        return 0
    timed = not a.plumbing
    if timed and not ac:
        print("REFUSING: not on AC power; timed runs are disabled (use --dry-run or --plumbing)."); return 3
    full = not (a.pilot or a.estimate or a.plumbing)
    if full and not a.yes_full:
        print("REFUSING: full sweep needs --yes-full (run --pilot / --estimate first)."); return 3

    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    kind = "plumbing" if a.plumbing else "pilot" if a.pilot else "estimate" if a.estimate else "sweep"
    outdir = a.resume or a.out_dir or os.path.join(TILING, "results", "raw", f"{kind}_{stamp}")
    if a.plumbing and "results/raw" in os.path.abspath(outdir) and not ac:
        print("REFUSING: plumbing output must not go under results/raw while on battery."); return 3
    os.makedirs(outdir, exist_ok=True)

    # build + tests (abort on failure)
    for cmd in ("make -s", "make -s test", "make -s NOVEC=1", "make -s NOVEC=1 test"):
        r = sh(cmd, cwd=TILING)
        tail = (r.stdout + r.stderr).strip().splitlines()[-1:] 
        print(f"{cmd}: rc={r.returncode} {tail}")
        if r.returncode != 0:
            print((r.stdout + r.stderr)[-3000:]); print("ABORT: build/test failed"); return 1
    if not a.resume:
        sh(f"sh {shlex.quote(os.path.join(TILING,'scripts','env_capture.sh'))} {shlex.quote(outdir+'/env_default.txt')} 0")
        sh(f"sh {shlex.quote(os.path.join(TILING,'scripts','env_capture.sh'))} {shlex.quote(outdir+'/env_novec.txt')} 1")
        with open(os.path.join(outdir, "command.txt"), "w") as f:
            f.write("VECLIB_MAXIMUM_THREADS=1 " + " ".join(shlex.quote(x) for x in sys.argv) + f"\nseed={a.seed}\n")

    cal = None
    if timed:
        cal = calibrate(outdir)
        print("calibration GFLOPS (n=256, n=512), 1 rep each:")
        for k, v in sorted(cal.items()): print(f"  {k}: {v[0]:.3f}, {v[1]:.3f}")
        # dynamic cap on naive configs
        keep = []
        for c in cfgs:
            if c[1] in ORDERS and (WARMUP + 5) * 2.0 * c[3] ** 3 / (rate_at(cal, (c[0], c[1], c[2]), c[3], "extrap") * 1e9) > a.max_config_seconds:
                skipped.append((c, f"dynamic cap > {a.max_config_seconds}s")); continue
            keep.append(c)
        cfgs = keep
    with open(os.path.join(outdir, "skipped.csv"), "w") as f:
        w = csv.writer(f); w.writerow(["build", "kernel", "dtype", "n", "T", "reason"])
        for (c, why) in skipped: w.writerow(list(c) + [why])
    print(f"after dynamic caps: {len(cfgs)} configs; {len(skipped)} skipped total (see skipped.csv)")

    if cal:
        lines = [f"min_ms={MIN_MS} warmup={WARMUP} cooldown={a.cooldown} overhead_s={OVERHEAD_S} configs={len(cfgs)} T_grid={GRID['T']}"]
        for mode in ("const", "extrap"):
            tot = sum(est_seconds(cal, c, reps_for(cal, c), mode, a.cooldown) for c in cfgs)
            lines.append(f"ESTIMATED runtime ({'constant calibrated rate (optimistic)' if mode=='const' else 'power-law extrapolated rate'}): "
                         f"{tot/3600:.2f} h  ({tot:.0f} s)  -- extrapolation, not a measurement")
        print("\n".join(lines))
        with open(os.path.join(outdir, "runtime_estimate.txt"), "w") as f: f.write("\n".join(lines) + "\n")
    if a.estimate: return 0

    random.Random(a.seed).shuffle(cfgs)
    outcsv = os.path.join(outdir, "sweep.csv")
    done = {(r["build"], r["kernel"], r["dtype"], int(r["n"]), int(r["T"])) for r in read_summary(outcsv.replace(".csv", "_summary.csv"))}
    todo = [c for c in cfgs if (c[0], c[1], c[2], c[3], c[4] if c[1] == "tiled" else 0) not in done]
    print(f"resume: {len(cfgs)-len(todo)} done, {len(todo)} to run")
    t_start = time.time(); est_left = sum(est_seconds(cal, c, reps_for(cal, c), "extrap", a.cooldown) for c in todo) if cal else None
    for i, c in enumerate(todo):
        b, k, d, n, T = c
        ac_now, line = on_ac()
        if timed and not ac_now: print("ABORT: AC power lost:", line); return 4
        for _ in range(10):
            lim, why = thermal_limited()
            if not lim: break
            print("  thermal limit active (", why, ") sleeping 30 s"); time.sleep(30)
        reps = 1 if a.plumbing else reps_for(cal, c)
        r, cmd = run_harness(b, k, d, n, T, reps, 0 if a.plumbing else WARMUP, outcsv,
                             timeout=None if cal is None else max(600, 6 * a.max_config_seconds),
                             min_ms=0.0 if a.plumbing else MIN_MS)
        if r.returncode != 0:
            print("ABORT: harness failed:", " ".join(cmd)); print(r.stdout + r.stderr); return 1
        el = time.time() - t_start
        print(f"[{i+1}/{len(todo)}] {b} {k} {d} n={n} T={T} reps={reps}  elapsed {el/60:.1f} min" +
              (f"  (initial est total {est_left/60:.0f} min)" if est_left else ""), flush=True)
        time.sleep(0 if a.plumbing else a.cooldown)
    tot = time.time() - t_start
    msg = f"measured run time {tot:.0f} s for {len(todo)} configs" + (f"; extrapolated estimate for the same configs was {est_left:.0f} s" if est_left else "")
    print(msg)
    with open(os.path.join(outdir, "timing.txt"), "a") as f: f.write(msg + "\n")
    print(f"DONE: {outcsv} + _summary.csv in {outdir}")
    return 0

if __name__ == "__main__":
    sys.exit(main())
