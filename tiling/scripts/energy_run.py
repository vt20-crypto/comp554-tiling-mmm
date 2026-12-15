#!/usr/bin/env python3
"""Energy-per-GFLOP measurement driver for objective O2 (Project 2).  RUN AS ROOT (powermetrics needs it):

    sudo tiling/scripts/energy_run.py CONFIGS.csv [--out-dir DIR]        # real run, AC power only
    tiling/scripts/energy_run.py CONFIGS.csv --dry-run                   # no sudo, no powermetrics: plan + duration

CONFIGS.csv header: build,kernel,dtype,n,T[,mc,kc,nc[,qos]]   ('#' lines and blank lines ignored; qos p|e, default p)
  build = default|novec ; kernel = tiled|accel|ikj|... ; T ignored (use 0) for non-tiled ; mc,kc,nc blank unless the
  harness supports --mc/--kc/--nc (checked against bench/mmm_bench.c; the plan aborts if not).

Per config (randomised order, --seed, recorded): (a) idle baseline --idle-s (20), (b) bench run, (c) cool-down --cooldown-s (20).
Bench run = bin/mmm_bench --min-ms 10000 --reps 3 --warmup 1 --qos <p|e> --check 1 (all overridable), VECLIB_MAXIMUM_THREADS=1.

DESIGN CHOICE: ONE powermetrics process for the whole session (not one per config).  Reasons: (1) each launch has an
unmeasured start-up/first-sample latency and a cold sampler; (2) a single continuous stream has no gaps between phases,
so every marker window is covered by samples; (3) alignment does not depend on process start time: samples are contiguous, and
each carries 'elapsed_ns' plus a whole-second UTC 'timestamp' (the analyzer pins the sub-second offset from all of them).
Cost: one point of failure; if powermetrics dies the run aborts.  SIZE (measured on the real smoke capture, cpu_power+gpu_power+
ane_power+thermal at -i 100): 47 KB/sample raw, ~0.40 MB/s, gzip -6 ratio ~24x.  So the session is stdout-piped through gzip
(powermetrics.plist.gz, --no-compress for raw) at -i 200 ms with samplers cpu_power,gpu_power.

Output (all owned by $SUDO_USER: each dir is chowned right after mkdir, a pre-flight check aborts if the user cannot write in
bench/, and everything is chowned again at the end): powermetrics.plist.gz (NUL-separated plists, gzip stream), powermetrics.stderr,
markers.csv (CLOCK_REALTIME ns before/after every phase; time.time_ns() == `date +%s.%N` equivalent), bench/<id>.csv(+_summary),
env.txt (env_capture.sh + powermetrics version/flags), command.txt, thermal.txt.
Analyse with analysis/energy_analyze.py OUT_DIR.
"""
import argparse, csv, datetime, os, random, re, shlex, signal, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
TILING = os.path.dirname(HERE)
KERNELS = {"tiled", "accel", "ijk", "ikj", "jik", "jki", "kij", "kji", "neon"}
# Smoke capture (47 KB/sample, ~0.4 MB/s raw) showed the size is dominated by processor.clusters (per-cpu DVFM tables) and the
# top-level 'gpu' dict; the analyzer only needs processor.{cpu,gpu,ane}_power.  Dropped: ane_power, thermal samplers (thermal
# state is logged by pmset into thermal.txt).  Whether gpu/ane power keys survive without their samplers is checked by
# `energy_analyze.py DIR --idle-only` (prints how many samples carry them); the analyzer leaves those columns blank if absent.
PM_SAMPLERS = "cpu_power,gpu_power"
MARK_FIELDS = ["config_id", "build", "kernel", "dtype", "n", "T", "mc", "kc", "nc", "qos", "phase",
               "t_start_ns", "t_end_ns", "rc", "bench_csv"]

def sh(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, **kw)

def on_ac():
    out = sh(["pmset", "-g", "batt"]).stdout
    return "AC Power" in out, (out.strip().splitlines() or ["?"])[0]

def binary(build):
    return os.path.join(TILING, "bin", "mmm_bench" + ("_novec" if build == "novec" else ""))

def read_configs(path):
    rows = []
    with open(path) as f:
        lines = [l for l in f if l.strip() and not l.lstrip().startswith("#")]
    for r in csv.DictReader(lines):
        r = {k.strip(): (v or "").strip() for k, v in r.items() if k}
        for req in ("build", "kernel", "dtype", "n", "T"):
            if req not in r or r[req] == "": raise SystemExit(f"config row missing '{req}': {r}")
        r.setdefault("mc", ""); r.setdefault("kc", ""); r.setdefault("nc", "")
        r["qos"] = r.get("qos") or "p"
        rows.append(r)
    return rows

def validate(rows, bench_src):
    src = open(bench_src).read() if os.path.exists(bench_src) else ""
    errs = []
    for i, r in enumerate(rows):
        if r["build"] not in ("default", "novec"): errs.append(f"row {i}: build {r['build']}")
        if r["kernel"] not in KERNELS: errs.append(f"row {i}: kernel {r['kernel']}")
        if r["dtype"] not in ("d", "f"): errs.append(f"row {i}: dtype {r['dtype']}")
        if r["qos"] not in ("p", "e", "none"): errs.append(f"row {i}: qos {r['qos']}")
        if not r["n"].isdigit() or int(r["n"]) < 1: errs.append(f"row {i}: n {r['n']}")
        if r["kernel"] == "tiled" and (not r["T"].isdigit() or int(r["T"]) < 1): errs.append(f"row {i}: tiled needs T>=1")
        for opt in ("mc", "kc", "nc"):
            if r[opt] and f'"--{opt}"' not in src: errs.append(f"row {i}: {opt} given but bench has no --{opt} option")
        if r["kernel"] == "neon" and '"neon"' not in src: errs.append(f"row {i}: kernel neon not in bench yet")
    return errs

def cfg_id(i, r):
    return f"c{i:03d}_{r['build']}_{r['kernel']}_{r['dtype']}_n{r['n']}_T{r['T']}_q{r['qos']}"

def bench_cmd(r, a, out_csv):
    cmd = [binary(r["build"]), "--kernel", r["kernel"], "--n", r["n"], "--dtype", r["dtype"], "--reps", str(a.reps),
           "--warmup", str(a.warmup), "--qos", r["qos"], "--check", "1", "--min-ms", str(a.min_ms), "--out", out_csv]
    if r["kernel"] in ("tiled", "neon") and r["T"] not in ("", "0"): cmd += ["--T", r["T"]]
    for opt in ("mc", "kc", "nc"):
        if r[opt]: cmd += [f"--{opt}", r[opt]]
    return cmd

def est_config_s(r, a):
    # calibration batch + warm-up batches + reps, each >= ~1.1*min_ms (see README / sweep.py est_seconds); one call may exceed it
    # for slow kernels (-> estimate is a lower bound).  Check + start-up are an ASSUMPTION (--assume-overhead-s).
    batch = 1.1 * a.min_ms / 1e3
    bench = (1 + a.warmup + a.reps) * batch + a.assume_overhead_s
    return a.idle_s + bench + a.cooldown_s, bench

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("configs"); ap.add_argument("--out-dir")
    ap.add_argument("--dry-run", action="store_true", help="print plan + estimated duration; no sudo, no powermetrics, no benchmarks")
    ap.add_argument("--interval-ms", type=int, default=200); ap.add_argument("--idle-s", type=float, default=20)
    ap.add_argument("--cooldown-s", type=float, default=20); ap.add_argument("--min-ms", type=float, default=10000)
    ap.add_argument("--reps", type=int, default=3); ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--seed", type=int, default=554); ap.add_argument("--no-shuffle", action="store_true")
    ap.add_argument("--limit", type=int, help="run only the first N configs after shuffling (smoke test)")
    ap.add_argument("--no-compress", action="store_true", help="write raw powermetrics.plist instead of gzip-streaming to powermetrics.plist.gz")
    ap.add_argument("--assume-overhead-s", type=float, default=3.0,
                    help="ASSUMED per-config start-up + --check cost used ONLY in the dry-run estimate (not measured)")
    a = ap.parse_args()

    rows = read_configs(a.configs)
    errs = validate(rows, os.path.join(TILING, "bench", "mmm_bench.c"))
    if errs: print("CONFIG ERRORS:\n  " + "\n  ".join(errs)); return 2
    if not a.no_shuffle: random.Random(a.seed).shuffle(rows)
    if a.limit: rows = rows[:a.limit]
    ac, acline = on_ac()
    est = [est_config_s(r, a) for r in rows]; tot = sum(e[0] for e in est)
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    outdir = os.path.abspath(a.out_dir or os.path.join(TILING, "results", "raw", f"energy_{stamp}"))
    pm_file = os.path.join(outdir, "powermetrics.plist" + ("" if a.no_compress else ".gz"))
    pm_cmd = ["powermetrics", "-i", str(a.interval_ms), "-s", PM_SAMPLERS, "--format", "plist", "--handle-invalid-values"]
    if a.no_compress: pm_cmd += ["-o", pm_file]
    pm_desc = " ".join(shlex.quote(x) for x in pm_cmd) + ("" if a.no_compress else f" | gzip -c > {pm_file}")

    print(f"{'DRY RUN: ' if a.dry_run else ''}energy_run plan")
    print(f"  configs file : {a.configs} ({len(rows)} configs, order {'as listed' if a.no_shuffle else f'shuffled seed={a.seed}'})")
    print(f"  out dir      : {outdir}")
    print(f"  power        : {acline!r}  AC={ac}")
    print(f"  powermetrics : {pm_desc}   (one process for the whole session)")
    print(f"  per config   : idle {a.idle_s:g}s + bench[{os.path.basename(binary('default'))} --reps {a.reps} --warmup {a.warmup} "
          f"--min-ms {a.min_ms:g} --check 1] + cool-down {a.cooldown_s:g}s")
    for i, (r, e) in enumerate(zip(rows, est)):
        print(f"  [{i+1:3d}/{len(rows)}] {cfg_id(i, r)}  est {e[0]:.0f}s (bench {e[1]:.0f}s)")
    print(f"  ESTIMATED total: {tot/60:.0f} min ({tot/3600:.2f} h) = sum over configs of idle + (1 calib + {a.warmup} warm-up + {a.reps} reps) x "
          f"1.1 x min-ms + {a.assume_overhead_s:g}s ASSUMED start-up/check + cool-down; plus ~{3 + 3:g}s powermetrics start/stop.")
    print("  This is a LOWER BOUND if any single kernel call is longer than --min-ms (slow kernels, e.g. ikj at n=3000);"
          " real per-phase times are logged in markers.csv.")
    if a.dry_run: return 0

    if os.geteuid() != 0:
        print("REFUSING: powermetrics needs root. Run:  sudo " + " ".join(shlex.quote(x) for x in sys.argv)); return 3
    if not ac: print("REFUSING: not on AC power."); return 3
    for b in {r["build"] for r in rows}:
        if not os.path.exists(binary(b)): print(f"REFUSING: {binary(b)} missing; run `make` (and `make NOVEC=1`) as your own user first."); return 3
    if sh(["powermetrics", "--help"]).returncode not in (0, 1): print("powermetrics not runnable"); return 3

    uid = int(os.environ.get("SUDO_UID", "-1")); gid = int(os.environ.get("SUDO_GID", "-1"))
    drop = {"user": uid, "group": gid} if uid >= 0 and gid >= 0 else {}
    env = dict(os.environ, VECLIB_MAXIMUM_THREADS="1")
    def own(path):
        if uid >= 0:
            try: os.chown(path, uid, gid)
            except OSError: pass
    # Create the out dir, its missing parents under results/ and bench/ AS ROOT, then hand each created dir to $SUDO_USER
    # immediately (bug found in the smoke test: root-owned bench/ made mmm_bench, running as $SUDO_USER, fail with Permission denied).
    created = []; d = outdir
    while d and not os.path.isdir(d): created.append(d); d = os.path.dirname(d)
    for d in reversed(created): os.mkdir(d); own(d)
    benchdir = os.path.join(outdir, "bench")
    os.makedirs(benchdir, exist_ok=True); own(benchdir)
    # Pre-flight: the unprivileged user must be able to create a file in bench/ (and outdir) -- abort BEFORE starting powermetrics.
    for dd in (benchdir, outdir):
        t = os.path.join(dd, ".preflight_write_test")
        pr = subprocess.run(["sh", "-c", 'touch "$1" && rm -f "$1"', "sh", t], capture_output=True, text=True, **drop)
        if pr.returncode != 0:
            print(f"ABORT (pre-flight): user uid={uid if uid >= 0 else os.geteuid()} cannot write in {dd}: {pr.stderr.strip() or 'rc=' + str(pr.returncode)}")
            return 5
    pm = None; rc_main = 0; caf = None; gz = None
    try:
        with open(os.path.join(outdir, "command.txt"), "w") as f:
            f.write("VECLIB_MAXIMUM_THREADS=1 " + " ".join(shlex.quote(x) for x in sys.argv) + f"\nseed={a.seed}\n"
                    f"powermetrics: {pm_desc}\n")
        r = sh(["sh", os.path.join(HERE, "env_capture.sh"), os.path.join(outdir, "env.txt")], **drop)
        with open(os.path.join(outdir, "env.txt"), "a") as f:
            f.write("--- powermetrics ---\n")
            f.write(f"flags: {pm_desc}\n")
            f.write(f"binary: {sh(['which', 'powermetrics']).stdout.strip()}\n")
            f.write(f"help_head: {(sh(['powermetrics', '--help']).stdout.splitlines() or ['?'])[0]}\n")
            f.write(f"mmm_bench sha: {sh(['shasum', binary('default')]).stdout.strip()}\n")
        pm_err = open(os.path.join(outdir, "powermetrics.stderr"), "w")
        launch_ns = time.time_ns()
        if a.no_compress:
            pm = subprocess.Popen(pm_cmd, stderr=pm_err, stdout=subprocess.DEVNULL)
        else:
            # gzip in its own session so a terminal Ctrl-C reaches powermetrics (same process group as us) but not gzip, which then
            # sees EOF and finalises the .gz cleanly.
            gzf = open(pm_file, "wb")
            pm = subprocess.Popen(pm_cmd, stderr=pm_err, stdout=subprocess.PIPE)
            gz = subprocess.Popen(["gzip", "-c"], stdin=pm.stdout, stdout=gzf, start_new_session=True)
            pm.stdout.close(); gzf.close()
        with open(os.path.join(outdir, "command.txt"), "a") as f: f.write(f"powermetrics_launch_ns={launch_ns}\n")
        caf = subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())])
        time.sleep(3)
        if pm.poll() is not None:
            print("ABORT: powermetrics exited early; see powermetrics.stderr:", open(os.path.join(outdir, "powermetrics.stderr")).read()); return 1
        mk = open(os.path.join(outdir, "markers.csv"), "w", newline=""); mw = csv.DictWriter(mk, MARK_FIELDS); mw.writeheader()
        t0 = time.time()
        for i, r in enumerate(rows):
            cid = cfg_id(i, r); out_csv = os.path.join(outdir, "bench", cid + ".csv")
            base = {k: r.get(k, "") for k in ("build", "kernel", "dtype", "n", "T", "mc", "kc", "nc", "qos")}; base["config_id"] = cid
            if not on_ac()[0]: print("ABORT: AC power lost"); return 4
            def phase(name, fn):
                s = time.time_ns(); rc = fn(); e = time.time_ns()
                mw.writerow(dict(base, phase=name, t_start_ns=s, t_end_ns=e, rc=rc, bench_csv=os.path.relpath(out_csv, outdir) if name == "run" else "")); mk.flush()
                return rc
            phase("idle", lambda: time.sleep(a.idle_s) or 0)
            cmd = bench_cmd(r, a, out_csv)
            def run():
                p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=1800, **drop)
                sp = os.path.join(outdir, "bench", cid + ".stdout")
                with open(sp, "w") as f: f.write(p.stdout + p.stderr)
                own(sp)
                return p.returncode
            rc = phase("run", run)
            with open(os.path.join(outdir, "thermal.txt"), "a") as f: f.write(f"== {cid} after run\n{sh(['pmset', '-g', 'therm']).stdout}\n")
            if rc != 0:
                print(f"ABORT: bench failed rc={rc}: {' '.join(cmd)} (see bench/{cid}.stdout)"); rc_main = 1; break
            phase("cooldown", lambda: time.sleep(a.cooldown_s) or 0)
            print(f"[{i+1}/{len(rows)}] {cid} done; elapsed {(time.time()-t0)/60:.1f} min", flush=True)
        mk.close()
    except KeyboardInterrupt:
        print("interrupted"); rc_main = 130
    finally:
        if pm is not None and pm.poll() is None:
            pm.send_signal(signal.SIGINT)
            try: pm.wait(timeout=20)
            except subprocess.TimeoutExpired: pm.kill()
        if gz is not None:
            try: gz.wait(timeout=60)
            except subprocess.TimeoutExpired: gz.kill()
        if pm is not None: pm_err.close()
        try: caf.terminate()
        except Exception: pass
        if uid >= 0 and os.path.isdir(outdir):
            for root, dirs, files in os.walk(outdir):
                for nme in dirs + files + [""]:
                    own(os.path.join(root, nme))
    print(f"DONE rc={rc_main}: {outdir}\nanalyse: python3 {os.path.join(TILING,'analysis','energy_analyze.py')} {outdir}")
    return rc_main

if __name__ == "__main__":
    sys.exit(main())
