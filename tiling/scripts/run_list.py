#!/usr/bin/env python3
"""Run an explicit list of harness configs (post-hoc extensions, NEON, E-core subset). Same hygiene as scripts/sweep.py.

  scripts/run_list.py CONFIGS.csv --out-dir results/raw/<NEW dir> [--min-ms 100] [--warmup 1] [--seed 554] [--ref-sweep DIR] [--dry-run]

CONFIGS.csv header: build,kernel,dtype,n,T,mc,kc,nc,qos   ('#' lines ignored; T=0 for non-tiled; mc/kc/nc blank = harness default)
Refuses an existing out dir that already has sweep.csv (raw data of earlier runs is never modified).  Aborts on battery.
Per config: AC check, thermal check (pmset CPU_Scheduler_Limit<100 => wait), harness call --check 1 --min-ms M --qos <q>,
VECLIB_MAXIMUM_THREADS=1, cooldown 2 s.  Reps = 7, or 5 if one call is estimated > 1 s (rate = best median GFLOPS of the same
kernel/dtype/n in --ref-sweep, else the tiled best there; x0.3 for qos e; this only chooses 5 vs 7 reps, it is not a result).
Run order randomised with --seed.  Writes command.txt, env_default.txt, configs.csv (the exact run order), runlist.log.
"""
import argparse, csv, datetime, os, random, shlex, subprocess, sys, time, re
HERE = os.path.dirname(os.path.abspath(__file__)); TILING = os.path.dirname(HERE)

def sh(c, **kw): return subprocess.run(c, shell=isinstance(c, str), capture_output=True, text=True, **kw)
def on_ac():
    o = sh("pmset -g batt").stdout; return "AC Power" in o, (o.strip().splitlines() or ["?"])[0]
def therm():
    m = re.search(r"CPU_Scheduler_Limit\s*=\s*(\d+)", sh("pmset -g therm").stdout); return m is not None and int(m.group(1)) < 100
def binary(b): return os.path.join(TILING, "bin", "mmm_bench" + ("_novec" if b == "novec" else ""))

def ref_rates(d):
    R = {}
    if not d: return R
    for r in csv.DictReader(open(os.path.join(d, "sweep_summary.csv"))):
        k = (r["kernel"], r["dtype"], int(r["n"])); g = float(r["median_gflops"]); R[k] = max(R.get(k, 0), g)
    return R

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("configs"); ap.add_argument("--out-dir", required=True)
    ap.add_argument("--min-ms", type=float, default=100); ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--seed", type=int, default=554); ap.add_argument("--cooldown", type=float, default=2.0)
    ap.add_argument("--ref-sweep"); ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    rows = []
    for r in csv.DictReader([l for l in open(a.configs) if l.strip() and not l.lstrip().startswith("#")]):
        r = {k.strip(): (v or "").strip() for k, v in r.items()}; r["qos"] = r.get("qos") or "p"; rows.append(r)
    random.Random(a.seed).shuffle(rows)
    R = ref_rates(a.ref_sweep)
    def reps_for(r):
        n = int(r["n"]); g = R.get((r["kernel"], r["dtype"], n)) or R.get(("tiled", r["dtype"], n)) or 30.0
        if r["qos"] == "e": g *= 0.3
        return 7 if 2.0 * n ** 3 / (g * 1e9) < 1.0 else 5
    ac, line = on_ac(); print(f"{len(rows)} configs; power {line!r} AC={ac}")
    est = sum((1 + a.warmup + reps_for(r)) * max(1.1 * a.min_ms / 1e3, 2.0 * int(r["n"]) ** 3 / ((R.get((r["kernel"], r["dtype"], int(r["n"]))) or R.get(("tiled", r["dtype"], int(r["n"]))) or 30.0) * (0.3 if r["qos"] == "e" else 1) * 1e9)) + 1.5 + a.cooldown for r in rows)
    print(f"ESTIMATE (rough, rates from reference sweep or 30 GFLOPS default): {est/60:.1f} min")
    if a.dry_run: return 0
    if not ac: print("REFUSING: not on AC power"); return 3
    out = os.path.abspath(a.out_dir)
    if os.path.exists(os.path.join(out, "sweep.csv")): print("REFUSING: out dir already has sweep.csv"); return 3
    os.makedirs(out, exist_ok=True)
    sh(f"sh {shlex.quote(HERE)}/env_capture.sh {shlex.quote(out)}/env_default.txt 0")
    with open(os.path.join(out, "command.txt"), "w") as f:
        f.write("VECLIB_MAXIMUM_THREADS=1 " + " ".join(shlex.quote(x) for x in sys.argv) + f"\nseed={a.seed}\n")
    with open(os.path.join(out, "configs.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    env = dict(os.environ, VECLIB_MAXIMUM_THREADS="1"); csvp = os.path.join(out, "sweep.csv"); t0 = time.time()
    for i, r in enumerate(rows):
        ok, line = on_ac()
        if not ok: print("ABORT: AC power lost:", line); return 4
        for _ in range(10):
            if not therm(): break
            print("  thermal limit active; sleeping 30 s"); time.sleep(30)
        reps = reps_for(r)
        cmd = [binary(r["build"]), "--kernel", r["kernel"], "--n", r["n"], "--dtype", r["dtype"], "--reps", str(reps),
               "--warmup", str(a.warmup), "--qos", r["qos"], "--check", "1", "--min-ms", str(a.min_ms), "--out", csvp]
        if r["kernel"] in ("tiled", "neon") and r["T"] not in ("", "0"): cmd += ["--T", r["T"]]
        for o in ("mc", "kc", "nc"):
            if r.get(o): cmd += [f"--{o}", r[o]]
        p = sh(cmd, env=env, timeout=1800)
        if p.returncode != 0: print("ABORT: harness failed:", " ".join(cmd)); print(p.stdout + p.stderr); return 1
        print(f"[{i+1}/{len(rows)}] {r['build']} {r['kernel']} {r['dtype']} n={r['n']} T={r['T']} mc={r.get('mc','')} kc={r.get('kc','')} nc={r.get('nc','')} q={r['qos']} reps={reps} elapsed {(time.time()-t0)/60:.1f} min", flush=True)
        time.sleep(a.cooldown)
    msg = f"measured run time {time.time()-t0:.0f} s for {len(rows)} configs"; print(msg)
    open(os.path.join(out, "timing.txt"), "a").write(msg + "\n"); print("DONE:", csvp)
    return 0
if __name__ == "__main__": sys.exit(main())
