#!/usr/bin/env python3
"""Noise gate: fraction of configs with IQR/median > 5% (gate: <= 20%), worst configs, all-checks status.
Usage: noise_gate.py RUN_DIR   (reads RUN_DIR/sweep.csv per-rep and RUN_DIR/sweep_summary.csv; prints and writes RUN_DIR/noise_gate.txt)
Also reports whether the max-ns rep of each noisy config is the first rep (rep index 0) or not, and inner-count stats."""
import csv, collections, statistics, sys, os
d = sys.argv[1]
reps = collections.defaultdict(list)
inner = {}
for r in csv.DictReader(open(os.path.join(d, "sweep.csv"))):
    k = (r["build"], r["kernel"], r["dtype"], int(r["n"]), int(r["T"]))
    reps[k].append((int(r["rep"]), float(r["ns"]))); inner[k] = int(r.get("inner", 1))
def q(s, p):
    pos = p * (len(s) - 1); lo = int(pos); fr = pos - lo
    return s[lo] * (1 - fr) + s[lo + 1] * fr if lo + 1 < len(s) else s[lo]
rows = []
for k, v in reps.items():
    v.sort(); xs = sorted(x for _, x in v); med = statistics.median(xs)
    iqr = q(xs, .75) - q(xs, .25)
    worst_rep = max(v, key=lambda t: t[1])[0]
    rows.append((iqr / med, k, med, worst_rep, len(v), inner[k]))
rows.sort(reverse=True)
noisy = [r for r in rows if r[0] > 0.05]
chk = list(csv.DictReader(open(os.path.join(d, "sweep_summary.csv"))))
fails = [r for r in chk if r["check_pass"] != "PASS"]
out = []
out.append(f"configs={len(rows)}  IQR/median>5%: {len(noisy)} ({100*len(noisy)/len(rows):.1f}%)  gate<=20%: {'PASS' if len(noisy)/len(rows) <= 0.2 else 'FAIL'}")
out.append(f"checks: {len(chk)-len(fails)}/{len(chk)} PASS" + ("" if not fails else "  FAILED: " + "; ".join(f"{r['kernel']} {r['dtype']} n={r['n']} T={r['T']}" for r in fails)))
out.append(f"inner: min={min(r[5] for r in rows)} max={max(r[5] for r in rows)}; reps per config: {sorted(set(r[4] for r in rows))}")
out.append("worst 10 (IQR/median, build kernel dtype n T, median_ns, rep index of slowest rep, inner):")
for r in rows[:10]: out.append(f"  {r[0]*100:6.2f}%  {' '.join(map(str, r[1]))}  median_ns={r[2]:.0f}  slowest_rep={r[3]}  inner={r[5]}")
if noisy:
    c = collections.Counter(r[3] for r in noisy); out.append(f"noisy configs: slowest-rep index histogram {dict(sorted(c.items()))}")
    ck = collections.Counter((r[1][1]) for r in noisy); out.append(f"noisy configs by kernel: {dict(ck)}")
    cn = collections.Counter(r[1][3] for r in noisy); out.append(f"noisy configs by n: {dict(sorted(cn.items()))}")
open(os.path.join(d, "noise_gate.txt"), "w").write("\n".join(out) + "\n"); print("\n".join(out))
