#!/usr/bin/env python3
"""Per-rep sweep CSV -> summary table + empirical best T per (n, dtype).

Usage: summarize.py PER_REP.csv [more.csv ...] [--out-prefix PREFIX]
  Input columns: kernel,dtype,n,T,rep,ns,gflops,qos,build  (the harness per-rep file, e.g. results/raw/<run>/sweep.csv)
  Writes PREFIX_summary.csv (one row per build,kernel,dtype,n,T: reps, median/min/q1/q3/IQR ns, median GFLOPS)
  and PREFIX_best_T.csv (tiled kernel only, default build).
Quartiles: linear interpolation (numpy default), same as the harness. GFLOPS = 2 n^3 / ns, recomputed here.
Best T: argmin of median ns. Ties: any other T with |median_T - median_best| <= max(IQR_T, IQR_best) is listed in
`tied_Ts` (its median is statistically indistinguishable from the best at this noise level, by this simple rule);
`n_tied` > 1 means the 'best T' is not uniquely determined. `edge` is lo/hi when the best T is the smallest/largest
tested for that n (the optimum may lie outside the grid). Configs with < 5 reps are flagged `reps_ok=False`.
"""
import csv, statistics, sys, collections

def quant(s, q):
    pos = q * (len(s) - 1); lo = int(pos); fr = pos - lo
    return s[lo] * (1 - fr) + s[lo + 1] * fr if lo + 1 < len(s) else float(s[lo])

def main(argv):
    pre = "summary_out"
    if "--out-prefix" in argv:
        i = argv.index("--out-prefix"); pre = argv[i + 1]; argv = argv[:i] + argv[i + 2:]
    if not argv: print(__doc__); return 2
    g = collections.defaultdict(list)
    for p in argv:
        with open(p) as f:
            for r in csv.DictReader(f):
                g[(r["build"], r["kernel"], r["dtype"], int(r["n"]), int(r["T"]))].append(float(r["ns"]))
    rows = []
    for (b, k, d, n, T), v in sorted(g.items()):
        s = sorted(v); q1, q3 = quant(s, .25), quant(s, .75); med = statistics.median(s)
        rows.append(dict(build=b, kernel=k, dtype=d, n=n, T=T, reps=len(s), reps_ok=len(s) >= 5, median_ns=med,
                         min_ns=s[0], q1_ns=q1, q3_ns=q3, iqr_ns=q3 - q1, median_gflops=2.0 * n ** 3 / med,
                         max_gflops=2.0 * n ** 3 / s[0]))
    with open(pre + "_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    by = collections.defaultdict(list)
    for r in rows:
        if r["kernel"] == "tiled" and r["build"] == "default": by[(r["n"], r["dtype"])].append(r)
    best = []
    for (n, d), lst in sorted(by.items()):
        lst.sort(key=lambda r: r["median_ns"]); b0 = lst[0]
        tied = sorted(r["T"] for r in lst if abs(r["median_ns"] - b0["median_ns"]) <= max(r["iqr_ns"], b0["iqr_ns"]))
        Ts = sorted(r["T"] for r in lst)
        edge = "lo" if b0["T"] == Ts[0] else "hi" if b0["T"] == Ts[-1] else ""
        best.append(dict(n=n, dtype=d, best_T=b0["T"], best_median_gflops=b0["median_gflops"], best_iqr_ns=b0["iqr_ns"],
                         n_tied=len(tied), tied_Ts=" ".join(map(str, tied)), edge=edge, n_T_tested=len(Ts)))
    if best:
        with open(pre + "_best_T.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(best[0])); w.writeheader(); w.writerows(best)
    print(f"{len(rows)} configs -> {pre}_summary.csv; {len(best)} (n,dtype) best-T rows -> {pre}_best_T.csv")
    print("n,dtype,best_T,best_gflops,n_tied,tied_Ts,edge")
    for b in best: print(f"{b['n']},{b['dtype']},{b['best_T']},{b['best_median_gflops']:.3f},{b['n_tied']},{b['tied_Ts']},{b['edge']}")
    bad = [r for r in rows if not r["reps_ok"]]
    if bad: print(f"WARNING: {len(bad)} configs have < 5 reps (reps_ok=False)")
    return 0

if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
