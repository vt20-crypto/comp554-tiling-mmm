#!/usr/bin/env python3
"""Detect knees in memlat CSVs (bench/memlat.c). No hand-read values: every number printed is computed.

Usage: memlat_knees.py [--json OUT.json] FILE.csv [FILE2.csv ...]     (any mix of size/assoc/tlb rows)
       memlat_knees.py --selftest                    (synthetic curves, tests the detector ONLY; not data)

Method (all thresholds are printed and are heuristics, not ground truth):
  1. median ns/load over reps per configuration.
  2. plateau clustering along the swept axis: a new plateau starts at point i when y[i] and y[i+1] both exceed
     (first value of current plateau)*(1+REL)+ABS (two consecutive points => one noisy point cannot split).
  3. a 'knee' is reported as the bracket (last x on the lower plateau, first x on the higher plateau).
Caveats are in docs/MODEL.md; in short: hardware prefetchers, SLC, pseudo-random replacement and physical
page mapping all blur knees; brackets are the honest output, point estimates are not.
"""
import csv, json, statistics, sys, collections

REL, ABS = 0.30, 0.30          # size/assoc plateau step: >30% and >0.3 ns above plateau start
TLB_REL, TLB_ABS = 0.0, 0.6    # tlb: step in (paged - packed) delta of >0.6 ns

def plateaus(xs, ys, rel, abs_):
    """Return list of (x_first, x_last, median_y) plateaus."""
    out, start = [], 0
    n = len(xs)
    i = 1
    def close(a, b):  # plateau = points a..b inclusive
        out.append((xs[a], xs[b], statistics.median(ys[a:b + 1])))
    while i < n:
        thr = ys[start] * (1 + rel) + abs_
        nxt_ok = (ys[i + 1] > thr) if i + 1 < n else True
        if ys[i] > thr and nxt_ok:
            close(start, i - 1); start = i
        i += 1
    close(start, n - 1)
    return out

def report_plateaus(title, xs, ys, rel, abs_, xfmt, unit="ns"):
    pl = plateaus(xs, ys, rel, abs_)
    print(f"  {title}: {len(pl)} plateau(s)")
    for j, (a, b, m) in enumerate(pl):
        print(f"    plateau {j}: x = {xfmt(a)} .. {xfmt(b)}  median {m:.3f} {unit}")
    for j in range(1, len(pl)):
        print(f"    KNEE {j}: between x = {xfmt(pl[j-1][1])} (last on lower plateau) and {xfmt(pl[j][0])} (first on higher)")
    return pl

def kib(b):
    b = int(b)
    return f"{b>>20} MiB" if b >= 1 << 20 and b % (1 << 20) == 0 else (f"{b/1024:g} KiB" if b < 1 << 20 else f"{b/(1<<20):g} MiB")

def load(paths):
    rows = []
    for p in paths:
        with open(p) as f:
            rows += list(csv.DictReader(f))
    return rows

def med_by(rows, keyf):
    g = collections.defaultdict(list)
    for r in rows:
        g[keyf(r)].append(float(r["ns_per_load"]))
    return {k: (statistics.median(v), len(v), min(v), max(v)) for k, v in g.items()}

def do_size(rows):
    rows = [r for r in rows if r["mode"] == "size"]
    if not rows: return None
    m = med_by(rows, lambda r: int(r["ws_bytes"])); xs = sorted(m)
    print("== SIZE: latency vs working set (one node per 128 B line)")
    print("  ws            median_ns  min_ns   max_ns  reps")
    for x in xs: print(f"  {kib(x):<12} {m[x][0]:9.3f} {m[x][2]:8.3f} {m[x][3]:8.3f}  {m[x][1]}")
    pl = report_plateaus("size plateaus", xs, [m[x][0] for x in xs], REL, ABS, kib)
    print(f"  thresholds: step > {REL*100:.0f}% and > {ABS} ns, 2 consecutive points. Knee brackets are on the sweep grid (2^k and 1.5*2^k).")
    return {"plateaus": [{"x_first": a, "x_last": b, "median_ns": md} for a, b, md in pl],
            "knees": [{"last_lower_bytes": pl[j-1][1], "first_higher_bytes": pl[j][0]} for j in range(1, len(pl))]}

def do_assoc(rows):
    rows = [r for r in rows if r["mode"] == "assoc"]
    if not rows: return None
    m = med_by(rows, lambda r: (int(r["stride_bytes"]), int(r["k"])))
    strides = sorted({s for s, _ in m})
    print("== ASSOC: latency vs K lines at stride S (median ns/load)")
    ks = sorted({k for _, k in m})
    print("  S \\ K    " + " ".join(f"{k:>5}" for k in ks))
    for s in strides:
        print(f"  {kib(s):<8} " + " ".join(f"{m[(s,k)][0]:5.1f}" if (s, k) in m else "    -" for k in ks))
    print("  knees per stride (K = number of lines; 'first K on higher plateau' means K lines no longer fit in one set group):")
    firsts = {}
    for s in strides:
        kk = [k for k in ks if (s, k) in m]
        pl = plateaus(kk, [m[(s, k)][0] for k in kk], REL, ABS)
        desc = []
        for j in range(1, len(pl)):
            desc.append(f"K {pl[j-1][1]}->{pl[j][0]} (lat {pl[j-1][2]:.2f}->{pl[j][2]:.2f} ns)")
            firsts.setdefault(j, []).append((s, pl[j][0]))
        print(f"    S={kib(s):<9} " + ("; ".join(desc) if desc else "no knee in sweep"))
    for j, lst in sorted(firsts.items()):
        vals = [k for _, k in lst]
        mode = collections.Counter(vals).most_common(1)[0]
        print(f"  knee #{j}: first-higher-K per stride = {dict((kib(s),k) for s,k in lst)}; most common = {mode[0]} (in {mode[1]}/{len(vals)} strides)")
    print("  Interpretation: if the knee K is the same for all S >= (cache bytes / ways) [all lines then share one set],")
    print("  ways ~= that K - 1 (knee K is the first K that does NOT fit => ways = K-1). For smaller S the knee K scales")
    print("  with the number of sets the stride can reach. Replacement is pseudo-random, so the rise is gradual: treat as +-1.")
    print(f"  thresholds: step > {REL*100:.0f}% and > {ABS} ns, 2 consecutive K values.")
    res = {"first_knee_K_per_stride": {str(s): k for s, k in firsts.get(1, [])}}
    big = [k for s, k in firsts.get(1, []) if s >= 16384]   # strides >= 16 KiB: all lines map to one L1 set group (if 8-way, 128 sets)
    if big:
        mk, cnt = collections.Counter(big).most_common(1)[0]
        res.update(l1_ways_est=mk - 1, l1_ways_agree=f"{cnt}/{len(big)} strides >= 16 KiB",
                   l1_ways_rule="ways = (first K on higher plateau) - 1, modal over strides >= 16 KiB")
    # Secondary rule (added after first look at memlat_v1 data; microbenchmark data only, no sweep data):
    # the primary rule above is contaminated when a knee appears at the control stride S=4 KiB (no conflicts possible there).
    # Here: per stride >= 16 KiB take the K with the LARGEST single latency step (K-1 -> K); ways = K-1 if all agree.
    big_steps = []
    for s in strides:
        if s < 16384: continue
        kk = [k for k in ks if (s, k) in m]; best = None
        for a, b in zip(kk, kk[1:]):
            d = m[(s, b)][0] - m[(s, a)][0]
            if best is None or d > best[0]: best = (d, b)
        if best: big_steps.append(best[1])
    if big_steps:
        mk2, cnt2 = collections.Counter(big_steps).most_common(1)[0]
        res.update(l1_ways_est_maxstep=mk2 - 1, l1_ways_maxstep_agree=f"{cnt2}/{len(big_steps)} strides >= 16 KiB",
                   l1_ways_maxstep_rule="ways = (K with largest latency step) - 1, modal over strides >= 16 KiB")
        print(f"  SECONDARY rule (largest latency step per stride >= 16 KiB): K = {big_steps} -> ways = {mk2-1} ({cnt2}/{len(big_steps)} agree)")
        ctl = [k for s, k in firsts.get(1, []) if s == 4096]
        if ctl: print(f"  NOTE: control stride S=4 KiB shows a first knee at K={ctl[0]} although no set conflict is possible there; "
                      "the primary rule's value is contaminated by that effect.")
    return res

def do_tlb(rows):
    rows = [r for r in rows if r["mode"] == "tlb"]
    if not rows: return None
    m = med_by(rows, lambda r: (int(r["pages"]), r["variant"]))
    pgs = sorted({p for p, _ in m})
    print("== TLB: one line per page; paged vs packed (same line count) and delta")
    print("  pages   paged_ns  packed_ns  delta_ns")
    d = []
    for p in pgs:
        a, b = m[(p, "paged")][0], m[(p, "packed")][0]; d.append(a - b)
        print(f"  {p:<7} {a:8.3f}  {b:9.3f}  {a-b:8.3f}")
    report_plateaus("delta plateaus (paged - packed)", pgs, d, TLB_REL, TLB_ABS, lambda x: f"{x} pages ({kib(int(x)*16384)} reach)")
    print(f"  thresholds: delta step > {TLB_ABS} ns, 2 consecutive points. Page size assumed 16 KiB (sysconf recorded by memlat selftest).")
    pl = plateaus(pgs, d, TLB_REL, TLB_ABS)
    res = {"knees": [{"last_lower_pages": pl[j-1][1], "first_higher_pages": pl[j][0]} for j in range(1, len(pl))]}
    if res["knees"]: res["l1_dtlb_entries_est_lo"] = res["knees"][0]["last_lower_pages"]; res["l1_dtlb_entries_est_hi"] = res["knees"][0]["first_higher_pages"]
    if len(res["knees"]) > 1: res["l2_tlb_entries_est_lo"] = res["knees"][1]["last_lower_pages"]; res["l2_tlb_entries_est_hi"] = res["knees"][1]["first_higher_pages"]
    print("  Caveat: delta also contains page-table-walk cache effects (walk entries compete with data in L1/L2), so the 2nd knee is blurrier.")
    return res

def main(argv):
    if argv and argv[0] == "--selftest":
        print("SELFTEST on SYNTHETIC curves (detector check only; these are not measurements)")
        xs = [4096 * 2 ** i for i in range(15)]
        ys = [1.0 if x <= 2 ** 17 else (3.0 if x <= 2 ** 24 else 9.0) for x in xs]
        pl = plateaus(xs, ys, REL, ABS)
        assert [round(p[2], 1) for p in pl] == [1.0, 3.0, 9.0], pl
        assert pl[0][1] == 2 ** 17 and pl[1][0] == 2 ** 18, pl
        ys2 = list(ys); ys2[3] = 1.4  # single noisy point must not split
        assert len(plateaus(xs, ys2, REL, ABS)) == 3
        flat = [2.0 + 0.02 * (i % 3) for i in range(20)]
        assert len(plateaus(list(range(20)), flat, REL, ABS)) == 1
        print("SELFTEST OK"); return 0
    if not argv: print(__doc__); return 2
    js = None
    if argv[0] == "--json": js, argv = argv[1], argv[2:]
    rows = load(argv)
    out = {"size": do_size(rows), "assoc": do_assoc(rows), "tlb": do_tlb(rows), "inputs": argv}
    if js:
        json.dump(out, open(js, "w"), indent=1); print(f"wrote {js}")
    return 0

if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
