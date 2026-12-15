#!/usr/bin/env python3
"""P-core energy repeat analysis: noise bars on the energy-optimal-T vs time-optimal-T claim.

Usage: analysis/energy_pcore_repeat.py [REPEAT_DIR] [--orig-dir DIR] [--out DIR]

Inputs (each read once as bytes, sha256 recorded in every output's .src.json sidecar):
  REPEAT_DIR/energy_summary.csv   results/raw/energy_pcore_repeat_20261215_041425 (33 runs = tiled, P-core QoS, n=1000; d T=16,40,80,112,256,512; f T=16,72,128,256,512; x3)
  ORIG_DIR/energy_summary.csv     results/raw/energy_20261214_201616 (original single run per config; only the matching 11 rows are used)

Per (dtype, T), two samples: "rep" = the 3 repeats; "rep+orig" = the 3 repeats plus the original single run (4 values).
For each of GFLOPS, J/GFLOP gross, J/GFLOP net, P_run_W, P_net_W: n, median, min, max, CV (sample std ddof=1 / mean).

DECISION RULES (fixed here; the thresholds below are the task statement's suggestion, not tuned to the numbers).
 time-opt T   = argmax median GFLOPS over the T set of that dtype.
 energy-opt T = argmin median J/GFLOP net (and, separately, gross).
 Two T values A,B are INDISTINGUISHABLE on a metric iff
     (i) their [min, max] ranges overlap, OR
     (ii) their medians differ by less than the larger of the two CVs (relative difference |medA-medB|/min(medA,medB) < max(CV_A, CV_B)).
 Otherwise DISTINGUISHABLE.  Evaluated on both samples (rep, rep+orig); the claim "agree within noise" requires indistinguishability on both.
 (a) energy-opt vs time-opt: distinguishable or not, on J/GFLOP net and gross, plus float T=128 vs T=512 and double T=112 vs each other T.
 (b) original single run inside the repeat range: min <= orig <= max (per metric); also reported relative to the median.
 (c) Spearman rho between median J/GFLOP and 1/median GFLOPS over the T values (per dtype, pooled, and over all 33 individual runs).
Nothing is estimated: every number is a column of the inputs or arithmetic on such columns.
"""
import argparse, datetime, hashlib, io, itertools, json, os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
TILING = os.path.dirname(HERE)
RAW = os.path.join(TILING, "results", "raw")
sources = {}
METRICS = [("gflops", "gflops"), ("J_gross", "J_per_GFLOP_gross"), ("J_net", "J_per_GFLOP_net"), ("P_run_W", "P_run_W"), ("P_net_W", "P_net_W")]


def rd(path, **kw):
    with open(path, "rb") as f:
        b = f.read()
    sources[os.path.relpath(path, TILING)] = hashlib.sha256(b).hexdigest()
    return pd.read_csv(io.BytesIO(b), **kw)


def sidecar(outdir, name):
    with open(os.path.join(outdir, name + ".src.json"), "w") as f:
        json.dump(dict(output=name, generated=datetime.datetime.now().isoformat(timespec="seconds"), sources=sources), f, indent=1)


def cv(x):
    x = np.asarray(x, float)
    return float(np.std(x, ddof=1) / np.mean(x)) if len(x) > 1 else float("nan")


def indist(a, b):
    """a, b: dicts with min,max,median,cv.  Returns (indistinguishable, reason)."""
    if a["min"] <= b["max"] and b["min"] <= a["max"]:
        return True, "ranges overlap"
    rel = abs(a["median"] - b["median"]) / min(a["median"], b["median"])
    c = max(a["cv"], b["cv"])
    if rel < c:
        return True, f"median diff {100*rel:.2f}% < max CV {100*c:.2f}%"
    return False, f"ranges disjoint; median diff {100*rel:.2f}% >= max CV {100*c:.2f}%"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rep", nargs="?", default=os.path.join(RAW, "energy_pcore_repeat_20261215_041425"))
    ap.add_argument("--orig-dir", default=os.path.join(RAW, "energy_20261214_201616"))
    ap.add_argument("--out", default=os.path.join(HERE, "out", "energy_pcore_repeat_20261215"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    L, outs = [], []
    rr = rd(os.path.join(a.rep, "energy_summary.csv"), comment="#")
    oo = rd(os.path.join(a.orig_dir, "energy_summary.csv"), comment="#")
    oo = oo[(oo.kernel == "tiled") & (oo.qos == "p") & (oo.n == 1000)]
    L.append(f"repeat runs: {len(rr)}; check_pass PASS: {int((rr.check_pass=='PASS').sum())}; run_rc != 0: {int((rr.run_rc!=0).sum())}; "
             f"low_samples flagged: {int(rr.low_samples.sum())}; timed_frac {rr.timed_frac.min():.3f} .. {rr.timed_frac.max():.3f}; "
             f"n_idle {rr.n_idle.min()}..{rr.n_idle.max()}; n_run {rr.n_run.min()}..{rr.n_run.max()}; P_idle_W {rr.P_idle_W.min():.4f} .. {rr.P_idle_W.max():.4f}")
    allr = pd.concat([rr.assign(source="repeat"), oo.assign(source="orig")], ignore_index=True)
    allr = allr[["source", "config_id", "kernel", "dtype", "n", "T", "qos", "gflops", "check_pass", "timed_frac", "n_idle", "n_run", "low_samples",
                 "P_idle_W", "P_run_W", "P_net_W", "J_per_GFLOP_gross", "J_per_GFLOP_net"]]
    allr.sort_values(["dtype", "T", "source", "config_id"]).to_csv(os.path.join(a.out, "table_runs_all.csv"), index=False); outs.append("table_runs_all.csv")

    # ---- stats
    rows = []; S = {}
    for (d, T), g in rr.groupby(["dtype", "T"]):
        o = oo[(oo.dtype == d) & (oo["T"] == T)]
        assert len(o) == 1 and len(g) == 3, (d, T, len(o), len(g))
        for samp, df in [("rep", g), ("rep+orig", pd.concat([g, o]))]:
            rec = dict(dtype=d, T=int(T), sample=samp)
            for nm, col in METRICS:
                v = df[col].astype(float).values
                st = dict(n=len(v), median=float(np.median(v)), min=float(v.min()), max=float(v.max()), cv=cv(v))
                S[(d, int(T), samp, nm)] = st
                for k, x in st.items():
                    rec[f"{nm}_{k}"] = x
            rows.append(rec)
        for nm, col in METRICS:
            S[(d, int(T), "orig", nm)] = float(o[col].iloc[0])
    st = pd.DataFrame(rows).sort_values(["dtype", "T", "sample"], key=lambda c: c if c.name != "sample" else c.map({"rep": 0, "rep+orig": 1}))
    st.to_csv(os.path.join(a.out, "table_repeat_stats.csv"), index=False); outs.append("table_repeat_stats.csv")
    L.append("\nPER-(dtype,T) STATISTICS (tiled, P-core QoS, n=1000).  CV in %.  samples: rep = 3 repeats; rep+orig = 3 repeats + original run (n=4).")
    Ts = {d: sorted(rr[rr.dtype == d]["T"].unique()) for d in ["d", "f"]}
    for d in ["d", "f"]:
        for T in Ts[d]:
            for samp in ["rep", "rep+orig"]:
                parts = []
                for nm, _ in METRICS:
                    s = S[(d, int(T), samp, nm)]
                    parts.append(f"{nm} n={s['n']} med {s['median']:.5g} [{s['min']:.5g}, {s['max']:.5g}] CV {100*s['cv']:.2f}%")
                L.append(f"  {d} T={int(T)} {samp}: " + " | ".join(parts))

    # ---- (a) optimal T and distinguishability
    L.append("\n(a) OPTIMAL T AND DISTINGUISHABILITY")
    L.append("Rule: A,B indistinguishable iff [min,max] overlap OR relative median difference < max(CV_A, CV_B).")
    opt = []; pair_rows = []
    for d in ["d", "f"]:
        for samp in ["rep", "rep+orig"]:
            t_time = max(Ts[d], key=lambda T: S[(d, int(T), samp, "gflops")]["median"])
            t_net = min(Ts[d], key=lambda T: S[(d, int(T), samp, "J_net")]["median"])
            t_gr = min(Ts[d], key=lambda T: S[(d, int(T), samp, "J_gross")]["median"])
            res = {}
            for nm, ref in [("J_net", t_net), ("J_gross", t_gr)]:
                ind, why = indist(S[(d, int(t_time), samp, nm)], S[(d, int(ref), samp, nm)])
                res[nm] = (ind, why)
            ind_g, why_g = indist(S[(d, int(t_time), samp, "gflops")], S[(d, int(t_net), samp, "gflops")])
            opt.append(dict(dtype=d, sample=samp, T_time_opt=int(t_time), T_energy_opt_net=int(t_net), T_energy_opt_gross=int(t_gr),
                            coincide_net=t_time == t_net, coincide_gross=t_time == t_gr,
                            time_vs_energy_net_indistinguishable_on_Jnet=res["J_net"][0], reason_Jnet=res["J_net"][1],
                            time_vs_energy_gross_indistinguishable_on_Jgross=res["J_gross"][0], reason_Jgross=res["J_gross"][1],
                            time_vs_energy_net_indistinguishable_on_gflops=ind_g, reason_gflops=why_g,
                            gflops_median_time_opt=S[(d, int(t_time), samp, "gflops")]["median"],
                            Jnet_median_energy_opt=S[(d, int(t_net), samp, "J_net")]["median"],
                            Jnet_median_at_time_opt=S[(d, int(t_time), samp, "J_net")]["median"],
                            Jnet_excess_time_opt_over_energy_opt_pct=100 * (S[(d, int(t_time), samp, "J_net")]["median"] / S[(d, int(t_net), samp, "J_net")]["median"] - 1)))
            o = opt[-1]
            L.append(f"  {d} [{samp}]: time-opt T={o['T_time_opt']} ({o['gflops_median_time_opt']:.4f} GFLOPS median); energy-opt net T={o['T_energy_opt_net']} "
                     f"(J_net median {o['Jnet_median_energy_opt']:.5f}), gross T={o['T_energy_opt_gross']}; coincide net={o['coincide_net']} gross={o['coincide_gross']}; "
                     f"J_net at time-opt {o['Jnet_median_at_time_opt']:.5f} (+{o['Jnet_excess_time_opt_over_energy_opt_pct']:.2f}% over min).")
            L.append(f"      time-opt vs energy-opt(net): on J_net indistinguishable={res['J_net'][0]} ({res['J_net'][1]}); on J_gross(gross-opt) indistinguishable={res['J_gross'][0]} ({res['J_gross'][1]}); "
                     f"on GFLOPS indistinguishable={ind_g} ({why_g})")
            # all pairs
            for A_, B_ in itertools.combinations(Ts[d], 2):
                for nm in ["gflops", "J_net", "J_gross"]:
                    ind, why = indist(S[(d, int(A_), samp, nm)], S[(d, int(B_), samp, nm)])
                    pair_rows.append(dict(dtype=d, sample=samp, metric=nm, T_a=int(A_), T_b=int(B_), indistinguishable=ind, reason=why))
    pd.DataFrame(opt).to_csv(os.path.join(a.out, "table_optimal_T_repeat.csv"), index=False); outs.append("table_optimal_T_repeat.csv")
    pr = pd.DataFrame(pair_rows)
    pr.to_csv(os.path.join(a.out, "table_pairwise_distinguishability.csv"), index=False); outs.append("table_pairwise_distinguishability.csv")
    L.append("\n  Specific pairs asked for:")
    for samp in ["rep", "rep+orig"]:
        for (d, A_, B_) in [("f", 128, 512), ("d", 112, 80), ("d", 112, 256), ("d", 112, 40), ("d", 112, 512), ("d", 112, 16)]:
            for nm in ["gflops", "J_net", "J_gross"]:
                x = pr[(pr.dtype == d) & (pr["sample"] == samp) & (pr.metric == nm) & (((pr.T_a == A_) & (pr.T_b == B_)) | ((pr.T_a == B_) & (pr.T_b == A_)))].iloc[0]
                sa, sb = S[(d, A_, samp, nm)], S[(d, B_, samp, nm)]
                L.append(f"  [{samp}] {d} T={A_} vs T={B_} on {nm}: {A_}: med {sa['median']:.5g} [{sa['min']:.5g},{sa['max']:.5g}] CV {100*sa['cv']:.2f}% ; "
                         f"{B_}: med {sb['median']:.5g} [{sb['min']:.5g},{sb['max']:.5g}] CV {100*sb['cv']:.2f}% -> "
                         f"{'INDISTINGUISHABLE' if x.indistinguishable else 'DISTINGUISHABLE'} ({x.reason})")
    L.append("\n  Count of indistinguishable T pairs (all pairs within dtype):")
    for samp in ["rep", "rep+orig"]:
        for d in ["d", "f"]:
            for nm in ["gflops", "J_net", "J_gross"]:
                x = pr[(pr.dtype == d) & (pr["sample"] == samp) & (pr.metric == nm)]
                L.append(f"  [{samp}] {d} {nm}: {int(x.indistinguishable.sum())} of {len(x)} pairs indistinguishable")

    # ---- (b) orig inside repeat range
    L.append("\n(b) ORIGINAL SINGLE RUN vs REPEAT RANGE [min, max of the 3 repeats]")
    brows = []
    for d in ["d", "f"]:
        for T in Ts[d]:
            for nm, _ in METRICS:
                s = S[(d, int(T), "rep", nm)]; ov = S[(d, int(T), "orig", nm)]
                inside = s["min"] <= ov <= s["max"]
                brows.append(dict(dtype=d, T=int(T), metric=nm, orig=ov, rep_min=s["min"], rep_median=s["median"], rep_max=s["max"], inside=inside,
                                  orig_vs_median_pct=100 * (ov / s["median"] - 1)))
    br = pd.DataFrame(brows)
    br.to_csv(os.path.join(a.out, "table_orig_in_range.csv"), index=False); outs.append("table_orig_in_range.csv")
    for nm, _ in METRICS:
        x = br[br.metric == nm]
        L.append(f"  {nm}: orig inside repeat [min,max] in {int(x.inside.sum())} of {len(x)} (dtype,T); orig vs repeat median: min {x.orig_vs_median_pct.min():+.2f}% max {x.orig_vs_median_pct.max():+.2f}%")
        for _, r in x[~x.inside].iterrows():
            L.append(f"      OUTSIDE: {r["dtype"]} T={r["T"]}: orig {r.orig:.5g} vs repeats [{r.rep_min:.5g}, {r.rep_max:.5g}] (median {r.rep_median:.5g}; orig {r.orig_vs_median_pct:+.2f}%)")

    # ---- (c) Spearman
    L.append("\n(c) SPEARMAN rho( J/GFLOP , 1/GFLOPS )")
    for samp in ["rep", "rep+orig"]:
        for d in ["d", "f", "both"]:
            ds = ["d", "f"] if d == "both" else [d]
            pts = [(S[(dd, int(T), samp, "J_net")]["median"], S[(dd, int(T), samp, "J_gross")]["median"], S[(dd, int(T), samp, "gflops")]["median"]) for dd in ds for T in Ts[dd]]
            p = pd.DataFrame(pts, columns=["jn", "jg", "gf"])
            L.append(f"  medians [{samp}] {d}: n={len(p)} rho(J_net,1/GFLOPS)={p.jn.corr(1/p.gf, method='spearman'):.3f}; rho(J_gross,1/GFLOPS)={p.jg.corr(1/p.gf, method='spearman'):.3f}")
    for lab, df in [("33 individual repeat runs", rr), ("11 original runs", oo), ("33 repeats + 11 original", pd.concat([rr, oo]))]:
        L.append(f"  {lab}: n={len(df)} rho(J_net,1/GFLOPS)={df.J_per_GFLOP_net.corr(1/df.gflops, method='spearman'):.3f}; "
                 f"rho(J_gross,1/GFLOPS)={df.J_per_GFLOP_gross.corr(1/df.gflops, method='spearman'):.3f}; rho(P_run_W,GFLOPS)={df.P_run_W.corr(df.gflops, method='spearman'):.3f}")
    with open(os.path.join(a.out, "summary.txt"), "w") as f:
        f.write("\n".join(L) + "\n")
    outs.append("summary.txt")
    print("\n".join(L))
    for nme in outs:
        sidecar(a.out, nme)
    print("wrote:", ", ".join(outs))


if __name__ == "__main__":
    main()
