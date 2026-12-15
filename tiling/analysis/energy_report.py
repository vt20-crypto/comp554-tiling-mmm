#!/usr/bin/env python3
"""Energy results: energy_summary.csv (+ sweep CSVs for cross-checks) -> tables, figure, summary under analysis/out/energy_20261214/.

Usage: analysis/energy_report.py [ENERGY_DIR] [--out DIR] [--fig-dir ../report/figures] [--tex-dir ../report/sections]

Inputs (each read once as bytes, hashed, parsed from those bytes; sha256 in every output's .src.json sidecar):
  ENERGY_DIR/energy_summary.csv                 (made by energy_analyze.py)
  results/raw/sweep_20261210_221724/sweep_summary.csv, sweep_ext_T_*/sweep_summary.csv, neon_defaults_*/, ecore_gemm_*/
  analysis/out/final_20261214/table4_best_T.csv (sweep best T per n, dtype)
Definitions: see the header of energy_summary.csv.  J/GFLOP_net = P_net/gflops, gross = P_run/gflops.
Optimum within a set = argmin J/GFLOP (energy) or argmax gflops (time), over the T values actually run in the energy run only.
Nothing here is estimated: every printed number is a column of an input file or arithmetic on two of them (ratio, difference).
"""
import argparse, hashlib, io, json, os, sys, datetime
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dv_style as S

HERE = os.path.dirname(os.path.abspath(__file__))
TILING = os.path.dirname(HERE)
SW = os.path.join(TILING, "results", "raw")
SWEEP_SRC = [("main", "sweep_20261210_221724"), ("ext", "sweep_ext_T_20261214_175823"),
             ("neon", "neon_defaults_20261214_181419"), ("ecore", "ecore_gemm_20261214_181951")]
DTN = {"d": "double", "f": "float"}
NS = [1000, 2048, 3000]
sources = {}


def rd(path, **kw):
    with open(path, "rb") as f:
        b = f.read()
    sources[os.path.relpath(path, TILING)] = hashlib.sha256(b).hexdigest()
    return pd.read_csv(io.BytesIO(b), **kw)


def sidecar(outdir, name):
    with open(os.path.join(outdir, name + ".src.json"), "w") as f:
        json.dump(dict(output=name, generated=datetime.datetime.now().isoformat(timespec="seconds"), sources=sources), f, indent=1)


def g(x, p=3):
    return "--" if pd.isna(x) else f"{x:.{p}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("edir", nargs="?", default=os.path.join(TILING, "results/raw/energy_20261214_201616"))
    ap.add_argument("--repeat-dir", default=os.path.join(TILING, "results/raw/energy_pcore_repeat_20261215_041425"),
                    help="P-core repeat run (3 repeats of tiled n=1000); drawn as median and min-max bars on the n=1000 panels; '' disables")
    ap.add_argument("--out", default=os.path.join(HERE, "out", "energy_20261214"))
    ap.add_argument("--fig-dir", default=os.path.join(os.path.dirname(TILING), "report", "figures"))
    ap.add_argument("--tex-dir", default=os.path.join(os.path.dirname(TILING), "report", "sections"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    S.apply()
    e = rd(os.path.join(a.edir, "energy_summary.csv"), comment="#")
    e["pass"] = e["check_pass"] == "PASS"
    outs = []
    L = []  # summary lines

    # ---- (a) all configs
    cols = ["kernel", "dtype", "n", "T", "qos", "gflops", "P_idle_W", "P_run_W", "P_net_W", "J_per_GFLOP_gross", "J_per_GFLOP_net",
            "GFLOPS_per_W_gross", "GFLOPS_per_W_net", "timed_frac", "pass", "low_samples", "run_rc"]
    ta = e.sort_values(["qos", "dtype", "n", "kernel", "T"])[cols]
    ta.to_csv(os.path.join(a.out, "table_all_configs.csv"), index=False); outs.append("table_all_configs.csv")
    L.append(f"configs: {len(e)}; PASS: {int(e['pass'].sum())}; low_samples flagged: {int(e['low_samples'].sum())}; run_rc!=0: {int((e['run_rc']!=0).sum())}")
    L.append(f"timed_frac range: {e['timed_frac'].min():.3f} .. {e['timed_frac'].max():.3f}")
    L.append(f"P_idle_W range: {e['P_idle_W'].min():.4f} .. {e['P_idle_W'].max():.4f}; median {e['P_idle_W'].median():.4f}; "
             f"configs with P_idle_W > 1.0 W: {int((e['P_idle_W']>1.0).sum())}")
    L.append(f"P_net_W <= 0 (net metrics undefined): {int((e['P_net_W']<=0).sum())} configs: "
             + ", ".join(e.loc[e['P_net_W'] <= 0, 'config_id']))
    L.append(f"max gpu_run_W: {e['gpu_run_W'].max():.4f}; max ane_run_W: {e['ane_run_W'].max():.4f}")
    for k in ["tiled", "ikj", "neon", "accel"]:
        x = e[(e.kernel == k) & (e.qos == "p")]
        L.append(f"P-core {k}: n_cfg={len(x)} P_run_W {x['P_run_W'].min():.3f} .. {x['P_run_W'].max():.3f}; "
                 f"J/GFLOP net {x['J_per_GFLOP_net'].min():.5f} .. {x['J_per_GFLOP_net'].max():.5f}")
    x = e[(e.kernel == "tiled") & (e.qos == "p")]
    L.append(f"P-core tiled: Spearman rho(J_per_GFLOP_net, 1/gflops) = {x['J_per_GFLOP_net'].corr(1 / x['gflops'], method='spearman'):.3f}; "
             f"Spearman rho(P_run_W, gflops) = {x['P_run_W'].corr(x['gflops'], method='spearman'):.3f}")
    x = e[e.qos == "e"]
    L.append(f"E-core: P_run_W {x['P_run_W'].min():.4f} .. {x['P_run_W'].max():.4f}; P_net_W {x['P_net_W'].min():.4f} .. {x['P_net_W'].max():.4f}")

    # ---- (b) tiled vs T, P-cores
    sw_best = rd(os.path.join(TILING, "analysis/out/final_20261214/table4_best_T.csv"))
    tp = e[(e.kernel == "tiled") & (e.qos == "p")].copy()
    rows = []
    for d in ["d", "f"]:
        for n in NS:
            s = tp[(tp.dtype == d) & (tp.n == n)].sort_values("T")
            tt = int(s.loc[s.gflops.idxmax(), "T"])
            en = int(s.loc[s.J_per_GFLOP_net.idxmin(), "T"])
            eg = int(s.loc[s.J_per_GFLOP_gross.idxmin(), "T"])
            sb = sw_best[(sw_best.dtype == d) & (sw_best.n == n)].iloc[0]
            rows.append(dict(dtype=d, n=n, T_set=" ".join(str(int(t)) for t in s["T"]), T_time_opt=tt, T_energy_opt_net=en,
                             T_energy_opt_gross=eg, coincide_net=tt == en, coincide_gross=tt == eg,
                             gflops_at_time_opt=s.gflops.max(), Jnet_at_energy_opt=s.J_per_GFLOP_net.min(),
                             Jnet_at_time_opt=float(s.loc[s["T"] == tt, "J_per_GFLOP_net"].iloc[0]),
                             Jgross_at_energy_opt_gross=s.J_per_GFLOP_gross.min(),
                             Jgross_at_time_opt=float(s.loc[s["T"] == tt, "J_per_GFLOP_gross"].iloc[0]),
                             worst_over_best_Jnet=s.J_per_GFLOP_net.max() / s.J_per_GFLOP_net.min(),
                             Jnet_excess_of_time_opt_over_energy_opt_pct=100 * (float(s.loc[s["T"] == tt, "J_per_GFLOP_net"].iloc[0]) / s.J_per_GFLOP_net.min() - 1),
                             sweep_best_T=int(sb.best_T), sweep_best_gflops=sb.best_gflops,
                             sweep_best_T_in_energy_set=int(sb.best_T) in set(s["T"].astype(int)),
                             time_opt_equals_sweep_best=tt == int(sb.best_T)))
    tb = pd.DataFrame(rows)
    tb.to_csv(os.path.join(a.out, "table_optimal_T.csv"), index=False); outs.append("table_optimal_T.csv")
    L.append("\nOptimal T within the T set run in the energy run (P-cores, tiled):")
    for _, r in tb.iterrows():
        L.append(f"  {r["dtype"]} n={r.n}: T set [{r.T_set}]  time-opt T={r.T_time_opt} ({r.gflops_at_time_opt:.3f} GFLOPS)  "
                 f"energy-opt(net) T={r.T_energy_opt_net} ({r.Jnet_at_energy_opt:.5f} J/GFLOP)  energy-opt(gross) T={r.T_energy_opt_gross} "
                 f"({r.Jgross_at_energy_opt_gross:.5f} J/GFLOP)  coincide net={r.coincide_net} gross={r.coincide_gross}  "
                 f"worst/best J_net {r.worst_over_best_Jnet:.3f}; time-opt J_net excess over min {r.Jnet_excess_of_time_opt_over_energy_opt_pct:.2f}% "
                 f"| sweep best T={r.sweep_best_T} ({r.sweep_best_gflops:.3f} GFLOPS) in energy set={r.sweep_best_T_in_energy_set} "
                 f"time-opt==sweep best: {r.time_opt_equals_sweep_best}")

    rep = rd(os.path.join(a.repeat_dir, "energy_summary.csv"), comment="#") if a.repeat_dir else None
    fig, ax = plt.subplots(2, 3, figsize=(10.5, 5.6), sharex=False)
    for i, d in enumerate(["d", "f"]):
        for j, n in enumerate(NS):
            s = tp[(tp.dtype == d) & (tp.n == n)].sort_values("T")
            A = ax[i, j]
            A.plot(s["T"], s.J_per_GFLOP_net, color=S.CAT[0], marker="o", ls="-", label="J/GFLOP net")
            A.plot(s["T"], s.J_per_GFLOP_gross, color=S.CAT[2], marker="s", ls="--", label="J/GFLOP gross")
            r = tb[(tb.dtype == d) & (tb.n == n)].iloc[0]
            en = s[s["T"] == r.T_energy_opt_net]
            A.plot(en["T"], en.J_per_GFLOP_net, marker="*", ms=14, color=S.CAT[0], mfc="none", mew=1.5, ls="none", label="energy-opt (net)")
            A.set_xscale("log", base=2)
            A.set_xlabel("tile size T"); A.set_ylim(bottom=0)
            if j == 0: A.set_ylabel("J/GFLOP (CPU power / GFLOPS)")
            B = A.twinx(); B.spines["right"].set_visible(True); B.grid(False)
            B.plot(s["T"], s.gflops, color=S.CAT[1], marker="^", ls=":", label="GFLOPS")
            to = s[s["T"] == r.T_time_opt]
            B.plot(to["T"], to.gflops, marker="D", ms=10, color=S.CAT[1], mfc="none", mew=1.5, ls="none", label="time-opt")
            B.set_ylim(bottom=0)
            if rep is not None and n == 1000:   # repeat run: median and [min, max] of 3 repeats per T (original single run stays as the line)
                rs = rep[(rep.kernel == "tiled") & (rep.qos == "p") & (rep.dtype == d) & (rep.n == n)].groupby("T")
                for col, ax_, c, lab, off in [("J_per_GFLOP_net", A, S.CAT[0], "3 repeats: median, min-max", 0.97),
                                              ("gflops", B, S.CAT[1], "_nolegend_", 1.03)]:
                    md, lo, hi = rs[col].median(), rs[col].min(), rs[col].max()
                    ax_.errorbar(md.index * off, md.values, yerr=[(md - lo).values, (hi - md).values], fmt="none", ecolor=c, elinewidth=1.4,
                                 capsize=2.5, alpha=0.9, label=lab)
            if j == 2: B.set_ylabel("GFLOPS", color=S.CAT[1])
            A.set_title(f"{DTN[d]}, n={n}  (time-opt T={r.T_time_opt}, energy-opt T={r.T_energy_opt_net})", fontsize=7.5)
            if i == 0 and j == 0:
                h1, l1 = A.get_legend_handles_labels(); h2, l2 = B.get_legend_handles_labels()
                A.legend(h1 + h2, l1 + l2, loc="lower right", fontsize=5.5, framealpha=0.85)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    short = f"energy_summary.csv:{sources[os.path.relpath(os.path.join(a.edir, 'energy_summary.csv'), TILING)][:10]}"
    S.stamp(fig, f"fig10_energy_vs_T.png | src {short} | tiled, P-cores, line = one run per point; n=1000 bars = 3 repeats (+" + os.path.basename(a.repeat_dir) + ")", None)
    for dd in (a.out, a.fig_dir):
        os.makedirs(dd, exist_ok=True)
        fig.savefig(os.path.join(dd, "fig10_energy_vs_T.png"), dpi=130)
    plt.close(fig); outs.append("fig10_energy_vs_T.png")

    # ---- (c) kernel comparison (P-cores)
    rows = []
    for d in ["d", "f"]:
        for n in NS:
            base = e[(e.dtype == d) & (e.n == n) & (e.qos == "p")]
            r = tb[(tb.dtype == d) & (tb.n == n)].iloc[0]
            pick = {"ikj": base[base.kernel == "ikj"], "tiled_time_opt": base[(base.kernel == "tiled") & (base["T"] == r.T_time_opt)],
                    "neon": base[base.kernel == "neon"], "accel": base[base.kernel == "accel"]}
            for k, s in pick.items():
                assert len(s) == 1, (d, n, k, len(s))
                s = s.iloc[0]
                rows.append(dict(dtype=d, n=n, kernel=k, T=int(s["T"]), gflops=s.gflops, P_run_W=s.P_run_W, P_net_W=s.P_net_W, P_idle_W=s.P_idle_W,
                                 J_per_GFLOP_net=s.J_per_GFLOP_net, J_per_GFLOP_gross=s.J_per_GFLOP_gross,
                                 GFLOPS_per_W_net=s.GFLOPS_per_W_net, GFLOPS_per_W_gross=s.GFLOPS_per_W_gross))
    kc = pd.DataFrame(rows)
    for m in ["J_per_GFLOP_net", "J_per_GFLOP_gross"]:  # ratio of tiled to X (>1: X uses less energy per GFLOP)
        t = kc[kc.kernel == "tiled_time_opt"].set_index(["dtype", "n"])[m]
        kc["tiled_over_" + m] = [t.loc[(r["dtype"], r.n)] / r[m] for _, r in kc.iterrows()]
    kc.to_csv(os.path.join(a.out, "table_kernel_compare.csv"), index=False); outs.append("table_kernel_compare.csv")
    L.append("\nKernel comparison (P-cores), tiled at its time-optimal T within the energy set; ratio = tiled J/GFLOP / kernel J/GFLOP:")
    for _, r in kc.iterrows():
        L.append(f"  {r["dtype"]} n={r.n} {r.kernel:15s} T={r['T']:<5d} {r.gflops:9.3f} GFLOPS  P_run {r.P_run_W:.3f} W  P_net {r.P_net_W:.3f} W  "
                 f"J/GFLOP net {r.J_per_GFLOP_net:.5f} gross {r.J_per_GFLOP_gross:.5f}  tiled/this net {r.tiled_over_J_per_GFLOP_net:.2f} gross {r.tiled_over_J_per_GFLOP_gross:.2f}")

    # ---- (d) P vs E (double n=1000)
    q = e[(e.dtype == "d") & (e.n == 1000)]
    pe = []
    for _, r in q[q.qos == "e"].iterrows():
        m = q[(q.qos == "p") & (q.kernel == r.kernel) & (q["T"] == r["T"])]
        if len(m) == 0:
            pe.append(dict(kernel=r.kernel, T=int(r["T"]), paired=False, **{f"e_{c}": r[c] for c in ["gflops", "P_run_W", "P_net_W", "GFLOPS_per_W_gross", "GFLOPS_per_W_net", "J_per_GFLOP_gross"]}))
            continue
        p = m.iloc[0]
        d = dict(kernel=r.kernel, T=int(r["T"]), paired=True)
        for c in ["gflops", "P_run_W", "P_net_W", "P_idle_W", "GFLOPS_per_W_gross", "GFLOPS_per_W_net", "J_per_GFLOP_gross", "J_per_GFLOP_net"]:
            d["e_" + c] = r[c]; d["p_" + c] = p[c]
        d["gflops_ratio_e_over_p"] = r.gflops / p.gflops
        d["gflopsW_gross_ratio_e_over_p"] = r.GFLOPS_per_W_gross / p.GFLOPS_per_W_gross
        d["gflopsW_net_ratio_e_over_p"] = (r.GFLOPS_per_W_net / p.GFLOPS_per_W_net) if (r.P_net_W > 0 and p.P_net_W > 0) else np.nan
        pe.append(d)
    pe = pd.DataFrame(pe)
    pe.to_csv(os.path.join(a.out, "table_p_vs_e.csv"), index=False); outs.append("table_p_vs_e.csv")
    L.append("\nP vs E (double, n=1000):")
    for _, r in pe.iterrows():
        if not r.paired:
            L.append(f"  {r.kernel} T={r['T']}: E-only (no P counterpart): {r.e_gflops:.3f} GFLOPS, GFLOPS/W gross {r.e_GFLOPS_per_W_gross:.3f}")
            continue
        L.append(f"  {r.kernel} T={r['T']}: GFLOPS E {r.e_gflops:.3f} P {r.p_gflops:.3f} | P_run E {r.e_P_run_W:.4f} P {r.p_P_run_W:.4f} W | P_net E {r.e_P_net_W:.4f} P {r.p_P_net_W:.4f} | "
                 f"GFLOPS/W gross E {r.e_GFLOPS_per_W_gross:.3f} P {r.p_GFLOPS_per_W_gross:.3f} (E/P {r.gflopsW_gross_ratio_e_over_p:.2f}) | "
                 f"net E {g(r.e_GFLOPS_per_W_net)} P {g(r.p_GFLOPS_per_W_net)} (E/P {g(r.gflopsW_net_ratio_e_over_p, 2)})")

    # ---- (e) agreement with sweep
    parts = []
    for tag, dname in SWEEP_SRC:
        s = rd(os.path.join(SW, dname, "sweep_summary.csv"))
        s = s[s.build == "default"].copy(); s["src"] = tag; parts.append(s)
    sw = pd.concat(parts, ignore_index=True)
    sw = sw.drop_duplicates(["kernel", "dtype", "n", "T", "qos"], keep="first")  # main first; ext anchors duplicate main keys
    ag = e.merge(sw[["kernel", "dtype", "n", "T", "qos", "median_gflops", "src"]], on=["kernel", "dtype", "n", "T", "qos"], how="left")
    ag["ratio_energy_over_sweep"] = ag.gflops / ag.median_gflops
    ag["flag_gt10pct"] = (ag.ratio_energy_over_sweep - 1).abs() > 0.10
    agt = ag[["config_id", "kernel", "dtype", "n", "T", "qos", "gflops", "median_gflops", "src", "ratio_energy_over_sweep", "flag_gt10pct"]].rename(
        columns={"gflops": "gflops_energy_run", "median_gflops": "gflops_sweep", "src": "sweep_source"})
    agt.to_csv(os.path.join(a.out, "table_sweep_agreement.csv"), index=False); outs.append("table_sweep_agreement.csv")
    m = agt.dropna(subset=["gflops_sweep"])
    L.append(f"\nGFLOPS agreement energy run vs sweep: matched {len(m)} of {len(agt)} configs; ratio min {m.ratio_energy_over_sweep.min():.3f} "
             f"max {m.ratio_energy_over_sweep.max():.3f} median {m.ratio_energy_over_sweep.median():.3f}; flagged (>10%): {int(m.flag_gt10pct.sum())}")
    L.append("  unmatched: " + (", ".join(agt[agt.gflops_sweep.isna()].config_id) or "none"))
    for _, r in m[m.flag_gt10pct].iterrows():
        L.append(f"  FLAG {r.config_id}: energy {r.gflops_energy_run:.3f} vs sweep {r.gflops_sweep:.3f} ({r.sweep_source}) ratio {r.ratio_energy_over_sweep:.3f}")
    for qs in ["p", "e"]:
        mm = m[m.qos == qs]
        L.append(f"  qos {qs}: n={len(mm)} ratio min {mm.ratio_energy_over_sweep.min():.3f} max {mm.ratio_energy_over_sweep.max():.3f}")

    with open(os.path.join(a.out, "summary.txt"), "w") as f:
        f.write("\n".join(L) + "\n"); outs.append("summary.txt")
    print("\n".join(L))

    # ---- LaTeX fragments (AUTO-GENERATED)
    tex = []
    if a.tex_dir:
        hdr = "% AUTO-GENERATED by tiling/analysis/energy_report.py from results/raw/energy_20261214_201616/energy_summary.csv\n"

        def half(d):
            o = [r"\begin{minipage}[t]{0.49\textwidth}\centering\footnotesize", rf"\textit{{{DTN[d]}}}\\[2pt]",
                 r"\begin{tabular}{@{}rrrrrr@{}}", r"\toprule", r"$n$ & $T$ & GFLOPS & $P_{\rm net}$ & J/GF net & J/GF gross\\", r"\midrule"]
            for n in NS:
                s = tp[(tp.dtype == d) & (tp.n == n)].sort_values("T")
                r0 = tb[(tb.dtype == d) & (tb.n == n)].iloc[0]
                for k, (_, r) in enumerate(s.iterrows()):
                    mark_t = int(r["T"]) == r0.T_time_opt; mark_e = int(r["T"]) == r0.T_energy_opt_net
                    mark_t = ("$^{\\dagger\\ddagger}$" if mark_e else "$^{\\dagger}$") if mark_t else ("$^{\\ddagger}$" if mark_e else "")
                    mark_e = ""
                    o.append(f"{n if k == 0 else ''} & {int(r['T'])}{mark_t}{mark_e} & {r.gflops:.2f} & {r.P_net_W:.2f} & {r.J_per_GFLOP_net:.3f} & {r.J_per_GFLOP_gross:.3f} \\\\")
                if n != NS[-1]: o.append(r"\addlinespace")
            o += [r"\bottomrule", r"\end{tabular}", r"\end{minipage}"]
            return "\n".join(o)
        t1 = hdr + "\\begin{tabular}{@{}c@{}}\n" if False else hdr + half("d") + "\\hfill\n" + half("f") + "\n"
        with open(os.path.join(a.tex_dir, "p2f_tab_energy.tex"), "w") as f:
            f.write(t1)
        tex.append("p2f_tab_energy.tex")
        o = [hdr + r"\begin{tabular}{@{}lr|rr|rr|rr|rr@{}}", r"\toprule",
             r" & & \multicolumn{2}{c|}{ikj} & \multicolumn{2}{c|}{tiled ($T^\dagger$)} & \multicolumn{2}{c|}{NEON} & \multicolumn{2}{c}{Accelerate}\\",
             r"prec. & $n$ & net & gross & net & gross & net & gross & net & gross\\", r"\midrule"]
        for d in ["d", "f"]:
            for n in NS:
                cells = []
                for k in ["ikj", "tiled_time_opt", "neon", "accel"]:
                    r = kc[(kc.dtype == d) & (kc.n == n) & (kc.kernel == k)].iloc[0]
                    cells += [f"{r.J_per_GFLOP_net:.4f}" if k == "accel" or r.J_per_GFLOP_net < 0.01 else f"{r.J_per_GFLOP_net:.3f}",
                              f"{r.J_per_GFLOP_gross:.4f}" if r.J_per_GFLOP_gross < 0.01 else f"{r.J_per_GFLOP_gross:.3f}"]
                o.append(f"{DTN[d]} & {n} & " + " & ".join(cells) + r" \\")
        o += [r"\bottomrule", r"\end{tabular}"]
        with open(os.path.join(a.tex_dir, "p2f_tab_energy_kern.tex"), "w") as f:
            f.write("\n".join(o) + "\n")
        tex.append("p2f_tab_energy_kern.tex")
        o = [hdr + r"\begin{tabular}{@{}lr|rr|rr|rr@{}}", r"\toprule",
             r" & & \multicolumn{2}{c|}{GFLOPS} & \multicolumn{2}{c|}{$P_{\rm run}$ (W)} & \multicolumn{2}{c}{GFLOPS/W gross}\\",
             r"kernel & $T$ & E & P & E & P & E & P\\", r"\midrule"]
        for _, r in pe[pe.paired].iterrows():
            o.append(f"{r.kernel} & {r['T'] if r['T'] else '--'} & {r.e_gflops:.2f} & {r.p_gflops:.2f} & {r.e_P_run_W:.2f} & {r.p_P_run_W:.2f} & "
                     f"{r.e_GFLOPS_per_W_gross:.2f} & {r.p_GFLOPS_per_W_gross:.2f} \\\\")
        o += [r"\bottomrule", r"\end{tabular}"]
        # Superseded P-vs-E table: NOT written into the report. The report's p2f_tab_energy_pe.tex is
        # produced by energy_ecore_rerun.py; this old version goes to the analysis output dir only.
        with open(os.path.join(a.out, "p2f_tab_energy_pe_superseded.tex"), "w") as f:
            f.write("\n".join(o) + "\n")
        sources.update({})
    for nme in outs:
        sidecar(a.out, nme)
    print("wrote:", ", ".join(outs), "| tex:", ", ".join(tex))


if __name__ == "__main__":
    main()
