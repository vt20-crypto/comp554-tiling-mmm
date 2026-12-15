#!/usr/bin/env python3
"""E-core energy re-run analysis: repeats, fixed reliability decision rule, and a core-residency diagnostic.

Usage: analysis/energy_ecore_rerun.py [RERUN_DIR] [--orig-dir DIR] [--out DIR] [--tex-dir ../report/sections]

Inputs (each read once as bytes, sha256 recorded in every output's .src.json sidecar):
  RERUN_DIR/energy_summary.csv (+ markers.csv, powermetrics.plist.gz)   results/raw/energy_ecore_rerun_20261215_001636 (15 configs = 5 qe x 3)
  ORIG_DIR/energy_summary.csv  (+ markers.csv, powermetrics.plist.gz)   results/raw/energy_20261214_201616 (56 configs, 5 qe)
  results/raw/ecore_gemm_20261214_181951/sweep_summary.csv              main E-core sweep (the reference for criterion c)

DECISION RULE (fixed by the task statement BEFORE the re-run numbers were examined; not tuned afterwards).
Per E-core config (kernel, T; double, n=1000) take the 3 re-run values (and, as a second variant, the original run as a 4th).
RELIABLE iff all of
  (a) CV of GFLOPS across repeats <= 5%
  (b) CV of gross GFLOPS/W (= gflops / P_run_W, per run) across repeats <= 5%
  (c) median GFLOPS within +-10% of the main sweep's E-core GFLOPS for the same config (ratio in [0.90, 1.10]).
Otherwise UNRELIABLE, naming the failing criteria.  CV = sample standard deviation (ddof=1) / mean.
Implementation choice made when writing this script (after the GFLOPS column of the re-run summary had been printed, so disclosed):
the FINAL verdict requires both variants (3 re-runs; 3 re-runs + original) to pass; it is the stricter of the two.  Both variants are
always reported.  This only can turn a RELIABLE into an UNRELIABLE, never the reverse.

RESIDENCY DIAGNOSTIC.  The powermetrics cpu_power plist samples carry processor.clusters[] with name ('E-Cluster', 'P0-Cluster',
'P1-Cluster'), freq_hz, idle_ratio, down_ratio, dvfm_states[] (freq MHz, used_ns, used_ratio) and per-cpu entries with the same fields.
There is NO per-cluster power field (verified: keys printed in summary.txt).  A cpu's ACTIVE fraction = sum of its dvfm_states used_ratio
(checked against 1 - idle_ratio - down_ratio).  Per window (same marker windows and 0.5 s trim as energy_analyze.py; time-weighted by
elapsed_ns): active core-equivalents per cluster = sum over its cpus of the mean active fraction; active-weighted frequency;
and run-minus-idle (same config), which removes the idle-window background.  This measures how busy each cluster was, for the whole
system (bench, powermetrics, gzip, everything else); it cannot attribute activity to a process.
Nothing here is estimated: every number is a column of an input file or arithmetic on such columns.
"""
import argparse, datetime, hashlib, io, itertools, json, os, plistlib, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
TILING = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import energy_analyze as A

RAW = os.path.join(TILING, "results", "raw")
SWEEP_ECORE = os.path.join(RAW, "ecore_gemm_20261214_181951", "sweep_summary.csv")
sources = {}
KEYS = ["kernel", "dtype", "n", "T", "qos"]
CV_MAX = 0.05
BAND = 0.10
NCPU = 14


def rb(path):
    with open(path, "rb") as f:
        b = f.read()
    sources[os.path.relpath(path, TILING)] = hashlib.sha256(b).hexdigest()
    return b


def rd(path, **kw):
    return pd.read_csv(io.BytesIO(rb(path)), **kw)


def hash_only(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(1 << 22), b""):
            h.update(ch)
    sources[os.path.relpath(path, TILING)] = h.hexdigest()


def sidecar(outdir, name):
    with open(os.path.join(outdir, name + ".src.json"), "w") as f:
        json.dump(dict(output=name, generated=datetime.datetime.now().isoformat(timespec="seconds"), sources=sources), f, indent=1)


def cv(x):
    x = np.asarray(x, float)
    return float(np.std(x, ddof=1) / np.mean(x)) if len(x) > 1 else float("nan")


# ------------------------------------------------------------------ residency extraction
def read_samples(rundir):
    """Parse powermetrics plist(.gz): returns (samples as in energy_analyze.parse_samples, extra per-sample cpu arrays, key info)."""
    pmf = os.path.join(rundir, "powermetrics.plist")
    if not os.path.exists(pmf):
        pmf += ".gz"
    hash_only(pmf)
    extra, info = [], {}

    def gen():
        for raw in A.iter_plists(pmf):
            try:
                d = plistlib.loads(raw)
            except Exception:
                continue          # same skip rule as A.parse_samples, keeps the two lists aligned
            proc = d.get("processor", {})
            if not info:
                info["top_keys"] = sorted(d)
                info["processor_keys"] = sorted(proc)
                info["cluster_keys"] = sorted(proc["clusters"][0])
                info["cpu_keys"] = sorted(proc["clusters"][0]["cpus"][0])
                info["dvfm_keys"] = sorted(proc["clusters"][0]["cpus"][0]["dvfm_states"][0])
                info["clusters"] = [(c["name"], [q["cpu"] for q in c["cpus"]]) for c in proc["clusters"]]
            act = np.full(NCPU, np.nan); fq = np.full(NCPU, np.nan); chk = 0.0
            cl_idle, cl_down = {}, {}
            for c in proc["clusters"]:
                cl_idle[c["name"]] = c.get("idle_ratio"); cl_down[c["name"]] = c.get("down_ratio")
                for q in c["cpus"]:
                    u = sum(s["used_ratio"] for s in q["dvfm_states"])
                    act[q["cpu"]] = u
                    fq[q["cpu"]] = sum(s["freq"] * s["used_ratio"] for s in q["dvfm_states"])   # MHz * ratio
                    chk = max(chk, abs(u - (1 - q["idle_ratio"] - q["down_ratio"])))
            extra.append(dict(act=act, fq=fq, chk=chk, cl_idle=cl_idle, cl_down=cl_down))
            yield raw
    samples = A.parse_samples(gen(), "end", None)
    assert len(samples) == len(extra), (len(samples), len(extra))
    return samples, extra, info


def window_res(samples, extra, t0, t1, trim, clusters):
    lo, hi = t0 + trim, t1 - trim
    idx = [i for i, s in enumerate(samples) if s["start"] >= lo and s["end"] <= hi and s["el"] > 0]
    if not idx:
        return None
    el = np.array([samples[i]["el"] for i in idx])
    act = np.array([extra[i]["act"] for i in idx])           # (n, 14)
    fq = np.array([extra[i]["fq"] for i in idx])
    w = el / el.sum()
    per_cpu = (act * w[:, None]).sum(0)
    out = dict(nsamp=len(idx), max_act_vs_idle_check=max(extra[i]["chk"] for i in idx))
    cpu_of = {name: cpus for name, cpus in clusters}
    top = act.argmax(1)
    # busiest cpu per sample, only counted when it is >= 0.5 active in that sample
    busy = act.max(1) >= 0.5
    for name, cpus in clusters:
        key = {"E-Cluster": "E", "P0-Cluster": "P0", "P1-Cluster": "P1"}[name]
        a = act[:, cpus]; f = fq[:, cpus]
        out[key + "_coreeq"] = float((a.sum(1) * w).sum())
        den = float((a * w[:, None]).sum())
        out[key + "_freq_MHz"] = float((f * w[:, None]).sum() / den) if den > 1e-9 else float("nan")
        out[key + "_top_share"] = float(((np.isin(top, cpus)) & busy).sum() / max(busy.sum(), 1))
        out[key + "_cl_idle"] = float(np.nansum([extra[i]["cl_idle"].get(name, np.nan) * samples[i]["el"] for i in idx]) / el.sum())
    out["busy_samples_frac"] = float(busy.mean())
    sel = top[busy]
    out["top_cpu_changes"] = int((sel[1:] != sel[:-1]).sum()) if len(sel) > 1 else 0
    out["top_cpu_mode"] = int(np.bincount(sel).argmax()) if len(sel) else -1
    for k in range(NCPU):
        out[f"cpu{k}_act"] = float(per_cpu[k])
    return out


def residency_table(tag, rundir, cfg_ids, trim=0.5):
    samples, extra, info = read_samples(rundir)
    marks = pd.read_csv(io.BytesIO(rb(os.path.join(rundir, "markers.csv"))))
    rows = []
    for cid in cfg_ids:
        m = marks[marks.config_id == cid]
        rec = {}
        for ph in ["idle", "run"]:
            r = m[m.phase == ph].iloc[0]
            res = window_res(samples, extra, r.t_start_ns / 1e9, r.t_end_ns / 1e9, trim, info["clusters"])
            rec[ph] = res
            rows.append(dict(source=tag, config_id=cid, kernel=r.kernel, dtype=r.dtype, n=int(r.n), T=int(r["T"]), qos=r.qos, phase=ph, **res))
    return pd.DataFrame(rows), info, len(samples)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rerun", nargs="?", default=os.path.join(RAW, "energy_ecore_rerun_20261215_001636"))
    ap.add_argument("--orig-dir", default=os.path.join(RAW, "energy_20261214_201616"))
    ap.add_argument("--out", default=os.path.join(HERE, "out", "energy_ecore_rerun_20261215"))
    ap.add_argument("--tex-dir", default=os.path.join(os.path.dirname(TILING), "report", "sections"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    outs, L = [], []

    rr = rd(os.path.join(a.rerun, "energy_summary.csv"), comment="#")
    oo = rd(os.path.join(a.orig_dir, "energy_summary.csv"), comment="#")
    sw = rd(SWEEP_ECORE)
    sw = sw[sw.build == "default"]
    oe = oo[oo.qos == "e"].copy()
    rr["gflops_per_W_gross"] = rr.gflops / rr.P_run_W
    oe["gflops_per_W_gross"] = oe.gflops / oe.P_run_W
    L.append(f"re-run: {len(rr)} configs; check_pass PASS: {int((rr.check_pass == 'PASS').sum())}; run_rc != 0: {int((rr.run_rc != 0).sum())}; "
             f"low_samples flagged: {int(rr.low_samples.sum())}; timed_frac {rr.timed_frac.min():.3f} .. {rr.timed_frac.max():.3f}; "
             f"n_idle {rr.n_idle.min()}..{rr.n_idle.max()}, n_run {rr.n_run.min()}..{rr.n_run.max()}")
    L.append(f"original qe rows: {len(oe)}")

    allrows = pd.concat([rr.assign(source="rerun"), oe.assign(source="orig")], ignore_index=True)
    cols = ["source", "config_id", "kernel", "dtype", "n", "T", "qos", "gflops", "check_pass", "timed_frac", "n_idle", "n_run", "low_samples",
            "P_idle_W", "P_run_W", "P_net_W", "GFLOPS_per_W_gross", "J_per_GFLOP_gross"]
    allrows.sort_values(["kernel", "T", "source", "config_id"])[cols].to_csv(os.path.join(a.out, "table_rerun_all.csv"), index=False)
    outs.append("table_rerun_all.csv")

    # ---- per-config stats + decision rule
    rows = []
    for (k, T), g in rr.groupby(["kernel", "T"], sort=False):
        o = oe[(oe.kernel == k) & (oe["T"] == T)]
        assert len(o) == 1, (k, T)
        s = sw[(sw.kernel == k) & (sw.dtype == "d") & (sw.n == 1000) & (sw["T"] == T) & (sw.qos == "e")]
        assert len(s) == 1, (k, T, len(s))
        sg = float(s.median_gflops.iloc[0])
        d = dict(kernel=k, T=int(T), n_rerun=len(g), sweep_gflops=sg, orig_gflops=float(o.gflops.iloc[0]))
        for tag, df in [("r", g), ("r4", pd.concat([g, o]))]:
            for nm, col in [("gflops", "gflops"), ("P_idle_W", "P_idle_W"), ("P_run_W", "P_run_W"), ("gflopsW", "gflops_per_W_gross"),
                            ("JperGF", "J_per_GFLOP_gross")]:
                v = df[col].astype(float).values
                d[f"{tag}_{nm}_n"] = len(v); d[f"{tag}_{nm}_median"] = float(np.median(v)); d[f"{tag}_{nm}_min"] = float(v.min())
                d[f"{tag}_{nm}_max"] = float(v.max()); d[f"{tag}_{nm}_cv"] = cv(v)
            d[f"{tag}_sweep_ratio"] = d[f"{tag}_gflops_median"] / sg
            fails = []
            if not d[f"{tag}_gflops_cv"] <= CV_MAX: fails.append("a")
            if not d[f"{tag}_gflopsW_cv"] <= CV_MAX: fails.append("b")
            if not abs(d[f"{tag}_sweep_ratio"] - 1) <= BAND: fails.append("c")
            d[f"{tag}_fail"] = "".join(fails)
            d[f"{tag}_verdict"] = "RELIABLE" if not fails else "UNRELIABLE"
        d["final_fail"] = "".join(sorted(set(d["r_fail"]) | set(d["r4_fail"])))
        d["final_verdict"] = "RELIABLE" if (d["r_verdict"] == "RELIABLE" and d["r4_verdict"] == "RELIABLE") else "UNRELIABLE"
        d["rerun_gflops_values"] = " ".join(f"{x:.4f}" for x in g.gflops)
        d["rerun_gflopsW_values"] = " ".join(f"{x:.4f}" for x in g.gflops_per_W_gross)
        d["rerun_Pidle_values"] = " ".join(f"{x:.4f}" for x in g.P_idle_W)
        d["rerun_Prun_values"] = " ".join(f"{x:.4f}" for x in g.P_run_W)
        d["rerun_Pnet_values"] = " ".join(f"{x:.4f}" for x in g.P_net_W)
        d["orig_gflopsW"] = float(o.gflops_per_W_gross.iloc[0]); d["orig_P_run_W"] = float(o.P_run_W.iloc[0]); d["orig_P_idle_W"] = float(o.P_idle_W.iloc[0])
        d["orig_ratio_to_sweep"] = d["orig_gflops"] / sg
        rows.append(d)
    rel = pd.DataFrame(rows)
    order = {"tiled": 0, "ikj": 1, "neon": 2}
    rel = rel.sort_values(["kernel", "T"], key=lambda c: c.map(order) if c.name == "kernel" else c).reset_index(drop=True)
    rel.to_csv(os.path.join(a.out, "table_reliability.csv"), index=False); outs.append("table_reliability.csv")
    L.append("\nPer-config stats (3 re-runs; value lists in table_reliability.csv).  CV = sample std / mean.")
    for _, r in rel.iterrows():
        L.append(f"  {r.kernel} T={r['T']}: GFLOPS [{r.rerun_gflops_values}] med {r.r_gflops_median:.4f} min {r.r_gflops_min:.4f} max {r.r_gflops_max:.4f} "
                 f"CV {100*r.r_gflops_cv:.2f}% | sweep {r.sweep_gflops:.4f} ratio {r.r_sweep_ratio:.3f} (orig {r.orig_gflops:.4f}, ratio {r.orig_ratio_to_sweep:.3f})")
        L.append(f"      P_idle [{r.rerun_Pidle_values}] CV {100*r.r_P_idle_W_cv:.0f}% | P_run [{r.rerun_Prun_values}] CV {100*r.r_P_run_W_cv:.0f}% | "
                 f"P_net [{r.rerun_Pnet_values}]")
        L.append(f"      gross GFLOPS/W [{r.rerun_gflopsW_values}] med {r.r_gflopsW_median:.3f} CV {100*r.r_gflopsW_cv:.1f}% | "
                 f"J/GFLOP gross med {r.r_JperGF_median:.4f} CV {100*r.r_JperGF_cv:.1f}% | orig gross GFLOPS/W {r.orig_gflopsW:.3f}")
        L.append(f"      with original (n=4): GFLOPS CV {100*r.r4_gflops_cv:.2f}%, GFLOPS/W CV {100*r.r4_gflopsW_cv:.1f}%, median ratio {r.r4_sweep_ratio:.3f}, "
                 f"verdict {r.r4_verdict} fail[{r.r4_fail}]")
        L.append(f"      VERDICT (3 re-runs) {r.r_verdict} fail[{r.r_fail}]; FINAL (both variants) {r.final_verdict} fail[{r.final_fail}]")
    L.append(f"\nFINAL: {int((rel.final_verdict=='RELIABLE').sum())} RELIABLE, {int((rel.final_verdict=='UNRELIABLE').sum())} UNRELIABLE of {len(rel)}")

    # ---- residency diagnostic
    ids_re = list(rr.config_id)
    ids_or_e = list(oe.config_id)
    ctl = oo[(oo.qos == "p") & (oo.dtype == "d") & (oo.n == 1000) & (((oo.kernel == "tiled") & (oo["T"] == 40)) | (oo.kernel == "ikj") | (oo.kernel == "neon"))]
    ids_or_p = list(ctl.config_id)
    t1, info, n1 = residency_table("rerun", a.rerun, ids_re)
    t2, info2, n2 = residency_table("orig", a.orig_dir, ids_or_e + ids_or_p)
    res = pd.concat([t1, t2], ignore_index=True)
    res.to_csv(os.path.join(a.out, "table_residency.csv"), index=False); outs.append("table_residency.csv")
    L.append(f"\nRESIDENCY: re-run {n1} samples, original {n2} samples.")
    L.append(f"plist top-level keys: {info['top_keys']}")
    L.append(f"processor keys: {info['processor_keys']}")
    L.append(f"cluster keys: {info['cluster_keys']}")
    L.append(f"cpu keys: {info['cpu_keys']}; dvfm_states keys: {info['dvfm_keys']}")
    L.append(f"clusters -> cpu ids: {info['clusters']}")
    L.append(f"per-cluster power field present: {any('power' in k or 'energy' in k for k in info['cluster_keys'])}")
    L.append(f"max |active(sum used_ratio) - (1 - idle_ratio - down_ratio)| over all windows used: {res.max_act_vs_idle_check.max():.2e}")
    net = []
    for (src, cid), g in res.groupby(["source", "config_id"], sort=False):
        i = g[g.phase == "idle"].iloc[0]; r = g[g.phase == "run"].iloc[0]
        d = dict(source=src, config_id=cid, kernel=r.kernel, T=r["T"], qos=r.qos, n_run=r.nsamp, n_idle=i.nsamp)
        for c in ["E", "P0", "P1"]:
            d[f"{c}_idle_coreeq"] = i[c + "_coreeq"]; d[f"{c}_run_coreeq"] = r[c + "_coreeq"]; d[f"{c}_net_coreeq"] = r[c + "_coreeq"] - i[c + "_coreeq"]
            d[f"{c}_run_freq_MHz"] = r[c + "_freq_MHz"]; d[f"{c}_run_top_share"] = r[c + "_top_share"]
        d["P_net_coreeq"] = d["P0_net_coreeq"] + d["P1_net_coreeq"]
        d["largest_net_cluster"] = max(["E", "P0", "P1"], key=lambda c: d[f"{c}_net_coreeq"])
        d["top_cpu_mode_run"] = r.top_cpu_mode; d["top_cpu_changes_run"] = r.top_cpu_changes; d["busy_samples_frac_run"] = r.busy_samples_frac
        net.append(d)
    net = pd.DataFrame(net)
    gf = {("rerun", c): g for c, g in zip(rr.config_id, rr.gflops)}
    gf.update({("orig", c): g for c, g in zip(oo.config_id, oo.gflops)})
    net["gflops"] = [gf[(s, c)] for s, c in zip(net.source, net.config_id)]
    net.to_csv(os.path.join(a.out, "table_residency_net.csv"), index=False); outs.append("table_residency_net.csv")
    L.append("Active core-equivalents (sum over cluster cpus of mean active fraction), run window; net = run - idle of same config;")
    L.append("freq = active-weighted mean freq (MHz) in the run window; top = share of busy samples (some cpu >=50% active) whose busiest cpu is in that cluster.")
    for _, r in net.iterrows():
        L.append(f"  [{r.source}] {r.config_id} ({r.qos}) {r.gflops:.3f} GFLOPS: run coreeq E {r.E_run_coreeq:.3f} P0 {r.P0_run_coreeq:.3f} P1 {r.P1_run_coreeq:.3f} | "
                 f"net E {r.E_net_coreeq:+.3f} P0 {r.P0_net_coreeq:+.3f} P1 {r.P1_net_coreeq:+.3f} | idle E {r.E_idle_coreeq:.3f} P0 {r.P0_idle_coreeq:.3f} P1 {r.P1_idle_coreeq:.3f} | "
                 f"freq E {r.E_run_freq_MHz:.0f} P0 {r.P0_run_freq_MHz:.0f} P1 {r.P1_run_freq_MHz:.0f} MHz | "
                 f"top E {r.E_run_top_share:.2f} P0 {r.P0_run_top_share:.2f} P1 {r.P1_run_top_share:.2f} | busiest cpu mode {r.top_cpu_mode_run}, changes {r.top_cpu_changes_run}")
    qe = net[net.qos == "e"]
    qp = net[net.qos == "p"]
    L.append(f"\nqe windows: {len(qe)}; largest net cluster = E in {int((qe.largest_net_cluster=='E').sum())}, P0/P1 in {int((qe.largest_net_cluster!='E').sum())}")
    L.append(f"qe net E coreeq {qe.E_net_coreeq.min():+.3f} .. {qe.E_net_coreeq.max():+.3f}; net P (P0+P1) coreeq {qe.P_net_coreeq.min():+.3f} .. {qe.P_net_coreeq.max():+.3f}")
    L.append(f"qp control windows: {len(qp)}; net E coreeq {qp.E_net_coreeq.min():+.3f} .. {qp.E_net_coreeq.max():+.3f}; net P coreeq {qp.P_net_coreeq.min():+.3f} .. {qp.P_net_coreeq.max():+.3f}")

    # relation of GFLOPS to E-cluster frequency in the re-run (data only, no causal claim)
    rq = net[(net.source == "rerun")].copy()
    rq = rq.merge(rr[["config_id", "kernel", "T"]].rename(columns={"kernel": "k2", "T": "T2"}), on="config_id")
    rq.to_csv(os.path.join(a.out, "table_residency_net_rerun.csv"), index=False); outs.append("table_residency_net_rerun.csv")
    for k, g in rq.groupby(["kernel", "T"], sort=False):
        L.append(f"  re-run {k}: GFLOPS " + ", ".join(f"{x:.3f}" for x in g.gflops) + " | E run freq MHz " + ", ".join(f"{x:.0f}" for x in g.E_run_freq_MHz)
                 + " | E net coreeq " + ", ".join(f"{x:+.3f}" for x in g.E_net_coreeq) + " | P net coreeq " + ", ".join(f"{x:+.3f}" for x in g.P_net_coreeq))

    med = rq.groupby(["kernel", "T"])["gflops"].transform("median")
    rq["g_norm"] = rq.gflops / med
    L.append("Re-run windows (n=%d): Spearman rho of GFLOPS/(config median GFLOPS) with: E run freq %.3f; E idle-window coreeq %.3f; E run coreeq %.3f; E net coreeq %.3f "
             "(descriptive only, n=15, no significance claimed)" % (len(rq), rq.g_norm.corr(rq.E_run_freq_MHz, method="spearman"), rq.g_norm.corr(rq.E_idle_coreeq, method="spearman"),
                                                                    rq.g_norm.corr(rq.E_run_coreeq, method="spearman"), rq.g_norm.corr(rq.E_net_coreeq, method="spearman")))
    with open(os.path.join(a.out, "summary.txt"), "w") as f:
        f.write("\n".join(L) + "\n")
    outs.append("summary.txt")
    print("\n".join(L))

    # ---- LaTeX fragment (AUTO-GENERATED)
    if a.tex_dir:
        hdr = ("% AUTO-GENERATED by tiling/analysis/energy_ecore_rerun.py from results/raw/energy_ecore_rerun_20261215_001636/energy_summary.csv,\n"
               "% results/raw/energy_20261214_201616/energy_summary.csv and results/raw/ecore_gemm_20261214_181951/sweep_summary.csv\n")
        o = [hdr + r"\footnotesize\setlength{\tabcolsep}{2.5pt}\begin{tabular}{@{}lr|rrr|rr|ll@{}}", r"\toprule",
             r"kernel & $T$ & GFLOPS & CV\% & ratio & GF/W & CV\% & fail & +orig.\\", r"\midrule"]
        for _, r in rel.iterrows():
            fm = lambda vd, fl: "ok" if not fl else ",".join(fl)
            o.append(f"{r.kernel} & {r['T'] if r['T'] else '--'} & {r.r_gflops_median:.2f} & {100*r.r_gflops_cv:.1f} & {r.r_sweep_ratio:.2f} & "
                     f"{r.r_gflopsW_median:.1f} & {100*r.r_gflopsW_cv:.0f} & {fm(r.r_verdict, r.r_fail)} & {fm(r.r4_verdict, r.r4_fail)} \\\\")
        o += [r"\bottomrule", r"\end{tabular}"]
        with open(os.path.join(a.tex_dir, "p2f_tab_energy_pe.tex"), "w") as f:
            f.write("\n".join(o) + "\n")
        print("tex: p2f_tab_energy_pe.tex")
    for nme in outs:
        sidecar(a.out, nme)
    print("wrote:", ", ".join(outs))


if __name__ == "__main__":
    main()
