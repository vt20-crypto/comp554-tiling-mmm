#!/usr/bin/env python3
"""Sweep analysis: sweep dir -> tables, figures, summary.txt under analysis/out/<sweepname>/.

Usage: analyze_sweep.py SWEEP_DIR [--out-root DIR] [--preds model/predictions_frozen_v1.csv]

Inputs read (each read ONCE as bytes, hashed, then parsed from those bytes, so the recorded sha256 is
exactly what was analysed even if the sweep is still appending): SWEEP_DIR/sweep_summary.csv,
SWEEP_DIR/skipped.csv, SWEEP_DIR/sweep.log, model/sweep_grid.json, the frozen predictions CSV.
Nothing in SWEEP_DIR or the predictions file is modified. Every output file X gets a sidecar X.src.json
(source paths + sha256 + status stamp). If the sweep is not finished (last non-empty line of sweep.log does
not start with 'DONE:' or any planned config is missing) outputs are stamped PARTIAL (banner in figures,
STATUS.txt, 'partial' in summary.txt) and are for pipeline testing only.

Definitions (all stated again in summary.txt):
  GFLOPS = 2 n^3 / median_ns (median over reps); error bars = [2n^3/q3_ns, 2n^3/q1_ns] (IQR of the reps).
  ns per inner iteration = median_ns / n^3.
  Tie set (differs from summarize.py): every T != best whose median_ns <= q3_ns of the best config, i.e. whose
  median lies inside the best config's [q1, q3] band (best has the minimal median, so only the upper edge matters).
  Gap = (GFLOPS(best T) - GFLOPS(T_used)) / GFLOPS(best T), T_used = measured grid T nearest the predicted T.
"""
import argparse, hashlib, io, json, os, sys, math, datetime
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dv_style as S

HERE = os.path.dirname(os.path.abspath(__file__))
TILING = os.path.dirname(HERE)
ORDERS = ["ijk", "ikj", "jik", "jki", "kij", "kji"]
KEY = ["build", "kernel", "dtype", "n", "T"]
ELEM = {"d": 8, "f": 4}
DT = ["d", "f"]
DTNAME = {"d": "double", "f": "float"}
L2 = 16 * 1024 * 1024


def read_src(path, sources):
    with open(path, "rb") as f:
        b = f.read()
    sha = hashlib.sha256(b).hexdigest()
    sources[path] = sha
    return b, sha


class Out:
    def __init__(self, outdir, sources, status, banner):
        self.dir, self.sources, self.status, self.banner = outdir, sources, status, banner
        self.files = []
        os.makedirs(outdir, exist_ok=True)

    def sidecar(self, name, used):
        meta = dict(output=name, status=self.status, generated=datetime.datetime.now().isoformat(timespec="seconds"),
                    sources={p: self.sources[p] for p in used})
        with open(os.path.join(self.dir, name + ".src.json"), "w") as f:
            json.dump(meta, f, indent=1)
        self.files.append(name)

    def csv(self, name, df, used):
        df.to_csv(os.path.join(self.dir, name), index=False)
        self.sidecar(name, used)

    def text(self, name, txt, used):
        with open(os.path.join(self.dir, name), "w") as f:
            f.write(txt)
        self.sidecar(name, used)

    def fig(self, name, fig, used):
        short = " ".join(f"{os.path.basename(p)}:{self.sources[p][:10]}" for p in used)
        S.stamp(fig, f"{name} | src {short} | {self.status}", self.banner)
        fig.savefig(os.path.join(self.dir, name), dpi=130)
        plt.close(fig)
        self.sidecar(name, used)


def planned_configs(grid):
    cfg = []
    for d in grid["dtypes"]:
        for n in grid["n"]:
            for T in grid["T"]:
                if T <= n:
                    cfg.append(("default", "tiled", d, n, T))
            cfg.append(("default", "accel", d, n, 0))
            for k in ("ijk", "ikj"):
                cfg.append(("default", k, d, n, 0))
            for k in ORDERS:
                cfg.append(("novec", k, d, n, 0))
    return cfg


def gf(n, ns):
    return 2.0 * n ** 3 / ns


def pick(df, **kw):
    m = np.ones(len(df), bool)
    for k, v in kw.items():
        m &= (df[k] == v).values
    return df[m]


def cite(r):
    return f"sweep_summary.csv[build={r['build']},kernel={r['kernel']},dtype={r['dtype']},n={int(r['n'])},T={int(r['T'])}]"


def fmt(x, p=3):
    return "NA" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{p}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sweep_dir")
    ap.add_argument("--out-root", default=os.path.join(HERE, "out"))
    ap.add_argument("--preds", default=os.path.join(TILING, "model", "predictions_frozen_v1.csv"))
    a = ap.parse_args()
    sd = a.sweep_dir.rstrip("/")
    sname = os.path.basename(sd)
    rel = lambda p: os.path.relpath(p, TILING) if os.path.abspath(p).startswith(TILING) else p
    sources = {}
    p_sum, p_skip, p_log = (os.path.join(sd, x) for x in ("sweep_summary.csv", "skipped.csv", "sweep.log"))
    p_grid = os.path.join(TILING, "model", "sweep_grid.json")
    b_sum, _ = read_src(p_sum, sources)
    b_skip, _ = read_src(p_skip, sources)
    b_log, _ = read_src(p_log, sources)
    b_grid, _ = read_src(p_grid, sources)
    b_pred, _ = read_src(a.preds, sources)
    sources = {rel(k): v for k, v in sources.items()}
    P_SUM, P_SKIP, P_LOG, P_GRID, P_PRED = rel(p_sum), rel(p_skip), rel(p_log), rel(p_grid), rel(a.preds)

    df = pd.read_csv(io.BytesIO(b_sum))
    skipped = pd.read_csv(io.BytesIO(b_skip))
    grid = json.loads(b_grid)
    pred = pd.read_csv(io.BytesIO(b_pred))
    loglines = [l for l in b_log.decode(errors="replace").splitlines() if l.strip()]
    last_line = loglines[-1] if loglines else ""

    df["gflops"] = gf(df.n, df.median_ns)
    df["gf_lo"] = gf(df.n, df.q3_ns)
    df["gf_hi"] = gf(df.n, df.q1_ns)
    df["ns_per_iter"] = df.median_ns / df.n.astype(float) ** 3
    df["iqr_frac"] = df.iqr_ns / df.median_ns

    # ---- completeness -------------------------------------------------------------------------------
    plan = planned_configs(grid)
    skip_set = {tuple(r) for r in skipped[KEY].itertuples(index=False, name=None)}
    planned = [c for c in plan if c not in skip_set]
    done = {tuple(r) for r in df[KEY].itertuples(index=False, name=None)}
    missing = sorted(c for c in planned if c not in done)
    extra = sorted(c for c in done if c not in set(planned))
    dups = df[df.duplicated(KEY, keep=False)]
    complete = last_line.startswith("DONE:") and not missing
    status = "COMPLETE" if complete else "PARTIAL"
    banner = None if complete else (f"PARTIAL - PIPELINE TEST ONLY ({len(planned) - len(missing)}/{len(planned)} planned configs; "
                                    f"sweep.log last line: {last_line[:60]!r})")
    O = Out(os.path.join(a.out_root, sname), sources, status, banner)
    S.apply()
    stamp_txt = f"STATUS: {status}\nsweep dir: {sd}\nplanned configs (grid minus skipped.csv): {len(planned)}; done: {len(done)}; missing: {len(missing)}; extra (not planned): {len(extra)}\nsweep.log last non-empty line: {last_line}\n"
    if not complete:
        stamp_txt += "PARTIAL: these outputs are for pipeline testing only; do not cite.\n"
    O.text("STATUS.txt", stamp_txt, [P_SUM, P_SKIP, P_LOG, P_GRID])
    miss_df = pd.DataFrame(missing, columns=KEY)
    O.csv("missing_configs.csv", miss_df, [P_SUM, P_SKIP, P_GRID])

    # ---- 1. loop orders NOVEC -----------------------------------------------------------------------
    nov = df[(df.build == "novec") & df.kernel.isin(ORDERS)]
    ns_all = sorted(df.n.unique())
    fig, ax = plt.subplots(2, 2, figsize=(11, 7.5), sharex=True)
    for j, d in enumerate(DT):
        for k in ORDERS:
            s = pick(nov, kernel=k, dtype=d).sort_values("n")
            if s.empty:
                continue
            st = S.ORDER_STYLE[k]
            ax[0, j].errorbar(s.n, s.gflops, yerr=[s.gflops - s.gf_lo, s.gf_hi - s.gflops], label=k, capsize=2, **st)
            ax[1, j].plot(s.n, s.ns_per_iter, label=k, **st)
        ax[0, j].set_title(f"NOVEC loop orders, {DTNAME[d]}: median GFLOPS (IQR bars)")
        ax[1, j].set_title(f"{DTNAME[d]}: ns per inner iteration = time/n^3")
        ax[0, j].set_ylabel("GFLOPS"); ax[1, j].set_ylabel("ns / iteration"); ax[1, j].set_xlabel("n")
        for r in (0, 1):
            ax[r, j].set_xscale("log", base=2); ax[r, j].legend(ncol=3)
        ax[1, j].set_yscale("log")
    O.fig("fig1_loop_orders_novec.png", fig, [P_SUM])

    rows = []
    for d in DT:
        have = {n for n in nov[nov.dtype == d].n.unique() if len(pick(nov[nov.dtype == d], n=n)) == 6}
        if not have:
            continue
        nc = max(have)
        best = pick(nov, dtype=d, n=nc).gflops.max()
        for k in ORDERS:
            r = pick(nov, dtype=d, n=nc, kernel=k).iloc[0]
            rows.append(dict(dtype=d, n_largest_common=nc, order=k, median_gflops=r.gflops, ns_per_iter=r.ns_per_iter,
                             iqr_pct=100 * r.iqr_frac, rel_to_best=r.gflops / best, src=cite(r)))
    t1 = pd.DataFrame(rows)
    O.csv("table1_novec_largest_common_n.csv", t1, [P_SUM])

    # ---- 2. default (vectorized) vs NOVEC ikj / ijk --------------------------------------------------
    rows = []
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), sharex=True)
    for j, d in enumerate(DT):
        for k in ("ikj", "ijk"):
            sd_ = pick(df, build="default", kernel=k, dtype=d).set_index("n")
            sn_ = pick(df, build="novec", kernel=k, dtype=d).set_index("n")
            st = S.ORDER_STYLE[k]
            ax[j].plot(sd_.index, sd_.gflops, label=f"{k} default (vectorized)", color=st["color"], marker="o", ls="-")
            ax[j].plot(sn_.index, sn_.gflops, label=f"{k} NOVEC", color=st["color"], marker="s", ls="--", mfc="none")
            for n in sorted(set(sd_.index) | set(sn_.index)):
                g1 = sd_.gflops.get(n, np.nan); g2 = sn_.gflops.get(n, np.nan)
                rows.append(dict(dtype=d, order=k, n=n, gflops_default=g1, gflops_novec=g2, ratio_default_over_novec=g1 / g2))
        ax[j].set_title(f"Vectorization confound, {DTNAME[d]}"); ax[j].set_xlabel("n"); ax[j].set_ylabel("GFLOPS")
        ax[j].set_xscale("log", base=2); ax[j].legend()
    O.fig("fig2_vectorization_confound.png", fig, [P_SUM])
    t2 = pd.DataFrame(rows)
    O.csv("table2_default_vs_novec.csv", t2, [P_SUM])

    # ---- 3. tiled GFLOPS vs T --------------------------------------------------------------------------
    til = df[(df.kernel == "tiled") & (df.build == "default")]
    Tgrid = grid["T"]
    pidx = pred.set_index(["n", "dtype"])
    for d in DT:
        td = til[til.dtype == d]
        ns_d = sorted(td.n.unique())
        M = np.full((len(grid["n"]), len(Tgrid)), np.nan)
        for i, n in enumerate(grid["n"]):
            for jx, T in enumerate(Tgrid):
                r = pick(td, n=n, T=T)
                if len(r):
                    M[i, jx] = r.gflops.iloc[0]
        fig, ax = plt.subplots(figsize=(9, 6))
        im = ax.imshow(M, aspect="auto", cmap=S.SEQ, origin="lower")
        ax.set_xticks(range(len(Tgrid))); ax.set_xticklabels(Tgrid); ax.set_yticks(range(len(grid["n"]))); ax.set_yticklabels(grid["n"])
        ax.grid(False); ax.set_xlabel("T"); ax.set_ylabel("n")
        for i in range(len(grid["n"])):
            if not np.all(np.isnan(M[i])):
                jb = int(np.nanargmax(M[i])); ax.plot(jb, i, marker="*", color=S.INK, ms=9, mfc="#ffffff")
            for jx in range(len(Tgrid)):
                if np.isnan(M[i, jx]) and Tgrid[jx] <= grid["n"][i]:
                    ax.text(jx, i, "x", ha="center", va="center", color=S.WARN, fontsize=7)
        cb = fig.colorbar(im, ax=ax); cb.set_label("median GFLOPS")
        ax.set_title(f"Tiled (default build), {DTNAME[d]}: GFLOPS by n x T; star = best T; red x = planned but missing")
        O.fig(f"fig3_tiled_heatmap_{d}.png", fig, [P_SUM])

        fig, axs = plt.subplots(4, 4, figsize=(14, 11))
        for ax, n in zip(axs.ravel(), grid["n"]):
            s = pick(td, n=n).sort_values("T")
            if len(s):
                ax.errorbar(s["T"], s.gflops, yerr=[s.gflops - s.gf_lo, s.gf_hi - s.gflops], color=S.CAT[0], marker="o", ms=3, capsize=2)
                bi = s.gflops.idxmax(); ax.plot(s.loc[bi, "T"], s.loc[bi, "gflops"], "*", color=S.INK, ms=10)
            if (n, d) in pidx.index:
                p = pidx.loc[(n, d)]
                if p.status_W3 == "ok":
                    ax.axvline(p.T_pred_L1_W3, color=S.CAT[1], ls="--", lw=1)
                ax.axvline(p.T_pred_L1_Wb, color=S.CAT[2], ls=":", lw=1.2)
            ax.set_xscale("log", base=2); ax.set_title(f"n={n}", fontsize=9)
        axs[0, 0].plot([], [], "*", color=S.INK, label="best T"); axs[0, 0].plot([], [], color=S.CAT[1], ls="--", label="pred W3")
        axs[0, 0].plot([], [], color=S.CAT[2], ls=":", label="pred Wb"); axs[0, 0].legend(fontsize=7)
        fig.supxlabel("T"); fig.supylabel("GFLOPS"); fig.suptitle(f"Tiled, {DTNAME[d]}: GFLOPS vs T per n (IQR bars)", y=0.99 if banner is None else 0.96)
        O.fig(f"fig3_tiled_curves_{d}.png", fig, [P_SUM])

    # ---- 4. empirical best T --------------------------------------------------------------------------
    brow = []
    for d in DT:
        for n in grid["n"]:
            s = pick(til, dtype=d, n=n).sort_values("T")
            nplan = sum(1 for c in planned if c[1] == "tiled" and c[2] == d and c[3] == n)
            if s.empty:
                continue
            b = s.loc[s.median_ns.idxmin()]
            ties = sorted(int(t) for t in s[(s.median_ns <= b.q3_ns) & (s["T"] != b["T"])]["T"])
            Ts = sorted(s["T"])
            brow.append(dict(n=n, dtype=d, best_T=int(b["T"]), best_gflops=b.gflops, best_q1_ns=b.q1_ns, best_q3_ns=b.q3_ns,
                             best_iqr_pct=100 * b.iqr_frac, n_T_run=len(s), n_T_planned=nplan, coverage_complete=len(s) == nplan,
                             tie_with_best_within_noise=bool(ties), tie_Ts=" ".join(map(str, ties)),
                             tie_set_incl_best=" ".join(map(str, sorted(ties + [int(b["T"])]))),
                             edge=("lo" if b["T"] == Ts[0] else "hi" if b["T"] == Ts[-1] else ""), src=cite(b)))
    best = pd.DataFrame(brow)
    O.csv("table4_best_T.csv", best, [P_SUM, P_GRID, P_SKIP])
    bidx = best.set_index(["n", "dtype"])

    # ---- 5. prediction vs empirical -------------------------------------------------------------------
    def col_pred(p, model):
        if model == "W3":
            return (None, "infeasible") if p.status_W3 != "ok" else (int(p.T_pred_L1_W3), "ok")
        if model == "Wb":
            return int(p.T_pred_L1_Wb), "ok"
        v = p.sens_W3_conf_w4
        return (None, "infeasible") if str(v) == "none" else (int(float(v)), "ok")

    prow = []
    for _, p in pred.iterrows():
        n, d = int(p["n"]), p["dtype"]
        if (n, d) not in bidx.index:
            continue
        b = bidx.loc[(n, d)]
        s = pick(til, dtype=d, n=n)
        for model in ("W3", "Wb", "sens_W3_conf_w4"):
            Tp, st = col_pred(p, model)
            row = dict(n=n, dtype=d, model=model, status=st, T_pred=Tp, T_best=b.best_T, coverage_complete=b.coverage_complete,
                       n_T_run=b.n_T_run, n_T_planned=b.n_T_planned, tie_set=b.tie_set_incl_best,
                       pred_at_grid_min=(Tp == min(grid["T"])) if Tp is not None else None)
            if st == "ok":
                Tu = int(s.iloc[(s["T"] - Tp).abs().argsort(kind="stable")].iloc[0]["T"])
                g_best = b.best_gflops; g_pred = pick(s, T=Tu).gflops.iloc[0]
                row.update(T_used=Tu, T_used_exact=(Tu == Tp), abs_err_T=abs(Tp - b.best_T), rel_err_T=(Tp - b.best_T) / b.best_T,
                           gflops_best=g_best, gflops_at_pred=g_pred, perf_gap=(g_best - g_pred) / g_best,
                           pred_in_tie_set=(Tu in [int(x) for x in b.tie_set_incl_best.split()]))
            prow.append(row)
    pv = pd.DataFrame(prow)
    used5 = [P_SUM, P_PRED, P_SKIP, P_GRID]
    O.csv("table5_pred_vs_empirical.csv", pv[pv.status == "ok"], used5)
    O.csv("table5b_infeasible_predictions.csv", pv[pv.status != "ok"].drop(columns=["T_pred"]), used5)

    agg = []
    for model in ("W3", "Wb", "sens_W3_conf_w4"):
        for sub, lab in ((pv.coverage_complete, "complete-coverage rows only"), (pv.coverage_complete | ~pv.coverage_complete, "all rows (incl. incomplete T coverage)")):
            for dd in ("d", "f", "both"):
                m = (pv.model == model) & (pv.status == "ok") & sub & ((pv.dtype == dd) if dd != "both" else True)
                x = pv[m]
                n_inf = int(((pv.model == model) & (pv.status != "ok") & sub & ((pv.dtype == dd) if dd != "both" else True)).sum())
                agg.append(dict(model=model, rows=lab, dtype=dd, n_feasible=len(x), n_infeasible=n_inf,
                                exact_T_match=int((x.abs_err_T == 0).sum()) if len(x) else 0,
                                pred_in_tie_set=int(x.pred_in_tie_set.sum()) if len(x) else 0,
                                median_abs_rel_err=x.rel_err_T.abs().median() if len(x) else np.nan,
                                median_gap=x.perf_gap.median() if len(x) else np.nan,
                                mean_gap=x.perf_gap.mean() if len(x) else np.nan, max_gap=x.perf_gap.max() if len(x) else np.nan))
    ag = pd.DataFrame(agg)
    O.csv("table5c_pred_vs_empirical_aggregate.csv", ag, used5)

    fig, ax = plt.subplots(2, 2, figsize=(11, 8), sharex="col")
    mstyle = {"W3": ("x", S.CAT[1]), "Wb": ("+", S.CAT[2]), "sens_W3_conf_w4": ("d", S.CAT[4])}
    for j, d in enumerate(DT):
        b = best[best.dtype == d]
        ax[0, j].plot(b.n, b.best_T, "o-", color=S.CAT[0], label="empirical best T", ms=4)
        for _, r in b[b.tie_with_best_within_noise].iterrows():
            tt = [int(x) for x in r.tie_set_incl_best.split()]
            ax[0, j].plot([r.n, r.n], [min(tt), max(tt)], color=S.CAT[0], alpha=.35, lw=4)
        for model, (mk, c) in mstyle.items():
            x = pv[(pv.dtype == d) & (pv.model == model) & (pv.status == "ok")]
            ax[0, j].plot(x.n, x.T_pred, mk, color=c, ls="none", label=f"pred {model}", ms=7)
            y = x.sort_values("n")
            ax[1, j].plot(y.n, 100 * y.perf_gap, marker=mk, color=c, label=model)
        ax[0, j].set_xscale("log", base=2); ax[0, j].set_yscale("log", base=2)
        ax[0, j].set_title(f"{DTNAME[d]}: best T vs predicted T (band = tie set)"); ax[0, j].set_ylabel("T"); ax[0, j].legend(fontsize=7)
        ax[1, j].set_xscale("log", base=2); ax[1, j].set_title(f"{DTNAME[d]}: performance gap at predicted T"); ax[1, j].set_ylabel("gap (%)"); ax[1, j].set_xlabel("n")
        ax[1, j].legend(fontsize=7)
    O.fig("fig5_prediction_vs_empirical.png", fig, used5)

    # ---- 6. tiled vs naive vs Accelerate ---------------------------------------------------------------
    nv = df[df.kernel.isin(ORDERS)]
    srows = []
    for d in DT:
        for n in grid["n"]:
            tb = bidx.loc[(n, d)] if (n, d) in bidx.index else None
            nn = pick(nv, dtype=d, n=n); nnv = pick(nn, build="novec"); ac = pick(df, kernel="accel", dtype=d, n=n)
            rn = nn.loc[nn.gflops.idxmax()] if len(nn) else None
            rv = nnv.loc[nnv.gflops.idxmax()] if len(nnv) else None
            ra = ac.iloc[0] if len(ac) else None
            g = lambda r: r.gflops if r is not None else np.nan
            srows.append(dict(n=n, dtype=d, exceeds_L2_3n2s_gt_16MiB=3 * n * n * ELEM[d] > L2, footprint_MiB=3 * n * n * ELEM[d] / 2 ** 20,
                              tiled_best_T=(tb.best_T if tb is not None else np.nan), tiled_best_gflops=(tb.best_gflops if tb is not None else np.nan),
                              tiled_coverage_complete=(tb.coverage_complete if tb is not None else np.nan),
                              naive_best_any=(f"{rn.kernel}/{rn.build}" if rn is not None else ""), naive_best_any_gflops=g(rn),
                              naive_best_novec=(rv.kernel if rv is not None else ""), naive_best_novec_gflops=g(rv),
                              accel_gflops=g(ra)))
    sp = pd.DataFrame(srows)
    sp["tiled_over_naive_any"] = sp.tiled_best_gflops / sp.naive_best_any_gflops
    sp["tiled_over_naive_novec"] = sp.tiled_best_gflops / sp.naive_best_novec_gflops
    sp["accel_over_tiled"] = sp.accel_gflops / sp.tiled_best_gflops
    O.csv("table6_speedups.csv", sp, [P_SUM, P_GRID, P_SKIP])
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.4), sharey=False)
    for j, d in enumerate(DT):
        s = sp[sp.dtype == d]
        for col, lab, c, mk in (("tiled_best_gflops", "tiled (best T)", S.CAT[0], "o"), ("naive_best_any_gflops", "best naive order (any build)", S.CAT[1], "s"),
                                ("naive_best_novec_gflops", "best naive NOVEC", S.CAT[3], "^"), ("accel_gflops", "Accelerate (AMX/SME, ref.)", S.CAT[2], "D")):
            ax[j].plot(s.n, s[col], marker=mk, color=c, label=lab)
        nstar = math.sqrt(L2 / (3 * ELEM[d]))
        ax[j].axvline(nstar, color=S.MUTED, ls="--", lw=1); ax[j].text(nstar, ax[j].get_ylim()[1], f" 3n^2*s > 16 MiB\n n > {nstar:.0f}", va="top", fontsize=7, color=S.INK2)
        ax[j].set_xscale("log", base=2); ax[j].set_yscale("log"); ax[j].set_xlabel("n"); ax[j].set_ylabel("GFLOPS"); ax[j].set_title(f"{DTNAME[d]}: kernels vs n"); ax[j].legend(fontsize=7)
    O.fig("fig6_tiled_vs_naive_vs_accel.png", fig, [P_SUM, P_GRID, P_SKIP])

    # ---- data quality ----------------------------------------------------------------------------------
    dq = []
    dq.append(f"planned configs (sweep_grid.json plan minus skipped.csv): {len(planned)}; present in sweep_summary.csv: {len(done)}; missing: {len(missing)}; present but not planned: {len(extra)}")
    for lab, f in (("missing tiled", lambda c: c[1] == "tiled"), ("missing naive (ijk..kji)", lambda c: c[1] in ORDERS), ("missing accel", lambda c: c[1] == "accel")):
        dq.append(f"  {lab}: {sum(1 for c in missing if f(c))}")
    inc = best[~best.coverage_complete]
    dq.append(f"(n,dtype) with incomplete tiled T coverage: {len(inc)} of {len(best)}; with NO tiled data: {len(grid['n']) * 2 - len(best)}")
    dq.append(f"duplicate (build,kernel,dtype,n,T) rows in sweep_summary.csv: {len(dups)}")
    dq.append(f"check_pass values: {df.check_pass.value_counts().to_dict()}")
    dq.append(f"configs with reps<5: {int((df.reps < 5).sum())}; qos values: {df.qos.value_counts().to_dict()}; builds: {df.build.value_counts().to_dict()}")
    rd = (df.gflops / df.median_gflops - 1).abs().max()
    dq.append(f"max |recomputed GFLOPS (2n^3/median_ns) / median_gflops column - 1| = {rd:.2e}")
    noisy = df[df.iqr_frac > 0.05].sort_values("iqr_frac", ascending=False)
    dq.append(f"configs with IQR/median > 5%: {len(noisy)} of {len(df)} (worst 8 below)")
    for _, r in noisy.head(8).iterrows():
        dq.append(f"    {cite(r)} IQR/median={100 * r.iqr_frac:.1f}% reps={int(r.reps)}")
    tg = sp[(sp.tiled_best_gflops > sp.accel_gflops)]
    dq.append(f"(n,dtype) where tiled best > Accelerate: {len(tg)}" + ("  " + ", ".join(f"{r.n}/{r.dtype}" for r in tg.itertuples()) if len(tg) else ""))
    nb = sp[(sp.naive_best_any_gflops > sp.tiled_best_gflops)]
    dq.append(f"(n,dtype) where best naive (any build) > tiled best: {len(nb)}" + ("  " + ", ".join(f"{r.n}/{r.dtype}({r.naive_best_any})" for r in nb.itertuples()) if len(nb) else ""))
    dq.append(f"best-T at grid edge (lo/hi): {best[best.edge != ''][['n', 'dtype', 'best_T', 'edge']].values.tolist()}")
    dq.append(f"best-T with ties within the best config's IQR band: {int(best.tie_with_best_within_noise.sum())} of {len(best)}")
    dq.append(f"infeasible W3 predictions (status_W3 != ok): {int((pred.status_W3 != 'ok').sum())} of {len(pred)}; sens_W3_conf_w4 == none: {int((pred.sens_W3_conf_w4.astype(str) == 'none').sum())}")
    dq.append(f"Wb prediction equal to grid minimum T={min(grid['T'])}: {int((pred.T_pred_L1_Wb == min(grid['T'])).sum())} rows (status_Wb is not stored in the frozen CSV)")
    O.text("data_quality.txt", "\n".join(dq) + "\n", [P_SUM, P_SKIP, P_LOG, P_GRID, P_PRED])

    # ---- 7. summary.txt --------------------------------------------------------------------------------
    L = []
    L.append(f"STATUS: {status}" + ("  -- PIPELINE TEST ONLY, do not cite" if not complete else ""))
    L.append(f"generated: {datetime.datetime.now().isoformat(timespec='seconds')}  by analysis/analyze_sweep.py")
    L.append("sources (sha256):")
    for p, h in sources.items():
        L.append(f"  {p}  {h}")
    L.append(f"sweep.log last non-empty line: {last_line}")
    L.append("definitions: GFLOPS=2n^3/median_ns; ns/iter=median_ns/n^3; tie set = other T with median_ns <= q3_ns of best config;")
    L.append("  gap=(GFLOPS_best-GFLOPS_at_T_used)/GFLOPS_best with T_used=nearest measured T; rel_err=(T_pred-T_best)/T_best.")
    L.append("")
    L.append("== DATA QUALITY (data_quality.txt) ==")
    L += dq
    L.append("")
    L.append("== 1. NOVEC loop orders at largest n with all six orders present (table1_novec_largest_common_n.csv) ==")
    for r in t1.itertuples():
        L.append(f"[{r.dtype}] n={r.n_largest_common} {r.order}: {r.median_gflops:.3f} GFLOPS, {r.ns_per_iter:.4f} ns/iter, IQR {r.iqr_pct:.2f}%, rel_to_best={r.rel_to_best:.3f}   [src: {r.src}]")
    L.append("")
    L.append("== 2. default vs NOVEC (table2_default_vs_novec.csv): ratio default/novec GFLOPS ==")
    for r in t2.dropna().itertuples():
        L.append(f"[{r.dtype}] {r.order} n={r.n}: default {r.gflops_default:.3f} / novec {r.gflops_novec:.3f} = {r.ratio_default_over_novec:.2f}x   [src: sweep_summary.csv build=default|novec,kernel={r.order},dtype={r.dtype},n={r.n},T=0]")
    L.append("")
    L.append("== 4. empirical best T (table4_best_T.csv) ==")
    for r in best.itertuples():
        L.append(f"[{r.dtype}] n={r.n}: best T={r.best_T} ({r.best_gflops:.3f} GFLOPS, IQR {r.best_iqr_pct:.2f}%), T coverage {r.n_T_run}/{r.n_T_planned}{'' if r.coverage_complete else ' INCOMPLETE'}, "
                 f"ties={'[' + r.tie_Ts + ']' if r.tie_Ts else 'none'}{', edge=' + r.edge if r.edge else ''}   [src: {r.src}]")
    L.append("")
    L.append("== 5. prediction vs empirical (table5_*.csv); feasible rows ==")
    for r in pv[pv.status == "ok"].itertuples():
        L.append(f"[{r.dtype}] n={r.n} {r.model}: T_pred={r.T_pred} T_best={r.T_best} abs_err={r.abs_err_T} rel_err={r.rel_err_T:+.3f} T_used={r.T_used}{'' if r.T_used_exact else ' (nearest, pred not run)'} "
                 f"gap={100 * r.perf_gap:.2f}% in_tie_set={r.pred_in_tie_set}{'' if r.coverage_complete else ' [T coverage INCOMPLETE]'}   [src: {P_PRED} + sweep_summary.csv tiled/default dtype={r.dtype},n={r.n},T in {{{r.T_best},{r.T_used}}}]")
    L.append("infeasible predictions (reported separately, table5b_infeasible_predictions.csv):")
    for r in pv[pv.status != "ok"].itertuples():
        L.append(f"[{r.dtype}] n={r.n} {r.model}: INFEASIBLE (no grid T satisfies constraints); empirical best T={r.T_best} (tie set {r.tie_set}){'' if r.coverage_complete else ' [T coverage INCOMPLETE]'}   [src: {P_PRED}]")
    L.append("aggregates (table5c_pred_vs_empirical_aggregate.csv):")
    for r in ag.itertuples():
        L.append(f"{r.model} | {r.rows} | dtype={r.dtype}: feasible={r.n_feasible} infeasible={r.n_infeasible} exact_T={r.exact_T_match} in_tie_set={r.pred_in_tie_set} "
                 f"median|rel_err|={fmt(r.median_abs_rel_err)} median_gap={fmt(r.median_gap)} mean_gap={fmt(r.mean_gap)} max_gap={fmt(r.max_gap)}   [src: table5_pred_vs_empirical.csv <- {P_PRED}, {P_SUM}]")
    L.append("")
    L.append("== 6. tiled vs naive vs Accelerate (table6_speedups.csv); L2 flag = 3n^2*s > 16 MiB ==")
    for r in sp.itertuples():
        L.append(f"[{r.dtype}] n={r.n}: exceeds_L2={r.exceeds_L2_3n2s_gt_16MiB} ({r.footprint_MiB:.2f} MiB) tiled_best={fmt(r.tiled_best_gflops)} (T={r.tiled_best_T}) naive_any={fmt(r.naive_best_any_gflops)} ({r.naive_best_any}) "
                 f"naive_novec={fmt(r.naive_best_novec_gflops)} ({r.naive_best_novec}) accel={fmt(r.accel_gflops)} tiled/naive_any={fmt(r.tiled_over_naive_any, 2)}x tiled/naive_novec={fmt(r.tiled_over_naive_novec, 2)}x accel/tiled={fmt(r.accel_over_tiled, 2)}x   [src: sweep_summary.csv]")
    O.text("summary.txt", "\n".join(L) + "\n", [P_SUM, P_SKIP, P_LOG, P_GRID, P_PRED])
    print(f"{status}: wrote {len(O.files)} files to {O.dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
