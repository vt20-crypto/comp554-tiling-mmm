#!/usr/bin/env python3
"""Regenerate the nine main-sweep report tables (report/sections/p2f_tab_*.tex) from the committed CSVs.

Tables: loop, vec, pow2, bestT, agg, l2, kern, ecore, anchor.
Inputs (all under analysis/out/final_20261214/, each read once as bytes; sha256 in <name>.tex.src.json):
  table1_novec_largest_common_n.csv, table2_default_vs_novec.csv, table4_best_T.csv, table5_pred_vs_empirical.csv,
  table5c_pred_vs_empirical_aggregate.csv, l2_bound_check.csv, table7_neon_vs_tiled_ikj_accel.csv,
  table9_ecore_pred_vs_best.csv, table_anchor_consistency.csv

Usage:
  python3 analysis/make_report_tables.py OUTDIR            # write 9 .tex + .src.json sidecars into OUTDIR
  python3 analysis/make_report_tables.py --check [DIR]     # regenerate in memory, diff against DIR
                                                           # (default ../report/sections); exit 1 on any mismatch
Row selections (which n / orders appear) are fixed here because they are editorial choices of the report;
every number comes from the CSVs. Bold (\\textbf) marks pred_in_tie_set == True in table5.
"""
import argparse, csv, datetime, hashlib, io, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
TILING = os.path.dirname(HERE)
SRC = os.path.join(HERE, "out", "final_20261214")
DEFAULT_REPORT = os.path.join(os.path.dirname(TILING), "report", "sections")
HDR = "% AUTO-GENERATED from tiling/analysis/out/final_20261214 CSVs (see p2f_number_audit.md)\n"
_sources = {}


def load(name):
    path = os.path.join(SRC, name)
    with open(path, "rb") as f:
        b = f.read()
    h = hashlib.sha256(b).hexdigest()
    rows = list(csv.DictReader(io.StringIO(b.decode("utf-8"))))
    return rows, (os.path.relpath(path, TILING), h)


def tex(body_lines):
    return HDR + "".join(l + "\n" for l in body_lines)


def sel(table, **kw):
    out = [r for r in table if all(r[k] == str(v) for k, v in kw.items())]
    if len(out) != 1:
        sys.exit("selection %r matched %d rows" % (kw, len(out)))
    return out[0]


def f(x, d):
    return "%.*f" % (d, float(x))


def tab_loop():
    rows, s = load("table1_novec_largest_common_n.csv")
    nd = {r["n_largest_common"] for r in rows if r["dtype"] == "d"}.pop()
    nf = {r["n_largest_common"] for r in rows if r["dtype"] == "f"}.pop()
    L = [r"\begin{tabular}{@{}lrrrr@{}}", r"\toprule",
         r" & \multicolumn{2}{c}{double, $n{=}%s$} & \multicolumn{2}{c}{float, $n{=}%s$}\\" % (nd, nf),
         r"Order & GFLOPS & ns/iter & GFLOPS & ns/iter\\", r"\midrule"]
    for o in ["ijk", "jik", "ikj", "kij", "jki", "kji"]:
        d, fl = sel(rows, dtype="d", order=o), sel(rows, dtype="f", order=o)
        L.append("%s & %s & %s & %s & %s \\\\" % (o, f(d["median_gflops"], 3), f(d["ns_per_iter"], 4),
                                                 f(fl["median_gflops"], 3), f(fl["ns_per_iter"], 4)))
    L += [r"\bottomrule", r"\end{tabular}"]
    return tex(L), [s]


def tab_vec():
    rows, s = load("table2_default_vs_novec.csv")
    L = [r"\begin{tabular}{@{}llrrrr@{}}", r"\toprule", r"Order & dtype & $n$ & default & NOVEC & ratio\\", r"\midrule"]
    picks = [("ikj", "d", 1024), ("ikj", "d", 4096), ("ikj", "f", 1024), ("ikj", "f", 4096),
             ("ijk", "d", 1024), ("ijk", "d", 2048), ("ijk", "f", 1024), ("ijk", "f", 2048)]
    for o, dt, n in picks:
        r = sel(rows, order=o, dtype=dt, n=n)
        L.append("%s & %s & %d & %s & %s & %s \\\\" % (o, dt, n, f(r["gflops_default"], 3), f(r["gflops_novec"], 3),
                                                     f(r["ratio_default_over_novec"], 2)))
    L += [r"\bottomrule", r"\end{tabular}"]
    return tex(L), [s]


def tab_pow2():
    rows, s = load("table4_best_T.csv")
    L = [r"\begin{tabular}{@{}lrrrr@{}}", r"\toprule",
         r"dtype & $n$ & best GFLOPS & $n$ (pow.~of 2 or $3{\cdot}2^{10}$) & best GFLOPS\\", r"\midrule"]
    for dt in ["d", "f"]:
        for a, b in [(1000, 1024), (2000, 2048), (3000, 3072)]:
            ra, rb = sel(rows, dtype=dt, n=a), sel(rows, dtype=dt, n=b)
            L.append("%s & %d & %s & %d & %s \\\\" % (dt, a, f(ra["best_gflops"], 3), b, f(rb["best_gflops"], 3)))
    L += [r"\bottomrule", r"\end{tabular}"]
    return tex(L), [s]


def tab_bestT():
    t4, s4 = load("table4_best_T.csv")
    t5, s5 = load("table5_pred_vs_empirical.csv")
    L = [r"\begin{tabular}{@{}r|rrr|rrr@{}}", r"\toprule",
         r" & \multicolumn{3}{c|}{double} & \multicolumn{3}{c}{float}\\",
         r"$n$ & $T^*$ & $T_{W3}$ & $T_{Wb}$ & $T^*$ & $T_{W3}$ & $T_{Wb}$\\", r"\midrule"]

    def cell(dt, n, model):
        m = [r for r in t5 if r["dtype"] == dt and r["n"] == str(n) and r["model"] == model]
        if not m:
            return "--"          # infeasible (table5b): no prediction
        r = m[0]
        v = "%d" % int(float(r["T_used"]))
        return r"\textbf{%s}" % v if r["pred_in_tie_set"] == "True" else v

    ns = sorted({int(r["n"]) for r in t4})
    for n in ns:
        parts = [str(n)]
        for dt in ["d", "f"]:
            parts += [sel(t4, n=n, dtype=dt)["best_T"], cell(dt, n, "W3"), cell(dt, n, "Wb")]
        L.append(" & ".join(parts) + " \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    return tex(L), [s4, s5]


def tab_agg():
    rows, s = load("table5c_pred_vs_empirical_aggregate.csv")
    L = [r"\begin{tabular}{@{}llrrrrrrr@{}}", r"\toprule",
         r"Model & dtype & feas. & infeas. & exact & med.$|e_T|$ & med.\ gap & mean gap & max gap\\", r"\midrule"]
    for m in ["W3", "Wb"]:
        for dt in ["d", "f", "both"]:
            r = sel([x for x in rows if x["rows"] == "complete-coverage rows only"], model=m, dtype=dt)
            L.append("%s & %s & %s & %s & %s & %s & %s & %s & %s \\\\" % (
                m, dt, r["n_feasible"], r["n_infeasible"], r["exact_T_match"], f(r["median_abs_rel_err"], 3),
                f(r["median_gap"], 3), f(r["mean_gap"], 3), f(r["max_gap"], 3)))
    L += [r"\bottomrule", r"\end{tabular}"]
    return tex(L), [s]


def tab_l2():
    rows, s = load("l2_bound_check.csv")
    L = [r"\begin{tabular}{@{}r|rr|rr@{}}", r"\toprule",
         r" & \multicolumn{2}{c|}{double} & \multicolumn{2}{c}{float}\\",
         r"$n$ & $T^*$ & gap (\%) & $T^*$ & gap (\%)\\", r"\midrule"]
    for n in [1000, 1024, 1536, 2000, 2048, 3000, 3072, 4096]:
        parts = [str(n)]
        for dt in ["d", "f"]:
            m = [r for r in rows if r["n"] == str(n) and r["dtype"] == dt]
            parts += [m[0]["T_best"], f(float(m[0]["gap"]) * 100, 2)] if m else ["--", "--"]
        L.append(" & ".join(parts) + " \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    return tex(L), [s]


def tab_kern():
    rows, s = load("table7_neon_vs_tiled_ikj_accel.csv")
    L = [r"\begin{tabular}{@{}r|rrrr|rrrr@{}}", r"\toprule",
         r" & \multicolumn{4}{c|}{double} & \multicolumn{4}{c}{float}\\",
         r"$n$ & tiled & ikj & NEON & Accel. & tiled & ikj & NEON & Accel.\\", r"\midrule"]
    for n in [256, 512, 1000, 1024, 2048, 4096]:
        parts = [str(n)]
        for dt in ["d", "f"]:
            r = sel(rows, n=n, dtype=dt)
            parts += [f(r["tiled_best_gflops"], 1), f(r["ikj_gflops"], 1), f(r["neon_gflops"], 1), f(r["accel_gflops"], 0)]
        L.append(" & ".join(parts) + " \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    return tex(L), [s]


def tab_ecore():
    rows, s = load("table9_ecore_pred_vs_best.csv")
    L = [r"\begin{tabular}{@{}rlrrrr@{}}", r"\toprule",
         r"$n$ & model & $T_{\rm pred}$ & $T_{\rm meas.}$ & $T^*$ & gap (\%)\\", r"\midrule"]
    for r in rows:
        if r["status"] == "infeasible":
            tp, tm, gap = "infeasible", "--", "--"
        else:
            tp, tm, gap = "%d" % int(float(r["T_pred"])), "%d" % int(float(r["T_used"])), f(r["gap_pct"], 2)
        L.append("%s & %s & %s & %s & %s & %s \\\\" % (r["n"], r["model"], tp, tm, r["T_best"], gap))
    L += [r"\bottomrule", r"\end{tabular}"]
    return tex(L), [s]


def tab_anchor():
    rows, s = load("table_anchor_consistency.csv")
    L = [r"\begin{tabular}{@{}llrrrrr@{}}", r"\toprule",
         r"kernel & dtype & $n$ & $T$ & main & re-run & diff (\%)\\", r"\midrule"]
    for r in rows:
        L.append("%s & %s & %s & %s & %s & %s & %s \\\\" % (
            r["kernel"], r["dtype"], r["n"], r["T"], f(r["main_gflops"], 3), f(r["rerun_gflops"], 3),
            "%+.2f" % float(r["rerun_over_main_minus1_pct"])))
    L += [r"\bottomrule", r"\end{tabular}"]
    return tex(L), [s]


TABLES = {"loop": tab_loop, "vec": tab_vec, "pow2": tab_pow2, "bestT": tab_bestT, "agg": tab_agg,
          "l2": tab_l2, "kern": tab_kern, "ecore": tab_ecore, "anchor": tab_anchor}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("outdir", nargs="?", help="directory to write the nine .tex files and .src.json sidecars into")
    ap.add_argument("--check", nargs="?", const=DEFAULT_REPORT, metavar="DIR",
                    help="diff regenerated tables against DIR (default report/sections); exit 1 on mismatch")
    a = ap.parse_args()
    if not a.check and not a.outdir:
        ap.error("give OUTDIR or --check")
    results = {n: fn() for n, fn in TABLES.items()}
    if a.check:
        import difflib
        bad = 0
        for n, (text, _) in results.items():
            p = os.path.join(a.check, "p2f_tab_%s.tex" % n)
            try:
                with open(p, "rb") as fh:
                    cur = fh.read().decode("utf-8")
            except OSError as e:
                print("MISSING %s (%s)" % (p, e)); bad += 1; continue
            if cur == text:
                print("MATCH   p2f_tab_%s.tex  sha256 %s" % (n, hashlib.sha256(cur.encode()).hexdigest()))
            else:
                bad += 1
                print("DIFF    p2f_tab_%s.tex" % n)
                sys.stdout.writelines(difflib.unified_diff(cur.splitlines(True), text.splitlines(True), "report", "generated"))
        print("%d/%d match" % (len(results) - bad, len(results)))
        sys.exit(1 if bad else 0)
    os.makedirs(a.outdir, exist_ok=True)
    now = datetime.datetime.now().isoformat(timespec="seconds")
    for n, (text, srcs) in results.items():
        name = "p2f_tab_%s.tex" % n
        with open(os.path.join(a.outdir, name), "w", newline="") as fh:
            fh.write(text)
        with open(os.path.join(a.outdir, name + ".src.json"), "w") as fh:
            json.dump(dict(output=name, generated=now, sources={p: h for p, h in srcs}), fh, indent=1)
        print("wrote", name)


if __name__ == "__main__":
    main()
