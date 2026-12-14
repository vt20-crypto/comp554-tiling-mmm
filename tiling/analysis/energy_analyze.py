#!/usr/bin/env python3
"""Analyse an energy_run.py output directory (markers.csv + powermetrics.plist + bench/*_summary.csv).

  analysis/energy_analyze.py OUT_DIR [--out FILE.csv] [--trim 0.5] [--min-samples 50] [--ts-semantics end|start]

powermetrics plist = NUL-separated XML plists, one per sample.  Fields used (Apple Silicon layout; see UNCERTAIN below):
  timestamp (date, UTC), elapsed_ns, processor.cpu_power / gpu_power / ane_power / combined_power (mW),
  fallback: processor.cpu_energy etc. (mJ) / elapsed -> mW.
UNCERTAIN: exact key names/units were written from memory of the documented format, not verified on this macOS 27 box
(needs sudo to produce a real sample).  parse_samples() raises a clear error listing the keys it saw if cpu power is missing.
Whether 'timestamp' is a sample's start or end is also unverified; default assumes END (--ts-semantics).
"""
import argparse, calendar, csv, os, plistlib, sys

HEADER = """\
# energy_analyze output.  powermetrics power is an ESTIMATE from Apple's power model, not a wall-socket measurement; Apple states such values
# should not be used for comparison between devices.  Treat results as valid for RELATIVE comparison on this one machine only.
# Metric definitions (per config; window = the config's marker interval minus --trim s at each end; only samples fully inside count):
#   P_idle_W        time-weighted (by elapsed_ns) mean CPU power (processor.cpu_power) in the idle window of the same config
#   P_run_W         same, in the run window (whole bench process: calibration + warm-up + timed reps + correctness check)
#   P_net_W         P_run_W - P_idle_W
#   gflops          median_gflops from the bench summary CSV (timed reps only)
#   t_rep_s         median_ns * inner / 1e9 = wall time of one timed rep (inner back-to-back kernel calls)
#   E_rep_gross_J   P_run_W * t_rep_s            E_rep_net_J = P_net_W * t_rep_s
#   J_per_GFLOP_*   E_rep / (inner * 2 n^3 / 1e9)  (= P / gflops)
#   GFLOPS_per_W_*  gflops / P   (gross uses P_run_W, net uses P_net_W; blank if P_net_W <= 0)
#   timed_frac      reps * t_rep_s / run-window length: share of the run window that is timed reps.  P_run_W is averaged over the whole
#                   window, so if timed_frac is well below 1 (calibration/warm-up/check portions) gross and net include those phases.
#   n_idle / n_run  number of samples in each window; low_samples=1 if either < --min-samples
#   gpu_run_W, ane_run_W : mean GPU / ANE power in the run window (sanity: should be near idle for CPU kernels; accel may touch AMX, counted under CPU)
"""
COLS = ["config_id", "build", "kernel", "dtype", "n", "T", "qos", "gflops", "check_pass", "t_rep_s", "inner", "reps", "run_window_s",
        "timed_frac", "n_idle", "n_run", "low_samples", "P_idle_W", "P_run_W", "P_net_W", "gpu_run_W", "ane_run_W",
        "E_rep_gross_J", "E_rep_net_J", "J_per_GFLOP_gross", "J_per_GFLOP_net", "GFLOPS_per_W_gross", "GFLOPS_per_W_net", "run_rc"]

def split_plists(blob):
    out = []
    for chunk in blob.split(b"\x00"):
        chunk = chunk.strip()
        if not chunk: continue
        # tolerate files where plists are concatenated without a NUL
        parts = chunk.split(b"<?xml")
        for p in parts:
            if p.strip(): out.append(b"<?xml" + p)
    return out

def _mw(proc, name, elapsed_s):
    if name + "_power" in proc: return float(proc[name + "_power"])
    if name + "_energy" in proc and elapsed_s > 0: return float(proc[name + "_energy"]) / elapsed_s  # mJ / s = mW
    return None

def parse_samples(blob, ts_semantics="end", launch_ns=None):
    """-> list of dict(start,end (epoch s), cpu_w, gpu_w, ane_w, comb_w)."""
    samples = []; seen = set(); t_cum = None
    for raw in split_plists(blob):
        try: d = plistlib.loads(raw)
        except Exception: continue  # truncated final sample (powermetrics killed mid-write)
        seen.update(d.keys())
        el = float(d.get("elapsed_ns", 0)) / 1e9
        proc = d.get("processor", {})
        cpu = _mw(proc, "cpu", el)
        if cpu is None:
            raise SystemExit(f"no cpu power in sample; top-level keys={sorted(d)} processor keys={sorted(proc)}")
        ts = d.get("timestamp")
        if ts is not None:
            t = calendar.timegm(ts.utctimetuple()) + ts.microsecond / 1e6
            start, end = (t - el, t) if ts_semantics == "end" else (t, t + el)
        else:  # fall back to cumulative elapsed from launch
            if t_cum is None: t_cum = launch_ns / 1e9 if launch_ns else 0.0
            start, end = t_cum, t_cum + el; t_cum = end
        gpu = _mw(proc, "gpu", el); ane = _mw(proc, "ane", el)
        comb = float(proc["combined_power"]) if "combined_power" in proc else cpu + (gpu or 0) + (ane or 0)
        samples.append(dict(start=start, end=end, el=el, cpu=cpu / 1e3, gpu=(gpu or 0) / 1e3, ane=(ane or 0) / 1e3, comb=comb / 1e3))
    return samples

def window_stats(samples, t0, t1, trim):
    lo, hi = t0 + trim, t1 - trim
    w = [s for s in samples if s["start"] >= lo and s["end"] <= hi and s["el"] > 0]
    if not w: return None
    tot = sum(s["el"] for s in w)
    m = lambda k: sum(s[k] * s["el"] for s in w) / tot
    return dict(n=len(w), cpu=m("cpu"), gpu=m("gpu"), ane=m("ane"), comb=m("comb"))

def read_summary_row(path):
    rows = list(csv.DictReader(open(path)))
    return rows[-1] if rows else None

def analyse(outdir, trim=0.5, min_samples=50, ts_semantics="end"):
    blob = open(os.path.join(outdir, "powermetrics.plist"), "rb").read()
    launch_ns = None
    cmdf = os.path.join(outdir, "command.txt")
    if os.path.exists(cmdf):
        for l in open(cmdf):
            if l.startswith("powermetrics_launch_ns="): launch_ns = int(l.split("=")[1])
    samples = parse_samples(blob, ts_semantics, launch_ns)
    marks = list(csv.DictReader(open(os.path.join(outdir, "markers.csv"))))
    by = {}
    for m in marks: by.setdefault(m["config_id"], {})[m["phase"]] = m
    out = []
    for cid, ph in by.items():
        if "idle" not in ph or "run" not in ph: continue
        r = ph["run"]; i = ph["idle"]
        T = lambda m: (int(m["t_start_ns"]) / 1e9, int(m["t_end_ns"]) / 1e9)
        si = window_stats(samples, *T(i), trim); sr = window_stats(samples, *T(r), trim)
        row = {c: "" for c in COLS}
        row.update({k: r[k] for k in ("config_id", "build", "kernel", "dtype", "n", "T", "qos")}); row["run_rc"] = r["rc"]
        sp = os.path.join(outdir, r["bench_csv"].replace(".csv", "_summary.csv")) if r.get("bench_csv") else ""
        srow = read_summary_row(sp) if sp and os.path.exists(sp) else None
        if si is None or sr is None or srow is None:
            row["low_samples"] = 1; out.append(row); continue
        n = int(r["n"]); inner = int(srow["inner"]); reps = int(srow["reps"]); gf = float(srow["median_gflops"])
        t_rep = float(srow["median_ns"]) * inner / 1e9
        run_len = T(r)[1] - T(r)[0]
        pi, pr = si["cpu"], sr["cpu"]; pn = pr - pi
        e_g, e_n = pr * t_rep, pn * t_rep
        gflop_rep = inner * 2.0 * n ** 3 / 1e9
        row.update(gflops=f"{gf:.4f}", check_pass=srow.get("check_pass", ""), t_rep_s=f"{t_rep:.4f}", inner=inner, reps=reps,
                   run_window_s=f"{run_len:.2f}", timed_frac=f"{reps * t_rep / run_len:.3f}", n_idle=si["n"], n_run=sr["n"],
                   low_samples=int(si["n"] < min_samples or sr["n"] < min_samples), P_idle_W=f"{pi:.4f}", P_run_W=f"{pr:.4f}",
                   P_net_W=f"{pn:.4f}", gpu_run_W=f"{sr['gpu']:.4f}", ane_run_W=f"{sr['ane']:.4f}",
                   E_rep_gross_J=f"{e_g:.4f}", E_rep_net_J=f"{e_n:.4f}", J_per_GFLOP_gross=f"{e_g / gflop_rep:.5f}",
                   J_per_GFLOP_net=f"{e_n / gflop_rep:.5f}", GFLOPS_per_W_gross=f"{gf / pr:.4f}" if pr > 0 else "",
                   GFLOPS_per_W_net=f"{gf / pn:.4f}" if pn > 0 else "")
        out.append(row)
    return out, len(samples)

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("outdir"); ap.add_argument("--out"); ap.add_argument("--trim", type=float, default=0.5)
    ap.add_argument("--min-samples", type=int, default=50); ap.add_argument("--ts-semantics", choices=("end", "start"), default="end")
    a = ap.parse_args()
    rows, ns = analyse(a.outdir, a.trim, a.min_samples, a.ts_semantics)
    dest = a.out or os.path.join(a.outdir, "energy_summary.csv")
    with open(dest, "w", newline="") as f:
        f.write(HEADER + f"# parsed {ns} powermetrics samples; trim={a.trim}s; min_samples={a.min_samples}; ts_semantics={a.ts_semantics}\n")
        w = csv.DictWriter(f, COLS); w.writeheader(); w.writerows(rows)
    low = sum(1 for r in rows if str(r["low_samples"]) == "1")
    print(f"{len(rows)} configs -> {dest}; {low} flagged low_samples (<{a.min_samples})")
    return 0

if __name__ == "__main__":
    sys.exit(main())
