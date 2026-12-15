#!/usr/bin/env python3
"""Analyse an energy_run.py output directory (markers.csv + powermetrics.plist + bench/*_summary.csv).

  analysis/energy_analyze.py OUT_DIR [--out FILE.csv] [--trim 0.5] [--min-samples 50] [--ts-semantics end|start]

powermetrics plist = NUL-separated XML plists, one per sample (file may be powermetrics.plist or stream-compressed powermetrics.plist.gz).
Real layout, VERIFIED on macOS 26A428 / Mac16,8 (M4 Pro) from results/raw/energy_smoke_20261214_200032:
  top level: is_delta, elapsed_ns (int, length of THIS sample), hw_model, kern_osversion, kern_bootargs, kern_boottime,
             timestamp (<date>, UTC, WHOLE-SECOND resolution), processor, thermal_pressure, gpu
  processor: clusters[] (per-cluster/per-cpu residency, big), cpu_energy (mJ, int), cpu_power (mW, real), gpu_energy, gpu_power,
             ane_energy, ane_power, combined_power (mW).   cpu_power == cpu_energy / elapsed (mJ / s = mW).
TIME ALIGNMENT: 'timestamp' only has 1 s resolution, but samples are contiguous, so cumulative elapsed_ns gives exact sample
boundaries up to ONE unknown offset.  That offset is pinned by requiring ts_i <= end_i < ts_i + 1 for every sample (interval
intersection; the smoke file gives a ~8 ms wide interval; midpoint is used).  If the intersection is empty (gap in the stream)
it falls back to end_i = ts_i + 0.5 per sample.  Whether 'timestamp' marks a sample's start or end is NOT determinable from
the file (both are feasible); default 'end', and 'start' shifts every sample by one sample length (~0.12-0.22 s), negligible vs
>=20 s windows with a 0.5 s trim.  Missing gpu_power / ane_power (if their samplers are not requested) give blank columns, not 0.
"""
import argparse, calendar, csv, os, plistlib, sys, zlib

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
        for p in chunk.split(b"<?xml"):
            if p.strip(): out.append(b"<?xml" + p)
    return out

def iter_plists(path, bufsize=1 << 22):
    """Stream plist byte-strings from a (possibly .gz, possibly truncated) powermetrics file without loading it whole."""
    gz = path.endswith(".gz"); dec = zlib.decompressobj(31) if gz else None; tail = b""
    with open(path, "rb") as f:
        while True:
            buf = f.read(bufsize)
            if not buf: break
            if gz:
                try: buf = dec.decompress(buf)
                except zlib.error: break          # corrupt / truncated tail: keep what we have
            tail += buf
            *whole, tail = tail.split(b"\x00")
            for c in whole:
                yield from split_plists(c)
    if tail.strip(): yield from split_plists(tail)

def _mw(proc, name, elapsed_s):
    if name + "_power" in proc: return float(proc[name + "_power"])
    if name + "_energy" in proc and elapsed_s > 0: return float(proc[name + "_energy"]) / elapsed_s  # mJ / s = mW
    return None

def parse_samples(src, ts_semantics="end", launch_ns=None):
    """src = bytes blob or iterable of plist byte-strings -> list of dict(start,end (epoch s), el, cpu,gpu,ane,comb (W; gpu/ane/comb may be None))."""
    it = split_plists(src) if isinstance(src, (bytes, bytearray)) else src
    raw_s = []; t_cum = 0.0
    for raw in it:
        try: d = plistlib.loads(raw)
        except Exception: continue  # truncated final sample (powermetrics killed mid-write)
        el = float(d.get("elapsed_ns", 0)) / 1e9
        proc = d.get("processor", {})
        cpu = _mw(proc, "cpu", el)
        if cpu is None:
            raise SystemExit(f"no cpu power in sample; top-level keys={sorted(d)} processor keys={sorted(proc)}")
        ts = d.get("timestamp")
        tsi = calendar.timegm(ts.utctimetuple()) if ts is not None else None
        gpu = _mw(proc, "gpu", el); ane = _mw(proc, "ane", el)
        comb = float(proc["combined_power"]) if "combined_power" in proc else None
        t_cum += el
        raw_s.append(dict(el=el, cum=t_cum, ts=tsi, cpu=cpu / 1e3, gpu=None if gpu is None else gpu / 1e3,
                          ane=None if ane is None else ane / 1e3, comb=None if comb is None else comb / 1e3))
    # offset o such that end_i = o + cum_i  (first sample starts at o)
    have_ts = bool(raw_s) and all(s["ts"] is not None for s in raw_s)
    off = None
    if have_ts:
        lo = max(s["ts"] - (s["cum"] if ts_semantics == "end" else s["cum"] - s["el"]) for s in raw_s)
        hi = min(s["ts"] + 1 - (s["cum"] if ts_semantics == "end" else s["cum"] - s["el"]) for s in raw_s)
        if lo <= hi: off = (lo + hi) / 2
    elif launch_ns: off = launch_ns / 1e9
    else: off = 0.0
    for s in raw_s:
        if off is not None: end = off + s["cum"]
        else: end = (s["ts"] + 0.5) if ts_semantics == "end" else (s["ts"] + 0.5 + s["el"])   # gap fallback
        s["end"] = end; s["start"] = end - s["el"]
    return raw_s

def window_stats(samples, t0, t1, trim):
    lo, hi = t0 + trim, t1 - trim
    w = [s for s in samples if s["start"] >= lo and s["end"] <= hi and s["el"] > 0]
    if not w: return None
    def m(k):
        v = [s for s in w if s[k] is not None]
        tot = sum(s["el"] for s in v)
        return sum(s[k] * s["el"] for s in v) / tot if tot > 0 else None
    return dict(n=len(w), cpu=m("cpu"), gpu=m("gpu"), ane=m("ane"), comb=m("comb"))

def read_summary_row(path):
    rows = list(csv.DictReader(open(path)))
    return rows[-1] if rows else None

def analyse(outdir, trim=0.5, min_samples=50, ts_semantics="end"):
    pmf = os.path.join(outdir, "powermetrics.plist")
    if not os.path.exists(pmf): pmf += ".gz"
    launch_ns = None
    cmdf = os.path.join(outdir, "command.txt")
    if os.path.exists(cmdf):
        for l in open(cmdf):
            if l.startswith("powermetrics_launch_ns="): launch_ns = int(l.split("=")[1])
    samples = parse_samples(iter_plists(pmf), ts_semantics, launch_ns)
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
                   P_net_W=f"{pn:.4f}", gpu_run_W="" if sr["gpu"] is None else f"{sr['gpu']:.4f}",
                   ane_run_W="" if sr["ane"] is None else f"{sr['ane']:.4f}",
                   E_rep_gross_J=f"{e_g:.4f}", E_rep_net_J=f"{e_n:.4f}", J_per_GFLOP_gross=f"{e_g / gflop_rep:.5f}",
                   J_per_GFLOP_net=f"{e_n / gflop_rep:.5f}", GFLOPS_per_W_gross=f"{gf / pr:.4f}" if pr > 0 else "",
                   GFLOPS_per_W_net=f"{gf / pn:.4f}" if pn > 0 else "")
        out.append(row)
    return out, len(samples)

def idle_report(outdir, trim=0.5, ts_semantics="end"):
    """Smoke check: idle-window stats per config (works when the run phase failed, i.e. no summary CSV)."""
    pmf = os.path.join(outdir, "powermetrics.plist")
    if not os.path.exists(pmf): pmf += ".gz"
    samples = parse_samples(iter_plists(pmf), ts_semantics)
    print(f"{len(samples)} samples; sum elapsed {sum(s['el'] for s in samples):.3f} s; "
          f"gpu_power present in {sum(s['gpu'] is not None for s in samples)}, ane_power in {sum(s['ane'] is not None for s in samples)}")
    for m in csv.DictReader(open(os.path.join(outdir, "markers.csv"))):
        if m["phase"] != "idle": continue
        st = window_stats(samples, int(m["t_start_ns"]) / 1e9, int(m["t_end_ns"]) / 1e9, trim)
        f = lambda v: "n/a" if v is None else f"{v * 1e3:.2f} mW"
        print(f"{m['config_id']} idle: " + ("no samples" if st is None else
              f"n={st['n']} cpu={f(st['cpu'])} gpu={f(st['gpu'])} ane={f(st['ane'])}"))

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("outdir"); ap.add_argument("--out"); ap.add_argument("--trim", type=float, default=0.5)
    ap.add_argument("--min-samples", type=int, default=50); ap.add_argument("--ts-semantics", choices=("end", "start"), default="end")
    ap.add_argument("--idle-only", action="store_true", help="print idle-window stats only (smoke test; ignores bench output)")
    a = ap.parse_args()
    if a.idle_only: idle_report(a.outdir, a.trim, a.ts_semantics); return 0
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
