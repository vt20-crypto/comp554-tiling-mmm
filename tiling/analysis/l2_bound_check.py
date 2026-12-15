#!/usr/bin/env python3
"""Secondary check of an ALREADY-FROZEN prediction column (model/predictions_frozen_v1.csv, T_bound_L2_W3).

For each (n, dtype) with 3*n^2*s > 16 MiB (matrices do not fit in one P-cluster L2), compare the frozen L2-level
capacity bound with the empirical best tiled T from table4_best_T.csv (main sweep + post-hoc T extension), and compute the
GFLOPS gap between the best T and the measured T nearest to the bound. Nothing here changes any prediction.

Usage (from tiling/):  taskpolicy -b python3 -I analysis/l2_bound_check.py [out_dir]
Reads only existing CSVs; runs no benchmark. Writes l2_bound_check.csv (+ .src.json) into out_dir
(default analysis/out/final_20261214).
"""
import csv, hashlib, json, sys, os, datetime

L2 = 16 * 1024 * 1024
ELEM = {"d": 8, "f": 4}
OUT = sys.argv[1] if len(sys.argv) > 1 else "analysis/out/final_20261214"
SRC = {
    "pred": "model/predictions_frozen_v1.csv",
    "best": os.path.join(OUT, "table4_best_T.csv"),
    "main": "results/raw/sweep_20261210_221724/sweep_summary.csv",
    "ext": "results/raw/sweep_ext_T_20261214_175823/sweep_summary.csv",
}


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def rows(p):
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


# measured tiled/default GFLOPS keyed (dtype, n, T); main first, ext only fills keys not already in main (anchors)
meas = {}
for tag in ("main", "ext"):
    for r in rows(SRC[tag]):
        if r["kernel"] == "tiled" and r["build"] == "default":
            k = (r["dtype"], int(r["n"]), int(r["T"]))
            if k not in meas:
                meas[k] = (float(r["median_gflops"]), tag)

best = {(r["dtype"], int(r["n"])): r for r in rows(SRC["best"])}
out = []
for p in rows(SRC["pred"]):
    n, d = int(p["n"]), p["dtype"]
    foot = 3 * n * n * ELEM[d]
    if foot <= L2:
        continue
    b = best[(d, n)]
    Tb = int(float(p["T_bound_L2_W3"]))
    Tbest = int(b["best_T"])
    Ts = sorted(t for (dd, nn, t) in meas if dd == d and nn == n)
    Tused = min(Ts, key=lambda t: (abs(t - Tb), t))
    gb = float(b["best_gflops"])
    gu = meas[(d, n, Tused)][0]
    ties = [int(x) for x in b["tie_set_incl_best"].replace(";", " ").replace(",", " ").split()] if b["tie_set_incl_best"] else []
    out.append(dict(
        n=n, dtype=d, footprint_MiB=round(foot / 2 ** 20, 2), T_bound_L2_W3_frozen=Tb, T_best=Tbest,
        rel_err=round((Tb - Tbest) / Tbest, 4), T_used_nearest_measured=Tused, gflops_best=gb, gflops_at_T_used=gu,
        gap=round((gb - gu) / gb, 4), bound_in_tie_set=Tb in ties, bound_equals_grid_max_of_frozen_grid=(Tb == 512),
        coverage_complete=b["coverage_complete"]))
os.makedirs(OUT, exist_ok=True)
fn = os.path.join(OUT, "l2_bound_check.csv")
with open(fn, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(out[0].keys()))
    w.writeheader()
    w.writerows(out)
json.dump({"output": "l2_bound_check.csv", "generated": datetime.datetime.now().isoformat(timespec="seconds"),
           "script": "analysis/l2_bound_check.py", "sources": {v: sha(v) for v in SRC.values()}},
          open(fn + ".src.json", "w"), indent=1)
for r in out:
    print(r)
import statistics as st
print("rows", len(out), "bound_in_tie_set", sum(r["bound_in_tie_set"] for r in out),
      "median|rel_err|", st.median(abs(r["rel_err"]) for r in out),
      "median_gap", st.median(r["gap"] for r in out), "max_gap", max(r["gap"] for r in out))
