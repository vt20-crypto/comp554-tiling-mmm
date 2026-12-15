#!/usr/bin/env python3
"""POST-HOC exact check of the tile-footprint terms of the FROZEN model (tile_model.py v1). Changes no prediction.

Motivation: the independent footprint-derivation cross-check says the model's
E(T) averages the per-row line count over tile-column start offsets only, although the row offset
delta_r = (delta_0 + r*n*s) mod L varies by row when L does not divide n*s, and that row sums can double count lines
shared between rows. Here, for every (n, dtype, T<=n) of the frozen grid, we compute EXACT distinct-line counts
(union over rows) for all FULL interior tiles at the positions the kernel uses (row/col starts multiples of T; edge
tiles excluded) and compare with the frozen W3 / Wb (model/tile_detail_v1.csv), and exact page counts over all
positions vs the frozen origin-tile page count. Distinct-line counts depend only on the tile start address mod L; all A/B/C
bases recorded in the sweep CSVs are multiples of 16384 (checked below), so base addresses do not change any count.
We then re-run the frozen feasibility rule with the exact capacity (W3/Wb) and/or page terms substituted, REPORT ONLY.
Usage (from tiling/):  taskpolicy -b python3 -I analysis/footprint_exact_check.py
"""
import csv, hashlib, json, math, os, datetime
import numpy as np

L, P, L1, WAYS, TLB = 128, 16384, 131072, 8, 128
S = L1 // (WAYS * L)
OUT = "analysis/out/footprint_exact_check"
SRC = dict(pred="model/predictions_frozen_v1.csv", detail="model/tile_detail_v1.csv", grid="model/sweep_grid.json",
           main="results/raw/sweep_20261210_221724/sweep_summary.csv", ext="results/raw/sweep_ext_T_20261214_175823/sweep_summary.csv")
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
rd = lambda p: list(csv.DictReader(open(p, newline="")))

def union_lines(d0, T, ns, w, M):
    """Exact number of distinct M-byte units (lines or pages) covered by T rows [d0 + r*ns, d0 + r*ns + w) (d0 = start mod M)."""
    tot, last = 0, -1
    for r in range(T):
        a = d0 + r * ns; s0, e0 = a // M, (a + w - 1) // M
        if e0 > last:
            tot += e0 - max(s0, last + 1) + 1; last = e0
    return tot

def positions(n, T, s, M):
    nt = n // T
    a = np.arange(nt, dtype=np.int64)
    off = (((a * T * n)[:, None] + (a * T)[None, :]) * s) % M
    return np.unique(off, return_counts=True)

def tile_distinct(n, T, s, M):
    """(mean, max) distinct units over all full interior tile positions; plus (row-sum mean) for overcount diagnosis."""
    u, c = positions(n, T, s, M); ns = n * s; w = T * s
    N = np.array([union_lines(int(d), T, ns, w, M) for d in u])
    rs = np.array([sum((int(d) + r * ns + w - 1) // M - (int(d) + r * ns) // M + 1 for r in range(T)) for d in u])
    return float((N * c).sum() / c.sum()), int(N.max()), float((rs * c).sum() / c.sum())

def row_lines(n, T, s):
    """Mean and max lines of ONE row segment (A or C row of the fixed-i region) over all rows and tile columns."""
    nt = n // T; R = np.arange(nt * T, dtype=np.int64)[:, None]; b = np.arange(nt, dtype=np.int64)[None, :]
    d = ((R * n + b * T) * s) % L; l = (d + T * s + L - 1) // L
    return float(l.mean()), int(l.max())

def feasible(grid, n, s, det, W3, Wb, pgv, use):
    out = []
    for T in grid:
        if T > n or T * s < L: continue
        k = (n, T)
        if (W3[k] if use == "W3" else Wb[k]) > L1: continue
        occ = int(det[k]["occ8"])
        if (3 * occ if use == "W3" else occ + 2) > WAYS: continue
        pg = pgv[k]
        if (3 * pg if use == "W3" else pg + 2) > TLB: continue
        out.append(T)
    return max(out) if out else min(T for T in grid if T <= n)

# base-address check (all tiled rows of both sweeps)
bad = 0; nrow = 0
for tag in ("main", "ext"):
    for r in rd(SRC[tag]):
        for col in ("addr_A", "addr_B", "addr_C"):
            if r.get(col):
                nrow += 1; bad += int(r[col], 16) % P != 0
G = json.load(open(SRC["grid"])); grid = G["T"]
pred = {(int(r["n"]), r["dtype"]): r for r in rd(SRC["pred"])}
detail = {}
for r in rd(SRC["detail"]): detail[(r["dtype"], int(r["n"]), int(r["T"]))] = r
rows = []; cache = {}
for d in G["dtypes"]:
    s = 8 if d == "d" else 4
    for n in G["n"]:
        det = {(n, T): detail[(d, n, T)] for T in grid if T <= n}
        W3m = {k: float(v["W3"]) for k, v in det.items()}; Wbm = {k: float(v["Wb"]) for k, v in det.items()}
        pgm = {k: int(v["pg"]) for k, v in det.items()}
        W3e, W3x, Wbe, Wbx, pgx = {}, {}, {}, {}, {}
        for T in grid:
            if T > n: continue
            nb, nx, rs = tile_distinct(n, T, s, L)
            am, ax = row_lines(n, T, s)   # A row and C row have the same position distribution
            W3e[(n, T)] = 3 * nb * L; W3x[(n, T)] = 3 * nx * L
            Wbe[(n, T)] = (nb + 2 * am) * L; Wbx[(n, T)] = (nx + 2 * ax) * L   # max = sum of marginal maxima (upper bound)
            # pages: exact over all positions (max), union dedupes shared boundary pages
            u, c = positions(n, T, s, P)
            pgx[(n, T)] = max(union_lines(int(o), T, n * s, T * s, P) for o in u)
            rowq = math.ceil((L - 1 + T * s) / L)   # max lines of one row segment
            rows.append(dict(n=n, dtype=d, T=T, nt_full=n // T, edge=int(n % T != 0),
                W3_model=W3m[(n, T)], W3_exact_mean=W3e[(n, T)], W3_exact_max=W3x[(n, T)],
                W3_rel_mean=round((W3e[(n, T)] - W3m[(n, T)]) / W3m[(n, T)], 5), W3_rel_max=round((W3x[(n, T)] - W3m[(n, T)]) / W3m[(n, T)], 5),
                Wb_model=Wbm[(n, T)], Wb_exact_mean=round(Wbe[(n, T)], 3), Wb_exact_max_ub=Wbx[(n, T)],
                Wb_rel_mean=round((Wbe[(n, T)] - Wbm[(n, T)]) / Wbm[(n, T)], 5), Wb_rel_max=round((Wbx[(n, T)] - Wbm[(n, T)]) / Wbm[(n, T)], 5),
                rowsum_lines_mean=round(rs, 3), distinct_lines_mean=round(nb, 3), pages_model_origin=pgm[(n, T)], pages_exact_max=pgx[(n, T)],
                maxrow_lines=rowq, maxrow_lines_le_S=int(rowq <= S)))
        pr = pred[(n, d)]
        for use in ("W3", "Wb"):
            Wm, We, Wx = (W3m, W3e, W3x) if use == "W3" else (Wbm, Wbe, Wbx)
            res = dict(n=n, dtype=d, model=use, frozen=int(pr["T_pred_L1_" + use]),
                       repro_frozen=feasible(grid, n, s, det, Wm, Wm, pgm, use) if use == "W3" else feasible(grid, n, s, det, W3m, Wbm, pgm, "Wb"),
                       exact_mean=feasible(grid, n, s, det, We, We, pgm, use), exact_max=feasible(grid, n, s, det, Wx, Wx, pgm, use),
                       exact_max_plus_exact_pages=feasible(grid, n, s, det, Wx, Wx, pgx, use), exact_pages_only=feasible(grid, n, s, det, Wm, Wm, pgx, use))
            cache[(n, d, use)] = res
os.makedirs(OUT, exist_ok=True)
fn = os.path.join(OUT, "footprint_exact_check.csv")
with open(fn, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
fn2 = os.path.join(OUT, "predicted_T_variants.csv"); pt = list(cache.values())
with open(fn2, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(pt[0])); w.writeheader(); w.writerows(pt)
def stats(key):
    v = [abs(r[key]) for r in rows]; return float(np.median(v)), max(v)
lines = []
P_ = lambda s_: (print(s_), lines.append(s_))
P_(f"addresses checked: {nrow}; not multiple of {P}: {bad}")
P_(f"rows (n,dtype,T<=n): {len(rows)}; rows with n%T!=0 (edge tiles exist, excluded from exact positions): {sum(r['edge'] for r in rows)}")
for k in ("W3_rel_mean", "W3_rel_max", "Wb_rel_mean", "Wb_rel_max"):
    m, x = stats(k); P_(f"|{k}|: median {m:.5f} max {x:.5f}; signed max {max(r[k] for r in rows):.5f} min {min(r[k] for r in rows):.5f}")
nz = [r for r in rows if abs(r["W3_rel_mean"]) > 1e-9]
P_(f"rows with exact_mean W3 != model W3: {len(nz)} of {len(rows)}; n values: {sorted({r['n'] for r in nz})}")
P_(f"rows where rowsum mean != distinct mean (row-sum overcount): {sum(abs(r['rowsum_lines_mean']-r['distinct_lines_mean'])>1e-9 for r in rows)}")
P_(f"rows with page count exact_max != model origin: {sum(r['pages_exact_max']!=r['pages_model_origin'] for r in rows)}; max diff {max(r['pages_exact_max']-r['pages_model_origin'] for r in rows)}")
P_(f"max row lines over grid: {max(r['maxrow_lines'] for r in rows)} (S={S}); rows violating maxrow_lines<=S: {sum(1 - r['maxrow_lines_le_S'] for r in rows)}")

def subset_stats(name, sel):
    for k in ("W3_rel_mean", "W3_rel_max", "Wb_rel_mean", "Wb_rel_max"):
        v = [abs(r[k]) for r in sel]
        P_(f"[{name}] n_rows={len(sel)} |{k}|: median {np.median(v):.5f} max {max(v):.5f}; rows nonzero {sum(x > 1e-9 for x in v)}")
    P_(f"[{name}] rows with pages_exact_max != pages_model_origin: {sum(r['pages_exact_max'] != r['pages_model_origin'] for r in sel)}")
sub_s = {"d": 8, "f": 4}
subset_stats("T*s>=L (grid rows the model can select)", [r for r in rows if r["T"] * sub_s[r["dtype"]] >= L])
near = []
for r in rows:
    for use in ("W3", "Wb"):
        Tp = int(pred[(r["n"], r["dtype"])]["T_pred_L1_" + use]); gi = grid.index(Tp)
        if r["T"] in {grid[j] for j in (gi - 1, gi, gi + 1) if 0 <= j < len(grid)}:
            near.append(r); break
subset_stats("T within +-1 grid step of a frozen T_pred (W3 or Wb)", near)
for v in ("repro_frozen", "exact_mean", "exact_max", "exact_max_plus_exact_pages", "exact_pages_only"):
    ch = [(c["n"], c["dtype"], c["model"], c["frozen"], c[v]) for c in pt if c["frozen"] != c[v]]
    P_(f"variant {v}: {len(ch)} of {len(pt)} (n,dtype,model) differ from frozen; {ch}")
open(os.path.join(OUT, "summary.txt"), "w").write("\n".join(lines) + "\n")
srcs = {v: sha(v) for v in SRC.values()}
for name in ("footprint_exact_check.csv", "predicted_T_variants.csv", "summary.txt"):
    json.dump({"output": name, "generated": datetime.datetime.now().isoformat(timespec="seconds"), "script": "analysis/footprint_exact_check.py",
               "script_sha256": sha("analysis/footprint_exact_check.py"), "status": "POST-HOC, changes no frozen prediction", "sources": srcs},
              open(os.path.join(OUT, name + ".src.json"), "w"), indent=1)
