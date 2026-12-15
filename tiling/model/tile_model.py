#!/usr/bin/env python3
"""Analytical tile-size model v0 for src/tiled.c (see docs/MODEL.md for the derivation and assumptions).

  tile_model.py --env results/raw/model_v0/env.txt [--knees results/raw/memlat_*/knees.json]
                --out model/predictions_frozen_v0.csv [--detail model/tile_detail_v0.csv] [--meta FILE]

Machine parameters are READ from files, never typed:
  --env    : an env_capture.sh record (sysctl: L1D/L2 size, line size, page size).
  --knees  : optional memlat_knees.py JSON (L1 associativity, dTLB entries). If absent those are UNKNOWN: the model then
             predicts with the capacity term only and reports assumption-sensitivity columns instead of one conflict/TLB answer.
Grid (n, T, dtypes) is read from model/sweep_grid.json (same file the sweep driver uses).
"""
import argparse, csv, hashlib, json, math, os, re, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SENS_WAYS = (4, 8, 16)          # ASSUMPTION sweep values for unknown L1D associativity (not measurements)
SENS_TLB = (64, 256)            # ASSUMPTION sweep values for unknown L1 dTLB entries (not measurements)
USABLE_FRACTION = 1.0           # theoretical bound: 100% of capacity usable (v0; not tuned on any sweep data)

def parse_env(path, level=0):
    kv = {}
    for line in open(path):
        m = re.match(r"^([\w.]+): (\S+)\s*$", line)
        if m: kv[m.group(1)] = m.group(2)
    need = [f"hw.perflevel{level}.l1dcachesize", f"hw.perflevel{level}.l2cachesize", "hw.cachelinesize", "hw.pagesize"]
    miss = [k for k in need if k not in kv]
    if miss: sys.exit(f"env file {path} lacks {miss}")
    return dict(L1=int(kv[f"hw.perflevel{level}.l1dcachesize"]), L2=int(kv[f"hw.perflevel{level}.l2cachesize"]),
                line=int(kv["hw.cachelinesize"]), page=int(kv["hw.pagesize"]))

def exp_lines_row(T, s, L):
    """Expected cache lines spanned by one tile row of T elements. Tile column starts are multiples of T*s bytes, so the
    start offset within a line takes every multiple of g=gcd(T*s, L) equally often."""
    w = T * s; g = math.gcd(w, L)
    return sum(math.ceil((c + w) / L) for c in range(0, L, g)) / (L // g)

def w3_bytes(T, s, L):   # three T x T tiles (A, B, C), line granular
    return 3 * T * exp_lines_row(T, s, L) * L

def wb_bytes(T, s, L):   # reuse-critical set of the i-k-j inner loops: B tile + one C row + one A row segment
    return (T + 2) * exp_lines_row(T, s, L) * L

def tile_set_counts(n, T, s, L, nsets):
    """Lines per cache set for a T x T tile at origin (0,0) of an n-wide row-major matrix (exact, virtual addresses)."""
    cnt = np.zeros(nsets, dtype=np.int64)
    for r in range(T):
        a = r * n * s
        cnt += np.bincount(np.arange(a // L, (a + T * s - 1) // L + 1) % nsets, minlength=nsets)
    return cnt

def tile_counts_at(n, T, s, L, nsets, r0, c0):
    """Lines per set for the T x T tile whose top-left element is (r0, c0), base address 0 mod page (page-aligned buffers)."""
    cnt = np.zeros(nsets, dtype=np.int64)
    for r in range(T):
        a = ((r0 + r) * n + c0) * s
        cnt += np.bincount(np.arange(a // L, (a + T * s - 1) // L + 1) % nsets, minlength=nsets)
    return cnt

def union_stats(n, T, s, L, nsets, ways, naxis=4):
    """Page-aligned A, B, C (equal base mod page): combined per-set occupancy of A(ti,tk)+B(tk,tj)+C(ti,tj) over a deterministic
    set of naxis^3 tile-index triples (evenly spaced tile indices). Returns (max occupancy, fraction of triples with max <= ways)."""
    nt = max(1, n // T); idx = sorted({min(nt - 1, (i * nt) // naxis) for i in range(naxis)})
    cache = {}
    def tc(a, b):
        if (a, b) not in cache: cache[(a, b)] = tile_counts_at(n, T, s, L, nsets, a * T, b * T)
        return cache[(a, b)]
    mx = 0; ok = 0; tot = 0
    for ti in idx:
        for tk in idx:
            for tj in idx:
                m = int((tc(ti, tk) + tc(tk, tj) + tc(ti, tj)).max()); mx = max(mx, m); tot += 1; ok += (m <= ways)
    return mx, ok / tot

def pages_tile(n, T, s, page):
    pg = set()
    for r in range(T):
        a = r * n * s
        pg.update(range(a // page, (a + T * s - 1) // page + 1))
    return len(pg)

def tile_metrics(n, T, s, P, ways_list):
    L = P["line"]
    m = dict(E=exp_lines_row(T, s, L), W3=w3_bytes(T, s, L), Wb=wb_bytes(T, s, L), pg=pages_tile(n, T, s, P["page"]))
    for w in ways_list:
        nsets = P["L1"] // (w * L)
        m[f"occ{w}"] = int(tile_set_counts(n, T, s, L, nsets).max())
        m[f"unionmax{w}"], m[f"frac_fit{w}"] = union_stats(n, T, s, L, nsets, w)
    return m

def feasible(n, s, P, grid, cache_bytes, ways=None, tlb=None, use="W3", cache_metrics=None):
    """Grid Ts satisfying the constraints. ways/tlb None => that constraint is not applied."""
    L = P["line"]; out = []
    for T in grid:
        if T > n or T * s < L: continue
        m = cache_metrics[T]
        if (m["W3"] if use == "W3" else m["Wb"]) > USABLE_FRACTION * cache_bytes: continue
        if ways is not None:
            occ = m[f"occ{ways}"]
            if (3 * occ if use == "W3" else occ + 2) > ways: continue
        if tlb is not None:
            if (3 * m["pg"] if use == "W3" else m["pg"] + 2) > tlb: continue
        out.append(T)
    return out

def pick(F, grid_ok_min):
    return (max(F), min(F), len(F), "ok") if F else (grid_ok_min, grid_ok_min, 0, "infeasible")

def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--env", required=True); ap.add_argument("--knees")
    ap.add_argument("--out", required=True); ap.add_argument("--detail"); ap.add_argument("--meta")
    ap.add_argument("--ways-key", default="l1_ways_est", help="knees.json key for L1 associativity (default: primary rule)")
    ap.add_argument("--alloc", default="unknown", choices=["unknown", "page_aligned"], help="A/B/C base alignment assumption (recorded)")
    ap.add_argument("--version", default="v0")
    ap.add_argument("--perflevel", type=int, default=0, help="sysctl perflevel to read L1/L2 from (0 = P-cores, 1 = E-cores)")
    a = ap.parse_args()
    P = parse_env(a.env, a.perflevel); grid_path = os.path.join(HERE, "sweep_grid.json"); G = json.load(open(grid_path))
    ways = tlb = None; knees_note = "none (associativity and dTLB entries UNKNOWN)"
    if a.knees:
        kj = json.load(open(a.knees)); knees_note = a.knees
        ways = (kj.get("assoc") or {}).get(a.ways_key)
        tlb = (kj.get("tlb") or {}).get("l1_dtlb_entries_est_lo")
    ways_list = sorted(set(SENS_WAYS) | ({ways} if ways else set()))
    rows, det = [], []
    for d in G["dtypes"]:
        s = 8 if d == "d" else 4
        for n in G["n"]:
            Ts = [T for T in G["T"] if T <= n]
            cm = {T: tile_metrics(n, T, s, P, ways_list) for T in Ts}
            for T in Ts:
                det.append(dict(n=n, dtype=d, T=T, **{k: (round(v, 3) if isinstance(v, float) else v) for k, v in cm[T].items()}))
            kw = dict(n=n, s=s, P=P, grid=G["T"], cache_metrics=cm)
            tmin = min(Ts)
            cap3 = pick(feasible(cache_bytes=P["L1"], **kw), tmin)
            capb = pick(feasible(cache_bytes=P["L1"], use="Wb", **kw), tmin)
            full3 = pick(feasible(cache_bytes=P["L1"], ways=ways, tlb=tlb, **kw), tmin)
            fullb = pick(feasible(cache_bytes=P["L1"], ways=ways, tlb=tlb, use="Wb", **kw), tmin)
            l2 = pick(feasible(cache_bytes=P["L2"], **kw), tmin)
            row = dict(n=n, dtype=d, elem_bytes=s, row_stride_bytes=n * s, n_is_pow2=int(n & (n - 1) == 0),
                       T_pred_L1_W3=full3[0], T_pred_L1_Wb=fullb[0], T_lo_W3=full3[1], T_hi_W3=full3[0], n_feasible_W3=full3[2],
                       status_W3=full3[3], T_cap_only_L1_W3=cap3[0], T_cap_only_L1_Wb=capb[0], T_bound_L2_W3=l2[0],
                       constraints=("cap" + ("+conf" if ways else "") + ("+tlb" if tlb else "")),
                       assoc_ways_used=ways if ways else "", dtlb_entries_used=tlb if tlb else "")
            for w in SENS_WAYS:
                F = feasible(cache_bytes=P["L1"], ways=w, **kw); row[f"sens_W3_conf_w{w}"] = max(F) if F else "none"
            for e in SENS_TLB:
                F = feasible(cache_bytes=P["L1"], tlb=e, **kw); row[f"sens_W3_tlb_e{e}"] = max(F) if F else "none"
            rows.append(row)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    if a.detail:
        with open(a.detail, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(det[0])); w.writeheader(); w.writerows(det)
    if a.meta:
        with open(a.meta, "w") as f:
            f.write(f"model: tile_model.py {a.version}\n")
            f.write(f"perflevel: {a.perflevel}\n")
            f.write(f"alloc_assumption: {a.alloc}\nways_key: {a.ways_key}\n")
            if ways: f.write(f"L1_bytes_per_way={P['L1']//ways} page={P['page']} VIPT_alias_free(L1/ways<=page)={P['L1']//ways <= P['page']}\n")
            f.write(f"params_env: {a.env} sha256={sha(a.env)}\n")
            f.write(f"parsed: L1D={P['L1']} L2={P['L2']} line={P['line']} page={P['page']}\n")
            f.write(f"knees: {knees_note}" + (f" sha256={sha(a.knees)}" if a.knees else "") + "\n")
            f.write(f"assoc_ways_used: {ways}\ndtlb_entries_used: {tlb}\nusable_fraction: {USABLE_FRACTION}\n")
            f.write(f"sensitivity_assumptions: ways={SENS_WAYS} dtlb_entries={SENS_TLB} (assumed, not measured)\n")
            f.write(f"grid: {grid_path} sha256={sha(grid_path)}\n")
            f.write(f"predictions_sha256: {sha(a.out)}\n")
    print(f"wrote {a.out}: {len(rows)} rows; params L1={P['L1']} L2={P['L2']} line={P['line']} page={P['page']}; ways={ways} tlb={tlb}")

if __name__ == "__main__":
    main()
