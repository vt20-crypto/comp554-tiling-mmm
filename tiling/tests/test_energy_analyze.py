"""Unit test for analysis/energy_analyze.py on a SYNTHETIC powermetrics stream.
SYNTHETIC: the plist below was written by hand from the documented format (NUL-separated plists, processor.cpu_power in mW,
elapsed_ns, timestamp).  It is NOT real powermetrics output; it only tests parsing/windowing/arithmetic.
Run: python3 tests/test_energy_analyze.py"""
import csv, os, sys, tempfile, unittest, datetime
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "analysis"))
import energy_analyze as ea

T0 = 1_800_000_000  # arbitrary synthetic epoch (s)
TEMPLATE = """<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
<key>is_delta</key><true/>
<key>elapsed_ns</key><integer>{el}</integer>
<key>timestamp</key><date>{ts}</date>
<key>processor</key><dict>
 <key>cpu_power</key><real>{cpu}</real><key>gpu_power</key><real>{gpu}</real><key>ane_power</key><real>0.0</real>
 <key>combined_power</key><real>{comb}</real></dict>
</dict></plist>"""

def sample(end_s, cpu_mw, gpu_mw=10.0):
    ts = datetime.datetime.fromtimestamp(end_s, datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    return TEMPLATE.format(el=100_000_000, ts=ts, cpu=cpu_mw, gpu=gpu_mw, comb=cpu_mw + gpu_mw).encode()

class T(unittest.TestCase):
    def test_pipeline(self):
        # 1 s samples would hide trimming; use 0.1 s elapsed but 1 s timestamps granularity -> use 1 s cadence, elapsed 1e9
        blob = []
        for t in range(T0 + 1, T0 + 21):       # samples ending at T0+1..T0+20 (1 s each)
            blob.append(sample(t, 2000.0 if t <= T0 + 8 else 6000.0).replace(b"<integer>100000000</integer>", b"<integer>1000000000</integer>"))
        data = b"\x00".join(blob) + b"\x00"
        d = tempfile.mkdtemp(); os.makedirs(d + "/bench")
        open(d + "/powermetrics.plist", "wb").write(data)
        ns = lambda s: int(s * 1e9)
        with open(d + "/markers.csv", "w", newline="") as f:
            w = csv.writer(f); w.writerow(ea.__dict__.get("MARK", None) or ["config_id","build","kernel","dtype","n","T","mc","kc","nc","qos","phase","t_start_ns","t_end_ns","rc","bench_csv"])
            base = ["c0", "default", "tiled", "d", "1000", "32", "", "", "", "p"]
            w.writerow(base + ["idle", ns(T0), ns(T0 + 8), 0, ""])            # idle window [T0, T0+8]; trim 0.5 -> samples fully in [0.5,7.5] -> ends 1..7 start>=0.5? 
            w.writerow(base + ["run", ns(T0 + 8), ns(T0 + 20), 0, "bench/c0.csv"])
        with open(d + "/bench/c0_summary.csv", "w") as f:
            f.write("kernel,dtype,n,T,reps,warmup,qos,build,median_ns,min_ns,q1_ns,q3_ns,iqr_ns,median_gflops,max_gflops,check_err,check_pass,addr_A,addr_B,addr_C,inner,min_ms\n")
            f.write("tiled,d,1000,32,3,1,p,default,500000000,0,0,0,0,4.0,4.0,0,1,0,0,0,4,10000\n")
        rows, nsamp = ea.analyse(d, trim=0.5, min_samples=50)
        self.assertEqual(nsamp, 20)
        r = rows[0]
        # idle: samples [start,end] fully inside [T0+0.5, T0+7.5] -> ends T0+2..T0+7 (starts T0+1..T0+6): 6 samples at 2.0 W
        self.assertEqual(r["n_idle"], 6); self.assertAlmostEqual(float(r["P_idle_W"]), 2.0)
        # run: window [T0+8, T0+20] trim -> [8.5, 19.5]: samples ending 10..19 (starts 9..18): 10 samples at 6.0 W
        self.assertEqual(r["n_run"], 10); self.assertAlmostEqual(float(r["P_run_W"]), 6.0)
        self.assertAlmostEqual(float(r["P_net_W"]), 4.0)
        # t_rep = 0.5 s * 4 = 2.0 s ; flop per rep = 4*2e9 = 8 GFLOP ; E_gross = 12 J ; J/GFLOP = 1.5 ; GFLOPS/W gross = 4/6
        self.assertAlmostEqual(float(r["t_rep_s"]), 2.0); self.assertAlmostEqual(float(r["E_rep_gross_J"]), 12.0, places=3)
        self.assertAlmostEqual(float(r["E_rep_net_J"]), 8.0, places=3)
        self.assertAlmostEqual(float(r["J_per_GFLOP_gross"]), 1.5, places=4); self.assertAlmostEqual(float(r["J_per_GFLOP_net"]), 1.0, places=4)
        self.assertAlmostEqual(float(r["GFLOPS_per_W_gross"]), 4 / 6, places=3); self.assertAlmostEqual(float(r["GFLOPS_per_W_net"]), 1.0, places=3)
        self.assertEqual(r["low_samples"], 1)   # 6 and 10 samples < 50 -> flagged
        self.assertAlmostEqual(float(r["timed_frac"]), 3 * 2.0 / 12.0, places=3)

    def test_nul_and_truncation(self):
        blob = sample(T0 + 1, 1000.0) + b"\x00" + sample(T0 + 2, 1000.0) + b"\x00<?xml version='1.0'><plist><dict><key>ela"
        s = ea.parse_samples(blob)
        self.assertEqual(len(s), 2)  # truncated trailing sample dropped

if __name__ == "__main__":
    unittest.main(verbosity=2)
