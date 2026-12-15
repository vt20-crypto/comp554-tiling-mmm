"""Unit test for analysis/energy_analyze.py on a SYNTHETIC powermetrics stream.
SYNTHETIC: the plist below was written by hand mirroring the key names/units seen in the real smoke capture (only the keys the analyzer uses) (NUL-separated plists, processor.cpu_power in mW,
elapsed_ns, timestamp).  It is NOT real powermetrics output; it only tests parsing/windowing/arithmetic.
Run: python3 tests/test_energy_analyze.py"""
import csv, os, sys, tempfile, unittest, datetime
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "analysis"))
import energy_analyze as ea

REAL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "raw", "energy_smoke_20261214_200032", "powermetrics.plist.gz")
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

def run_blob(n_samples, el_ns=100_000_000):
    """Contiguous synthetic stream: sample k ends at exactly T0 + 0.1*(k+1) s; power 2 W until T0+8, 6 W after.
    Timestamps are TRUNCATED to whole seconds like the real powermetrics output."""
    blob = []
    for k in range(n_samples):
        end = T0 + 0.1 * (k + 1)
        ts = datetime.datetime.fromtimestamp(int(end + 1e-6), datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        cpu = 2000.0 if end <= T0 + 8 + 1e-6 else 6000.0
        blob.append(TEMPLATE.format(el=el_ns, ts=ts, cpu=cpu, gpu=10.0, comb=cpu + 10.0).encode())
    return b"\x00".join(blob) + b"\x00"

class T(unittest.TestCase):
    def mk(self, data, gz=False):
        d = tempfile.mkdtemp(); os.makedirs(d + "/bench")
        if gz:
            import gzip; gzip.open(d + "/powermetrics.plist.gz", "wb").write(data)
        else: open(d + "/powermetrics.plist", "wb").write(data)
        ns = lambda s: int(s * 1e9)
        with open(d + "/markers.csv", "w", newline="") as f:
            w = csv.writer(f); w.writerow(["config_id","build","kernel","dtype","n","T","mc","kc","nc","qos","phase","t_start_ns","t_end_ns","rc","bench_csv"])
            base = ["c0", "default", "tiled", "d", "1000", "32", "", "", "", "p"]
            w.writerow(base + ["idle", ns(T0), ns(T0 + 8), 0, ""])
            w.writerow(base + ["run", ns(T0 + 8), ns(T0 + 20), 0, "bench/c0.csv"])
        with open(d + "/bench/c0_summary.csv", "w") as f:
            f.write("kernel,dtype,n,T,reps,warmup,qos,build,median_ns,min_ns,q1_ns,q3_ns,iqr_ns,median_gflops,max_gflops,check_err,check_pass,addr_A,addr_B,addr_C,inner,min_ms\n")
            f.write("tiled,d,1000,32,3,1,p,default,500000000,0,0,0,0,4.0,4.0,0,1,0,0,0,4,10000\n")
        return d

    def check(self, d, nsamp=200):
        rows, ns_ = ea.analyse(d, trim=0.5, min_samples=50)
        self.assertEqual(ns_, nsamp)
        r = rows[0]
        # offset is pinned to ~0.05 s by whole-second timestamps -> window sample counts are exact only to +-1
        # idle window [T0, T0+8] trimmed -> 7 s -> ~70 samples at 2.0 W ; run [T0+8, T0+20] trimmed -> 11 s -> ~110 at 6.0 W
        self.assertLessEqual(abs(r["n_idle"] - 70), 1); self.assertAlmostEqual(float(r["P_idle_W"]), 2.0)
        self.assertLessEqual(abs(r["n_run"] - 110), 1); self.assertAlmostEqual(float(r["P_run_W"]), 6.0)
        self.assertAlmostEqual(float(r["P_net_W"]), 4.0)
        # t_rep = 0.5 s * 4 = 2.0 s ; flop per rep = 4*2e9 = 8 GFLOP ; E_gross = 12 J ; J/GFLOP = 1.5 ; GFLOPS/W gross = 4/6
        self.assertAlmostEqual(float(r["t_rep_s"]), 2.0); self.assertAlmostEqual(float(r["E_rep_gross_J"]), 12.0, places=3)
        self.assertAlmostEqual(float(r["E_rep_net_J"]), 8.0, places=3)
        self.assertAlmostEqual(float(r["J_per_GFLOP_gross"]), 1.5, places=4); self.assertAlmostEqual(float(r["J_per_GFLOP_net"]), 1.0, places=4)
        self.assertAlmostEqual(float(r["GFLOPS_per_W_gross"]), 4 / 6, places=3); self.assertAlmostEqual(float(r["GFLOPS_per_W_net"]), 1.0, places=3)
        self.assertEqual(r["low_samples"], 0)   # 70 and 110 >= 50
        self.assertAlmostEqual(float(r["timed_frac"]), 3 * 2.0 / 12.0, places=3)
        self.assertAlmostEqual(float(r["gpu_run_W"]), 0.010)

    def test_pipeline(self): self.check(self.mk(run_blob(200)))
    def test_pipeline_gz(self): self.check(self.mk(run_blob(200), gz=True))

    def test_min_samples_flag(self):
        d = self.mk(run_blob(200))
        rows, _ = ea.analyse(d, trim=0.5, min_samples=100)
        self.assertEqual(rows[0]["low_samples"], 1)   # idle ~70 < 100

    def test_missing_gpu_ane_is_blank_not_zero(self):
        blob = run_blob(200).replace(b"<key>gpu_power</key><real>10.0</real>", b"").replace(b"<key>ane_power</key><real>0.0</real>", b"")
        rows, _ = ea.analyse(self.mk(blob), trim=0.5, min_samples=50)
        self.assertEqual(rows[0]["gpu_run_W"], ""); self.assertEqual(rows[0]["ane_run_W"], "")

    def test_nul_and_truncation(self):
        blob = sample(T0 + 1, 1000.0) + b"\x00" + sample(T0 + 2, 1000.0) + b"\x00<?xml version='1.0'><plist><dict><key>ela"
        s = ea.parse_samples(blob)
        self.assertEqual(len(s), 2)  # truncated trailing sample dropped

    @unittest.skipUnless(os.path.exists(REAL), "real smoke capture not present")
    def test_real_smoke_capture_structure(self):
        # structural facts observed on the real file (counts, not invented values)
        s = ea.parse_samples(ea.iter_plists(REAL))
        self.assertEqual(len(s), 750)
        self.assertTrue(all(x["gpu"] is not None and x["ane"] is not None for x in s))
        self.assertTrue(all(s[i]["end"] <= s[i + 1]["end"] for i in range(len(s) - 1)))

if __name__ == "__main__":
    unittest.main(verbosity=2)
