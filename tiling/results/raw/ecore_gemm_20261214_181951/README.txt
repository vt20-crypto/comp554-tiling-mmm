E-core subset (double): n in {512,1000,2048}; tiled T in {16,24,32,48,64,128,256} (+ T=40 at n=1000, the frozen W3 prediction); ikj default and neon defaults; QoS e (pthread QOS_CLASS_BACKGROUND).
QoS only STEERS work toward E-cores; macOS cannot pin threads, so E-core placement is not verified here.
Frozen BEFORE these runs: model/predictions_frozen_ecore_v1.csv (commit 7694f12), from results/raw/memlat_ecore_20261214_181951 (E-core L1 64 KiB per sysctl; probes run under QoS e).
Driver scripts/run_list.py scripts/ecore_configs.csv. Same hygiene as the main sweep (AC, caffeinate -dims, --check 1, --min-ms 100, VECLIB_MAXIMUM_THREADS=1).
