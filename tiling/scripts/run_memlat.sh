#!/bin/sh
# Runs the memlat microbenchmarks (timed) and the knee analysis. AC power only.
# Usage: scripts/run_memlat.sh [OUTDIR]   (default results/raw/memlat_<timestamp>)
HERE=$(cd "$(dirname "$0")" && pwd); T=$(dirname "$HERE"); cd "$T" || exit 1
if ! pmset -g batt | grep -q 'AC Power'; then echo "REFUSING: not on AC power (pmset -g batt)"; exit 3; fi
OUT=${1:-results/raw/memlat_$(date +%Y%m%d_%H%M%S)}; mkdir -p "$OUT"
make -s memlat || exit 1
bin/memlat --selftest || exit 1
sh scripts/env_capture.sh "$OUT/env.txt" 0
{
echo "bin/memlat --mode size  --reps 7 --out $OUT/size.csv"
echo "bin/memlat --mode assoc --reps 7 --out $OUT/assoc_l1.csv"
echo "bin/memlat --mode assoc --l2 --reps 7 --out $OUT/assoc_l2.csv"
echo "bin/memlat --mode tlb   --reps 7 --out $OUT/tlb.csv"
echo "python3 -I analysis/memlat_knees.py --json $OUT/knees.json $OUT/size.csv $OUT/assoc_l1.csv $OUT/tlb.csv"
echo "python3 -I analysis/memlat_knees.py $OUT/assoc_l2.csv"
} > "$OUT/command.txt"
bin/memlat --mode size --reps 7 --out "$OUT/size.csv" || exit 1
bin/memlat --mode assoc --reps 7 --out "$OUT/assoc_l1.csv" || exit 1
bin/memlat --mode assoc --l2 --reps 7 --out "$OUT/assoc_l2.csv" || exit 1
bin/memlat --mode tlb --reps 7 --out "$OUT/tlb.csv" || exit 1
python3 -I analysis/memlat_knees.py --json "$OUT/knees.json" "$OUT/size.csv" "$OUT/assoc_l1.csv" "$OUT/tlb.csv" | tee "$OUT/knees_l1_tlb.txt"
python3 -I analysis/memlat_knees.py "$OUT/assoc_l2.csv" | tee "$OUT/knees_assoc_l2.txt"
