#!/bin/sh
# Correctness test driver. Usage: BIN=bin/mmm_bench sh tests/run_tests.sh
# Every case runs the harness with --check 1 (vs Accelerate); exit status 0 = pass.
BIN=${BIN:-bin/mmm_bench}
export VECLIB_MAXIMUM_THREADS=1
NS="1 2 3 7 16 17 63 64 65 100 129 256"
TS="1 7 16 32 48 64 100"
pass=0; fail=0; failed=""

run() { # expect_rc kernel dtype n T
  exp=$1; k=$2; d=$3; n=$4; T=$5
  out=$($BIN --kernel "$k" --dtype "$d" --n "$n" --T "$T" --reps 1 --warmup 0 --min-ms 0 --check 1 2>&1); rc=$?
  if [ "$exp" = 0 ]; then ok=$([ $rc -eq 0 ] && echo 1 || echo 0)
  else ok=$([ $rc -eq 1 ] && echo 1 || echo 0); fi
  if [ "$ok" = 1 ]; then pass=$((pass+1)); else fail=$((fail+1)); failed="$failed\n  $k $d n=$n T=$T rc=$rc: $(echo "$out" | grep check:)"; fi
}

runneon() { # dtype n mc kc nc  (--T is passed but must be ignored by neon)
  d=$1; n=$2; mc=$3; kc=$4; nc=$5
  out=$($BIN --kernel neon --dtype "$d" --n "$n" --T 77 --mc "$mc" --kc "$kc" --nc "$nc" --reps 1 --warmup 0 --min-ms 0 --check 1 2>&1); rc=$?
  if [ $rc -eq 0 ]; then pass=$((pass+1)); else fail=$((fail+1)); failed="$failed\n  neon $d n=$n mc=$mc kc=$kc nc=$nc rc=$rc: $(echo "$out" | grep check:)"; fi
}

sect() { echo "== $1: pass=$pass fail=$fail"; }

for d in d f; do for k in ijk ikj jik jki kij kji accel; do for n in $NS; do run 0 $k $d $n 0; done; done; done
sect "naive orders + accel (7 kernels x 2 dtypes x 12 n)"
for d in d f; do for T in $TS; do for n in $NS; do run 0 tiled $d $n $T; done; done; done
sect "tiled (7 T x 2 dtypes x 12 n, includes T > n)"
# NEON Goto/BLIS kernel (intrinsics: vectorized in the NOVEC build too, the NOVEC flag does not apply to it).
# (mc,kc,nc) combos: defaults (0), tiny (below MR/NR; rounded up internally), non-multiples of MR/NR, kc not
# dividing n, and blocks larger than n.
NEON_NS="1 2 3 7 16 17 63 64 65 100 129 256 257 515"
NEON_COMBOS="0,0,0 1,1,1 3,5,7 8,4,8 16,32,12 24,7,20 100,100,100 64,64,64 1000,1000,1000"
for d in d f; do for c in $NEON_COMBOS; do
  mc=${c%%,*}; r=${c#*,}; kc=${r%%,*}; nc=${r#*,}
  for n in $NEON_NS; do runneon $d $n $mc $kc $nc; done
done; done
sect "neon (2 dtypes x 9 (mc,kc,nc) combos x 14 n)"
# Edge cases proposed by the independent static NEON code review:
# "n mc kc nc" (mc/kc/nc are requested values). Not covered (bench zeroes C, uses fixed inputs): nonzero initial C,
# NaN/Inf/subnormal inputs, guard regions, ASan/UBSan, buffer-cache reuse across dtypes/sizes, extreme (INT_MAX) parameters.
for d in d f; do
  for c in "1 1 1 1" "2 3 3 3" "3 2 2 2" "4 4 4 4" "8 8 8 8" "9 5 5 5" "17 8 3 8" "9 0 0 0"; do
    set -- $c; runneon $d $1 $2 $3 $4
  done
done
sect "neon review edge cases (2 dtypes x 8)"
b0=$pass; f0=$fail
# Negative control: the broken kernel (skips last k) MUST fail the check (rc=1).
# n=1 is excluded: skipping the last k is a no-op-free wrong kernel only when n >= 2.
caught=0; total=0
for d in d f; do for n in 2 3 7 16 17 63 64 65 100 129 256; do
  total=$((total+1))
  $BIN --kernel broken_skipk --dtype $d --n $n --reps 1 --warmup 0 --min-ms 0 --check 1 >/dev/null 2>&1; rc=$?
  if [ $rc -eq 1 ]; then caught=$((caught+1)); else fail=$((fail+1)); failed="$failed\n  broken_skipk $d n=$n NOT caught (rc=$rc)"; fi
done; done
pass=$((pass+caught))
echo "== broken kernel caught: $caught/$total"
echo "TOTAL: pass=$pass fail=$fail"
if [ $fail -ne 0 ]; then printf "FAILURES:$failed\n"; exit 1; fi
echo "ALL TESTS PASSED"
