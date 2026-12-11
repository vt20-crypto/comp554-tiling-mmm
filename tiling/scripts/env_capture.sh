#!/bin/sh
# Writes a plain-text environment record. Usage: scripts/env_capture.sh OUTFILE [NOVEC]
#   OUTFILE : where to write (use "-" for stdout)
#   NOVEC   : pass "1" to record the NOVEC build flags (default: default build)
# Run from anywhere; paths resolve relative to this script.
HERE=$(cd "$(dirname "$0")" && pwd); TILING=$(dirname "$HERE")
OUT=${1:--}; NV=${2:-0}
{
echo "# env_capture record"
echo "date_local: $(date '+%Y-%m-%d %H:%M:%S %Z')"
echo "date_utc: $(date -u '+%Y-%m-%dT%H:%M:%SZ')"
echo "hostname: $(hostname)"
echo "--- compiler ---"
clang --version
echo "--- build flags ---"
if [ "$NV" = 1 ]; then make -s -C "$TILING" NOVEC=1 print-flags; else make -s -C "$TILING" print-flags; fi
echo "env VECLIB_MAXIMUM_THREADS: ${VECLIB_MAXIMUM_THREADS:-<unset in this shell; harness sets 1 itself>}"
echo "--- git ---"
if git -C "$TILING" rev-parse --git-dir >/dev/null 2>&1; then
  echo "commit: $(git -C "$TILING" rev-parse --verify -q HEAD || echo none-yet)"
  if [ -n "$(git -C "$TILING" status --porcelain -- . 2>/dev/null)" ]; then echo "dirty: true (changes under tiling/)"; else echo "dirty: false"; fi
else echo "commit: not-a-git-repo"; echo "dirty: unknown"; fi
echo "--- sysctl ---"
for k in machdep.cpu.brand_string hw.nperflevels hw.perflevel0.name hw.perflevel0.physicalcpu hw.perflevel0.logicalcpu \
         hw.perflevel1.name hw.perflevel1.physicalcpu hw.perflevel1.logicalcpu \
         hw.perflevel0.l1dcachesize hw.perflevel0.l2cachesize hw.perflevel1.l1dcachesize hw.perflevel1.l2cachesize \
         hw.cachelinesize hw.pagesize hw.memsize; do
  echo "$k: $(sysctl -n $k 2>/dev/null || echo unavailable)"
done
echo "--- power (pmset -g batt) ---"
pmset -g batt
echo "--- thermal (pmset -g therm) ---"
pmset -g therm
echo "--- sw_vers ---"
sw_vers
} > "$( [ "$OUT" = - ] && echo /dev/stdout || echo "$OUT" )" 2>&1
