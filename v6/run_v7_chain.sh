#!/usr/bin/env bash
# E/I titration then recurrence manipulation on the final v7 set.
# Release: python is taken from $PYTHON (default: python on PATH, e.g. the
# activated conda env); workers from $WORKERS (default 10).
set -u
cd "$(dirname "$0")/.."
PY="${PYTHON:-python}"
WORKERS="${WORKERS:-10}"
mkdir -p v6/logs
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for s in arm11_ei_v7 arm12_causal_v7; do
  echo "=== $(date '+%F %T') START $s"
  if nice -n 5 "$PY" "v6/v6_$s.py" --workers "$WORKERS" > "v6/logs/$s.log" 2>&1; then
    echo "=== $(date '+%F %T') OK $s"; touch "v6/logs/$s.done"
  else echo "=== $(date '+%F %T') FAIL $s"; fi
done
echo "=== $(date '+%F %T') CHAIN FINISHED"
