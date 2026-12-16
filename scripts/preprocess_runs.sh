#!/usr/bin/env bash
# Preprocess downloaded DrivAerML runs into GeoPT-style 70k-sample arrays.
# Usage: bash preprocess_runs.sh /data/aero_work [run_ids...]
set -u
ROOT=${1:-/data/aero_work}; shift
IDS=${*:-"39 49 85 115 186 220 277 357 412 455 477 4 22 56 109 11 12 19 20"}
one() {
  local id=$1
  local d="$ROOT/data/run_${id}"
  if [ -f "$ROOT/data_np/meta_${id}.json" ]; then echo "[SKIP] run_${id}"; return 0; fi
  if [ ! -s "$d/boundary_${id}.vtp" ] || [ "$(stat -c%s "$d/boundary_${id}.vtp")" -lt 400000000 ]; then
    echo "[WAIT] run_${id} vtp incomplete"; return 1
  fi
  echo "[PREP] run_${id} $(date +%T)"
  python "$ROOT/prep_drivaer.py" --run-dir "$d" --run-id "$id" --out "$ROOT/data_np" --n-samples 70000 \
    > "$ROOT/data_np/log_${id}.txt" 2>&1 && echo "[OK] run_${id}" || { echo "[FAIL] run_${id}"; tail -3 "$ROOT/data_np/log_${id}.txt"; }
}
export -f one
export ROOT
printf '%s\n' $IDS | xargs -P 2 -I{} bash -c 'one "$@"' _ {}
echo PREPROCESS_BATCH_DONE
