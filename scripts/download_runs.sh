#!/usr/bin/env bash
# Download surface data for a list of DrivAerML runs from hf-mirror.
# Usage: bash download_runs.sh /data/aero_work/data run_4 run_22 ...
set -u
DATA_ROOT=${1:?data root}; shift
BASE="https://hf-mirror.com/datasets/neashton/drivaerml/resolve/main"

fetch_small() {
  local url="$1" out="$2" expect="$3"
  for t in 1 2 3 4 5; do
    curl -sL -m 40 -o "$out" "$url" || true
    if [ -s "$out" ] && head -c 64 "$out" | grep -q "$expect"; then
      return 0
    fi
    sleep $((t * 2))
  done
  echo "[WARN] failed small file $out" >&2
  return 1
}

download_one() {
  local id="$1"
  local d="$DATA_ROOT/run_${id}"
  mkdir -p "$d"
  local vtp="$d/boundary_${id}.vtp"
  if [ ! -s "$vtp" ] || [ "$(stat -c%s "$vtp")" -lt 400000000 ]; then
    curl -sL --retry 5 --retry-delay 3 -C - -m 2400 -o "$vtp" \
      "$BASE/run_${id}/boundary_${id}.vtp"
  fi
  local area="$d/boundary_cell_area_${id}.npy"
  if [ ! -s "$area" ] || [ "$(stat -c%s "$area")" -lt 20000000 ]; then
    curl -sL --retry 5 --retry-delay 3 -C - -m 600 -o "$area" \
      "$BASE/run_${id}/boundary_cell_area_${id}.npy"
  fi
  fetch_small "$BASE/run_${id}/geo_ref_${id}.csv" "$d/geo_ref_${id}.csv" "lRef"
  fetch_small "$BASE/run_${id}/force_mom_${id}.csv" "$d/force_mom_${id}.csv" "Cd"
  fetch_small "$BASE/run_${id}/force_mom_constref_${id}.csv" "$d/force_mom_constref_${id}.csv" "Cd"
  echo "[DONE] run_${id} $(du -sh "$d" | cut -f1)"
}

export -f download_one fetch_small
export DATA_ROOT BASE
printf '%s\n' "$@" | xargs -P 4 -I{} bash -c 'download_one "$@"' _ {}
echo ALL_DOWNLOADS_DONE
