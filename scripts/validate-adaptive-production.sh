#!/usr/bin/env bash

set -Eeo pipefail
trap 'status=$?; printf "validation failed at line %s (exit status %s)\n" "$LINENO" "$status" >&2; exit "$status"' ERR

if [[ $# -ne 3 ]]; then
  printf 'Usage: %s EXECUTABLE production|reference OUTPUT_DIR\n' "${0##*/}" >&2
  exit 2
fi

executable=$1
flavor=$2
output_dir=$3
if [[ "$flavor" != production && "$flavor" != reference ]]; then
  printf 'Flavor must be production or reference\n' >&2
  exit 2
fi

data_dir=${DATA_DIR:-/users/cfoste18/data/cfoste18/datasets}
graph_dir=${GRAPH_DIR:-/users/cfoste18/data/cfoste18/swarm/graphs}
num_queries=${NUM_QUERIES:-10000}
fixed_gamma=${FIXED_GAMMA:-0.2}
mkdir -p "$output_dir"
output_dir="${output_dir%/}/"

common_args=(
  -D MSSPACEV10M
  -P "$data_dir/MSSPACEV1B/spacev1b_base.i8bin.crop_nb_10000000"
  -Q "$data_dir/MSSPACEV1B/query.i8bin"
  --gt_path "$data_dir/MSSPACEV1B/msspacev-gt-10M"
  --data_type int8
  --space L2
  --gn VAMANA
  -G "$graph_dir/MSSPACEV10M-Vamana-R-64-L-128-a-1.1-two_pass-1.graph"
  -T "$num_queries"
  -k 10
  -o "$output_dir"
)

reference_threshold_args=()
if [[ "$flavor" == reference ]]; then
  reference_threshold_args=(--threshold_mode MIN_K)
fi

run_one() {
  local workers=$1
  local phase=$2
  local recall=$3
  local stealing=$4
  local teams
  case "$workers" in
    12) teams=4 ;;
    24) teams=2 ;;
    *)
      printf 'Unsupported worker count: %s\n' "$workers" >&2
      return 2
      ;;
  esac
  local method="${flavor}-${phase}-${workers}w-ws-${stealing}"
  local args=("${common_args[@]}" -m "$workers" -t "$teams" --method "$method"
              --gamma "$fixed_gamma" -a "$recall"
              "${reference_threshold_args[@]}")
  if [[ "$stealing" == on ]]; then
    args+=(--work_stealing)
    if [[ "$flavor" == reference ]]; then
      args+=(--work_stealing_policy ELIGIBLE --idle_threshold_mode ACTIVE)
    fi
  fi
  "$executable" "${args[@]}"
}

# Fixed gamma comes first so algorithm changes are separated from retuning.
for workers in 12 24; do
  run_one "$workers" fixed-gamma 0 off
  run_one "$workers" fixed-gamma 0 on
done

# Then compare at the recall levels recorded for experimental commit 123d78f.
run_one 12 matched-recall 0.98996 off
run_one 12 matched-recall 0.98996 on
run_one 24 matched-recall 0.99018 off
run_one 24 matched-recall 0.99018 on
