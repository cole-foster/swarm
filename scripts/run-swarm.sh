#!/usr/bin/env bash

# Preserve the exit status of search-vamana when its output is piped through
# tee. Without pipefail, a killed search process would be reported as success.
set -Eeo pipefail
trap 'status=$?; printf "run-parlay.sh failed at line %s (exit status %s)\n" "$LINENO" "$status" >&2; exit "$status"' ERR

# paths
DATA_DIR="/users/cfoste18/data/cfoste18/datasets/"
GRAPH_DIR="/users/cfoste18/data/cfoste18/swarm/graphs/"
RESULTS_DIR="/users/cfoste18/data/cfoste18/swarm/results/10-6/"
LOG_DIR="/users/cfoste18/data/cfoste18/swarm/logs/"

SCRIPT_DIR="/users/cfoste18/data/cfoste18/swarm/swarm/build-release/scripts/"
EXECUTABLE="./run_swarm"

usage() {
  printf 'Usage: %s [DATASET] [K]\n' "${0##*/}"
  printf '\n'
  printf 'DATASET defaults to MSSPACEV10M and may be one of:\n'
  printf '  DEEP10M SIFT10M MSSPACEV10M\n'
  printf '  TEXT2IMAGE10M MSMARCO10M YFCC10M\n'
}
if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  usage
  exit 0
fi

# MARK: SEARCH PARAMS
DATASET_NAME="${1:-MSSPACEV10M}"
NUM_QUERIES=10000
K="${2:-10}"
GRAPH_NAME="VAMANA"

# RECALL_VEC=(0.5 0.6 0.7 0.8 0.85 0.90 0.925 0.95 0.96 0.97 0.98 0.99 0.9925 0.995)
RECALL_VEC=(0.99)
WORKERS_VEC=(1 2 3 4 6 8 12 16 24 48)
TEAM_VEC=(48 24 16 12 8 6 4 3 2 1)

# 24-core (single numa node)
# RECALL_VEC=(0.99)
# NUM_THREADS=24
# WORKERS_VEC=(1 2 3 4 6 8 16 24)
# TEAM_VEC=(24 12 8 6 4 3 2 1)
START_BEAM_WIDTH=4
# Values in (0, 1] enable adaptive tuning and serve as the initial probe. The
# optimizer doubles this value only when needed; target recall 0 uses it
# directly. Leave empty to use the fixed beam-width recall tuner.
# GAMMA=""
GAMMA=""
# Adaptive swarm bound: OWN_K, MIN_K, MAX_KW, BEST, RANK, or EXACT.
# THRESHOLD_MODE="EXACT"

# Leave empty to optimize beam width for RECALL_VEC. When populated, this must
# contain one beam width for each corresponding WORKERS_VEC/TEAM_VEC entry.
# Fixed widths bypass optimization; each target-recall label repeats the same
# fixed configurations, so normally use a single RECALL_VEC value in this mode.
# BEAM_VEC=(334 153 99 71 45 33 21 15 11 6) # for BAREBONES

# BEAM_VEC=(334 151 99 70 44 33 21 15 11 6)
# BEAM_VEC=(305 130 81 55 38 26 17 12 8 4)

# MARK: DATASET
case "$DATASET_NAME" in
  DEEP10M)
    DATASET_PATH="${DATA_DIR}deep1b/base.1B.fbin.crop_nb_10000000"
    QUERY_PATH="${DATA_DIR}deep1b/query.public.10K.fbin"
    GT_PATH="${DATA_DIR}deep1b/deep-10M"
    GRAPH_PATH="${GRAPH_DIR}DEEP10M-Vamana-R-64-L-128-a-1.05-two_pass-1.graph"
    DATA_TYPE="float"
    SPACE="L2"
    ;;
  SIFT10M)
    DATASET_PATH="${DATA_DIR}bigann/base.1B.u8bin.crop_nb_10000000"
    QUERY_PATH="${DATA_DIR}bigann/query.public.10K.u8bin"
    GT_PATH="${DATA_DIR}bigann/bigann-10M"
    GRAPH_PATH="${GRAPH_DIR}SIFT10M-Vamana-R-64-L-128-a-1.15-two_pass-1.graph"
    DATA_TYPE="uint8"
    SPACE="L2"
    ;;
  MSSPACEV10M)
    DATASET_PATH="${DATA_DIR}MSSPACEV1B/spacev1b_base.i8bin.crop_nb_10000000"
    QUERY_PATH="${DATA_DIR}MSSPACEV1B/query.i8bin"
    GT_PATH="${DATA_DIR}MSSPACEV1B/msspacev-gt-10M"
    GRAPH_PATH="${GRAPH_DIR}MSSPACEV10M-Vamana-R-64-L-128-a-1.1-two_pass-1.graph"
    DATA_TYPE="int8"
    SPACE="L2"
    ;;
  TEXT2IMAGE10M)
    DATASET_PATH="${DATA_DIR}text2image1B/base.1B.fbin.crop_nb_10000000"
    QUERY_PATH="${DATA_DIR}text2image1B/query.public.100K.fbin"
    GT_PATH="${DATA_DIR}text2image1B/text2image-10M"
    GRAPH_PATH="${GRAPH_DIR}TEXT2IMAGE10M-Vamana-R-100-L-200-a-1-two_pass-1.graph"
    DATA_TYPE="float"
    SPACE="IP"
    ;;
  MSMARCO10M)
    DATASET_PATH="${DATA_DIR}msmarco_websearch/vectors.bin.crop_nb_10000000"
    QUERY_PATH="${DATA_DIR}msmarco_websearch/query.bin"
    GT_PATH="${DATA_DIR}msmarco_websearch/msmarco-10M-gt100"
    GRAPH_PATH="${GRAPH_DIR}MSMARCO10M-Vamana-R-64-L-128-a-1-two_pass-0.graph"
    DATA_TYPE="float"
    SPACE="IP"
    ;;
  YFCC10M)
    DATASET_PATH="${DATA_DIR}YFCC100MImages/yfcc100m_vecs_sampled_10m.fbin.crop_nb_10000000"
    QUERY_PATH="${DATA_DIR}YFCC100MImages/yfcc100m_query_vecs.fbin"
    GT_PATH="${DATA_DIR}YFCC100MImages/yfcc100m_query_gt100_sampled_10m.bin"
    GRAPH_PATH="${GRAPH_DIR}YFCC10M-Vamana-R-64-L-128-a-1.1-two_pass-1.graph"
    DATA_TYPE="float"
    SPACE="L2"
    ;;
  *)
    printf 'Unsupported dataset: %s\n\n' "$DATASET_NAME" >&2
    usage >&2
    exit 2
    ;;
esac

# MARK: OUTPUT
mkdir -p "$RESULTS_DIR" "$LOG_DIR"
OUT="${LOG_DIR}swarm-${DATASET_NAME}.log"

SEARCH_ARGS=(
  -D "$DATASET_NAME"
  -P "$DATASET_PATH"
  -Q "$QUERY_PATH"
  -T "$NUM_QUERIES"
  --data_type "$DATA_TYPE"
  --space "$SPACE"
  --gt_path "$GT_PATH"
  --gn "$GRAPH_NAME"
  -G "$GRAPH_PATH"
  -k "$K"
  -a "${RECALL_VEC[@]}"
  --method "SWARM-BARE"
  -m "${WORKERS_VEC[@]}"
  -t "${TEAM_VEC[@]}"
  -b "$START_BEAM_WIDTH"
  -o "$RESULTS_DIR"
  --work_stealing
)

if (( ${#BEAM_VEC[@]} > 0 )); then
  SEARCH_ARGS+=(--vec_b "${BEAM_VEC[@]}")
fi
if [[ -n "$GAMMA" ]]; then
  SEARCH_ARGS+=(--gamma "$GAMMA") # --threshold_mode "$THRESHOLD_MODE")
fi

# MARK: RUN
printf '=========================================================\n'
printf '__________ RUNNING SWARM SEARCH FOR %s __________\n' "$DATASET_NAME"
printf '=========================================================\n'
cd "$SCRIPT_DIR"

"$EXECUTABLE" "${SEARCH_ARGS[@]}" 2>&1 | tee -a "$OUT"
