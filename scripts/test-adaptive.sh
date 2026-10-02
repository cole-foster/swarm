#!/usr/bin/env bash

# Preserve the exit status of run_swarm when its output is piped through
# tee. Without pipefail, a killed search process would be reported as success.
set -Eeo pipefail
trap 'status=$?; printf "test-adaptive.sh failed at line %s (exit status %s)\n" "$LINENO" "$status" >&2; exit "$status"' ERR

# paths
DATA_DIR="/users/cfoste18/data/cfoste18/datasets/"
GRAPH_DIR="/users/cfoste18/data/cfoste18/swarm/graphs/"
RESULTS_DIR="/users/cfoste18/data/cfoste18/swarm/results/9-22/adaptive/"
LOG_DIR="/users/cfoste18/data/cfoste18/swarm/logs/"
mkdir -p "$RESULTS_DIR" "$LOG_DIR"

SCRIPT_DIR="/users/cfoste18/data/cfoste18/swarm/swarm/build/scripts"
EXECUTABLE="./run_swarm"

usage() {
  printf 'Usage: %s [DATASET]\n' "${0##*/}"
  printf '\n'
  printf 'DATASET defaults to DEEP10M and may be one of:\n'
  printf '  DEEP10M SIFT10M MSSPACEV10M\n'
  printf '  TEXT2IMAGE10M MSMARCO10M YFCC10M\n'
}
if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  usage
  exit 0
fi

# MARK: SEARCH PARAMS
DATASET_NAME="${1:-MSSPACEV10M}"
GRAPH_NAME="VAMANA"
K=10
NUM_WORKERS=48
NUM_TEAMS=1
NUM_QUERIES=10000
GAMMA_VEC=(0.0 0.05 0.1 0.15 0.2 0.25 0.3 0.35 0.4 0.45 0.5)
THRESHOLD_MODES=(OWN_K MIN_K MAX_KW BEST RANK EXACT)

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
OUT="${LOG_DIR}swarm-adaptive-${DATASET_NAME}.log"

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
  -a 0
  -m "$NUM_WORKERS"
  -t "$NUM_TEAMS"
  -o "$RESULTS_DIR"
  --vec_g "${GAMMA_VEC[@]}"
)

# MARK: RUN
printf '=========================================================\n'
printf '__________ RUNNING ADAPTIVE SWARM FOR %s __________\n' "$DATASET_NAME"
printf '=========================================================\n'
cd "$SCRIPT_DIR"
for threshold_mode in "${THRESHOLD_MODES[@]}"; do
  printf '\nThreshold mode: %s\n' "$threshold_mode" | tee -a "$OUT"
  "$EXECUTABLE" "${SEARCH_ARGS[@]}" --method "SWARM-ADAPTIVE-${threshold_mode}" \
    --threshold_mode "$threshold_mode" 2>&1 | tee -a "$OUT"
done
