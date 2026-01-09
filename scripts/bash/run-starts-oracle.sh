cd /users/cfoste18/data/cfoste18/swarm/swarm/build/scripts

DATASET_NAME="MSSPACEV1M"
echo "========================================================="
echo "__________ RUNNING FOR DATASET=${DATASET_NAME} __________"
echo "========================================================="
DATASET_PATH="/users/cfoste18/scratch/datasets/MSSPACEV1B/spacev1b_base.i8bin.crop_nb_1000000"
QUERY_PATH="/users/cfoste18/scratch/datasets/MSSPACEV1B/query.i8bin"
GT_PATH="/users/cfoste18/scratch/datasets/MSSPACEV1B/msspacev-gt-1M"

GRAPH_NAME="VAMANA"
echo "========================================================="
echo "___________ RUNNING FOR ${GRAPH_NAME} GRAPH _____________"
echo "========================================================="
GRAPH_PATH="/users/cfoste18/scratch/swarm/graphs/MSSPACEV1M-Vamana-R-96-L-256-a-1.2-two_pass-0.graph"

# MARK: DISJOINT
OUT="/users/cfoste18/data/cfoste18/swarm/swarm/out/swarm-oracle-${DATASET_NAME}-${GRAPH_NAME}.log"

SUBSET_SIZE_VEC=(1 2 4 8 16 32 64 128 256 512 1024 2048 4096 8192 16384 32768 65536 131072 262144 524288 1000000)

# ./swarm_oracle -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
#   --gn $GRAPH_NAME -G $GRAPH_PATH \
#   -S "${SUBSET_SIZE_VEC[@]}" \
#   -m 1 -t 32 \
#   2>&1 | tee -a $OUT

./swarm_oracle -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
  --gn $GRAPH_NAME -G $GRAPH_PATH \
  -S 262144 524288 1000000 \
  -m 2 -t 16 \
  2>&1 | tee -a $OUT

./swarm_oracle -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
  --gn $GRAPH_NAME -G $GRAPH_PATH \
  -S "${SUBSET_SIZE_VEC[@]}" \
  -m 4 -t 8 \
  2>&1 | tee -a $OUT

./swarm_oracle -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
  --gn $GRAPH_NAME -G $GRAPH_PATH \
  -S "${SUBSET_SIZE_VEC[@]}" \
  -m 8 -t 4 \
  2>&1 | tee -a $OUT

./swarm_oracle -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
  --gn $GRAPH_NAME -G $GRAPH_PATH \
  -S "${SUBSET_SIZE_VEC[@]}" \
  -m 16 -t 2 \
  2>&1 | tee -a $OUT

./swarm_oracle -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
  --gn $GRAPH_NAME -G $GRAPH_PATH \
  -S "${SUBSET_SIZE_VEC[@]}" \
  -m 32 -t 1 \
  2>&1 | tee -a $OUT

cd /users/cfoste18/data/cfoste18/swarm/swarm/scripts/bash