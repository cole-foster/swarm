# Cole Foster 
# Script to produce results for two plots:
# (1) distance computations as a function of beam width for m=1,2,...,32
# (2) distance computations as a function of m, for beam width optimized to 99% recall@10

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

# MARK: VARY B
OUT="/users/cfoste18/data/cfoste18/swarm/swarm/out/swarm-swarm-starts-${DATASET_NAME}-${GRAPH_NAME}.log"

# MARK: CLOSE
./swarm_starts_swarm -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 -T 1000 \
  --gn $GRAPH_NAME -G $GRAPH_PATH \
  -m 1 -t 32 -a 0.99 -S 32 \
  --sb 1 --st 0 --stj 0 \
  2>&1 | tee -a $OUT

# ./swarm_starts_swarm -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 -T 1000 \
#   --gn $GRAPH_NAME -G $GRAPH_PATH \
#   -m 32 -t 1 -a 0.99 -S 32 \
#   --sb 1 --st 0 --stj 0 \
#   2>&1 | tee -a $OUT


B_VEC=(1 2 4)
D_VEC=(8 16 24 32 40 48 56 64 72 80 88 96)

# MARK: CLOSE
# ./swarm_starts_swarm -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 -T 1000 \
#   --gn $GRAPH_NAME -G $GRAPH_PATH \
#   -m 32 -t 1 -a 0.99 -S 32 \
#   --sb 1 --st 1 --stj 1 \
#   --bt "${B_VEC[@]}" --dt "${D_VEC[@]}"  \
#   --stt 0 \
#   2>&1 | tee -a $OUT

# # measuring recall of start nodes
# ./swarm_starts_swarm -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 32 -T 1000 \
#   --gn $GRAPH_NAME -G $GRAPH_PATH \
#   -m 32 -t 1 -a 0 -S 32 \
#   --sb 0 --st 1 --stj 1 \
#   --bt "${B_VEC[@]}" --dt "${D_VEC[@]}"  \
#   --stt 0 \
#   2>&1 | tee -a $OUT


# MARK: FAR
# ./swarm_starts_swarm -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 -T 1000 \
#   --gn $GRAPH_NAME -G $GRAPH_PATH \
#   -m 32 -t 1 -a 0.99 -S 32 \
#   --sb 1 --st 1 --stj 1 \
#   --bt "${B_VEC[@]}" --dt "${D_VEC[@]}"  \
#   --stt 1 \
#   2>&1 | tee -a $OUT

# # measuring recall of start nodes
# ./swarm_starts_swarm -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 32 -T 1000 \
#   --gn $GRAPH_NAME -G $GRAPH_PATH \
#   -m 32 -t 1 -a 0 -S 32 \
#   --sb 0 --st 1 --stj 1 \
#   --bt "${B_VEC[@]}" --dt "${D_VEC[@]}"  \
#   --stt 1 \
#   2>&1 | tee -a $OUT


# MARK: RANDOM
# ./swarm_starts_swarm -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 -T 1000 \
#   --gn $GRAPH_NAME -G $GRAPH_PATH \
#   -m 32 -t 1 -a 0.99 -S 32 \
#   --sb 1 --st 1 --stj 1 \
#   --bt "${B_VEC[@]}" --dt "${D_VEC[@]}"  \
#   --stt 2 \
#   2>&1 | tee -a $OUT

# # measuring recall of start nodes
# ./swarm_starts_swarm -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 32 -T 1000 \
#   --gn $GRAPH_NAME -G $GRAPH_PATH \
#   -m 32 -t 1 -a 0 -S 32 \
#   --sb 0 --st 1 --stj 1 \
#   --bt "${B_VEC[@]}" --dt "${D_VEC[@]}"  \
#   --stt 2 \
#   2>&1 | tee -a $OUT

cd /users/cfoste18/data/cfoste18/swarm/swarm/scripts/bash