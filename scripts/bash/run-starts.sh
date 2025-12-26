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
OUT="/users/cfoste18/data/cfoste18/swarm/swarm/scripts/swarm-starts-${DATASET_NAME}-${GRAPH_NAME}.log" 

# MARK: RAND
# ./tune_swarm -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
#   --gn $GRAPH_NAME -G $GRAPH_PATH \
#   -m 1 2 4 8 16 32 -t 32 16 8 4 2 1 --num_starts 1 \
#   2>&1 | tee -a $OUT

# ./tune_swarm -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
#   --gn $GRAPH_NAME -G $GRAPH_PATH \
#   -m 1 2 4 8 16 32 -t 32 16 8 4 2 1 --num_starts 2 \
#   2>&1 | tee -a $OUT

# ./tune_swarm -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
#   --gn $GRAPH_NAME -G $GRAPH_PATH \
#   -m 1 2 4 8 16 32 -t 32 16 8 4 2 1 --num_starts 4 \
#   2>&1 | tee -a $OUT

# ./tune_swarm -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
#   --gn $GRAPH_NAME -G $GRAPH_PATH \
#   -m 1 2 4 8 16 32 -t 32 16 8 4 2 1 --num_starts 8 \
#   2>&1 | tee -a $OUT

# ./tune_swarm -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
#   --gn $GRAPH_NAME -G $GRAPH_PATH \
#   -m 1 2 4 8 16 32 -t 32 16 8 4 2 1 --num_starts 16 \
#   2>&1 | tee -a $OUT

# ./tune_swarm -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
#   --gn $GRAPH_NAME -G $GRAPH_PATH \
#   -m 1 2 4 8 16 32 -t 32 16 8 4 2 1 --num_starts 32 \
#   2>&1 | tee -a $OUT

# ./tune_swarm -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
#   --gn $GRAPH_NAME -G $GRAPH_PATH \
#   -m 1 2 4 8 16 32 -t 32 16 8 4 2 1 --num_starts 64 \
#   2>&1 | tee -a $OUT

# ./tune_swarm -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
#   --gn $GRAPH_NAME -G $GRAPH_PATH \
#   -m 1 2 4 8 16 32 -t 32 16 8 4 2 1 --num_starts 128 \
#   2>&1 | tee -a $OUT

# ./tune_swarm -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
#   --gn $GRAPH_NAME -G $GRAPH_PATH \
#   -m 1 2 4 8 16 32 -t 32 16 8 4 2 1 --num_starts 256 \
#   2>&1 | tee -a $OUT

# ./tune_swarm -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
#   --gn $GRAPH_NAME -G $GRAPH_PATH \
#   -m 1 2 4 8 16 32 -t 32 16 8 4 2 1 --num_starts 512 \
#   2>&1 | tee -a $OUT

# ./tune_swarm -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
#   --gn $GRAPH_NAME -G $GRAPH_PATH \
#   -m 1 2 4 8 16 32 -t 32 16 8 4 2 1 --num_starts 1024 \
#   2>&1 | tee -a $OUT

# ./tune_swarm -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
#   --gn $GRAPH_NAME -G $GRAPH_PATH \
#   -m 1 2 4 8 16 32 -t 32 16 8 4 2 1 --num_starts 2048 \
#   2>&1 | tee -a $OUT

# ./tune_swarm -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
#   --gn $GRAPH_NAME -G $GRAPH_PATH \
#   -m 1 2 4 8 16 32 -t 32 16 8 4 2 1 --num_starts 4096 \
#   2>&1 | tee -a $OUT

# ./tune_swarm -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
#   --gn $GRAPH_NAME -G $GRAPH_PATH \
#   -m 1 2 4 8 16 32 -t 32 16 8 4 2 1 --num_starts 8192 \
#   2>&1 | tee -a $OUT

# ./tune_swarm -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
#   --gn $GRAPH_NAME -G $GRAPH_PATH \
#   -m 1 2 4 8 16 32 -t 32 16 8 4 2 1 --num_starts 16384 \
#   2>&1 | tee -a $OUT

# ./tune_swarm -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
#   --gn $GRAPH_NAME -G $GRAPH_PATH \
#   -m 1 2 4 8 16 -t 32 16 8 4 2 --num_starts 32768 \
#   2>&1 | tee -a $OUT

# ./tune_swarm -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
#   --gn $GRAPH_NAME -G $GRAPH_PATH \
#   -m 1 2 4 8 -t 32 16 8 4 --num_starts 65536 \
#   2>&1 | tee -a $OUT

# ./tune_swarm -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
#   --gn $GRAPH_NAME -G $GRAPH_PATH \
#   -m 1 2 4 -t 32 16 8 --num_starts 131072 \
#   2>&1 | tee -a $OUT

# ./tune_swarm -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
#   --gn $GRAPH_NAME -G $GRAPH_PATH \
#   -m 1 2 -t 32 16 --num_starts 262144 \
#   2>&1 | tee -a $OUT

# ./tune_swarm -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
#   --gn $GRAPH_NAME -G $GRAPH_PATH \
#   -m 1 -t 32 --num_starts 524288 \
#   2>&1 | tee -a $OUT


# MARK: FIXED
# ./swarm_starts -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
#   --gn $GRAPH_NAME -G $GRAPH_PATH \
#   -m 1 2 4 8 16 32 -t 32 16 8 4 2 1 --st r --num_starts 1 \
#   2>&1 | tee -a $OUT

# MARK: HUBS
./swarm_starts -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
  --gn $GRAPH_NAME -G $GRAPH_PATH \
  -m 1 2 4 8 16 32 -t 32 16 8 4 2 1 --st h \
  2>&1 | tee -a $OUT

# MARK: REACHABILITY
./swarm_starts -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
  --gn $GRAPH_NAME -G $GRAPH_PATH \
  -m 1 2 4 8 16 32 -t 32 16 8 4 2 1 --st s \
  2>&1 | tee -a $OUT

cd /users/cfoste18/data/cfoste18/swarm/swarm/scripts/bash