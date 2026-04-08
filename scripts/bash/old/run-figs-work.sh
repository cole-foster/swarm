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
OUT="/users/cfoste18/data/cfoste18/swarm/swarm/out/swarm-work-vary-b-${DATASET_NAME}-${GRAPH_NAME}.log"

./swarm_main -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
  --gn $GRAPH_NAME -G $GRAPH_PATH \
  -m 1 -t 32 \
  -b 1 2 4 8 16 32 64 128 \
  2>&1 | tee -a $OUT

./swarm_main -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
  --gn $GRAPH_NAME -G $GRAPH_PATH \
  -m 2 -t 16 \
  -b 1 2 4 8 16 32 64 128 \
  2>&1 | tee -a $OUT

./swarm_main -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
  --gn $GRAPH_NAME -G $GRAPH_PATH \
  -m 4 -t 8 \
  -b 1 2 4 8 16 32 64 128 \
  2>&1 | tee -a $OUT

./swarm_main -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
  --gn $GRAPH_NAME -G $GRAPH_PATH \
  -m 8 -t 4 \
  -b 1 2 4 8 16 32 64 128 \
  2>&1 | tee -a $OUT

./swarm_main -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
  --gn $GRAPH_NAME -G $GRAPH_PATH \
  -m 16 -t 2 \
  -b 1 2 4 8 16 32 64 128 \
  2>&1 | tee -a $OUT

./swarm_main -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
  --gn $GRAPH_NAME -G $GRAPH_PATH \
  -m 32 -t 1 \
  -b 1 2 4 8 16 32 64 128 \
  2>&1 | tee -a $OUT

# MARK: OPT B
OUT="/users/cfoste18/data/cfoste18/swarm/swarm/out/swarm-work-opt-b-${DATASET_NAME}-${GRAPH_NAME}.log"

./swarm_main -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
  --gn $GRAPH_NAME -G $GRAPH_PATH \
  -m 1 -t 32 \
  -b 4 -a 0.99 \
  2>&1 | tee -a $OUT

./swarm_main -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
  --gn $GRAPH_NAME -G $GRAPH_PATH \
  -m 2 -t 16 \
  -b 4 -a 0.99 \
  2>&1 | tee -a $OUT

./swarm_main -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
  --gn $GRAPH_NAME -G $GRAPH_PATH \
  -m 4 -t 8 \
  -b 4 -a 0.99 \
  2>&1 | tee -a $OUT

./swarm_main -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
  --gn $GRAPH_NAME -G $GRAPH_PATH \
  -m 8 -t 4 \
  -b 4 -a 0.99 \
  2>&1 | tee -a $OUT

./swarm_main -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
  --gn $GRAPH_NAME -G $GRAPH_PATH \
  -m 16 -t 2 \
  -b 4 -a 0.99 \
  2>&1 | tee -a $OUT

./swarm_main -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
  --gn $GRAPH_NAME -G $GRAPH_PATH \
  -m 32 -t 1 \
  -b 4 -a 0.99 \
  2>&1 | tee -a $OUT

cd /users/cfoste18/data/cfoste18/swarm/swarm/scripts/bash