cd /users/cfoste18/data/cfoste18/swarm/swarm/build/scripts

# MARK: DATASET
DATASET_NAME="MSSPACEV1M"
echo "___________ OPTIMIZING FOR ${DATASET_NAME} _____________"
DATASET_PATH="/users/cfoste18/scratch/datasets/MSSPACEV1B/spacev1b_base.i8bin.crop_nb_1000000"
QUERY_PATH="/users/cfoste18/scratch/datasets/MSSPACEV1B/query.i8bin"
GT_PATH="/users/cfoste18/scratch/datasets/MSSPACEV1B/msspacev-gt-1M"

# MARK: >>> VAMANA
GRAPH_NAME="VAMANA"
echo "========================================================="
echo "___________ RUNNING FOR ${GRAPH_NAME} GRAPH _____________"
echo "========================================================="
OUT="/users/cfoste18/data/cfoste18/swarm/swarm/scripts/swarm-workers-beam-${DATASET_NAME}-${GRAPH_NAME}.log" 

GRAPH_PATH="/users/cfoste18/scratch/swarm/graphs/MSSPACEV1M-Vamana-R-96-L-256-a-1.2-two_pass-0.graph"

# ./swarm_metrics -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
#   -m 1 -t 32 -b 1 2 4 8 16 32 64 128 256 512 1024 \
#   --gn $GRAPH_NAME -G $GRAPH_PATH \
#   2>&1 | tee -a $OUT

# ./swarm_metrics -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
#   -m 2 -t 16 -b 1 2 4 8 16 32 64 128 256 512 1024 \
#   --gn $GRAPH_NAME -G $GRAPH_PATH \
#   2>&1 | tee -a $OUT

# ./swarm_metrics -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
#   -m 4 -t 8 -b 1 2 4 8 16 32 64 128 256 512 1024 \
#   --gn $GRAPH_NAME -G $GRAPH_PATH \
#   2>&1 | tee -a $OUT

# ./swarm_metrics -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
#   -m 8 -t 4 -b 1 2 4 8 16 32 64 128 256 512 1024 \
#   --gn $GRAPH_NAME -G $GRAPH_PATH \
#   2>&1 | tee -a $OUT

# ./swarm_metrics -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
#   -m 16 -t 2 -b 1 2 4 8 16 32 64 128 256 512 1024 \
#   --gn $GRAPH_NAME -G $GRAPH_PATH \
#   2>&1 | tee -a $OUT

# ./swarm_metrics -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
#   -m 32 -t 1 -b 1 2 4 8 16 32 64 128 256 512 1024 \
#   --gn $GRAPH_NAME -G $GRAPH_PATH \
#   2>&1 | tee -a $OUT

# ./swarm_metrics -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
#   -m 64 -t 1 -b 1 2 4 8 16 32 64 128 256 512 1024 \
#   --gn $GRAPH_NAME -G $GRAPH_PATH \
#   2>&1 | tee -a $OUT

./swarm_metrics -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
  -m 128 -t 1 -b 1 2 4 8 16 32 64 128 256 \
  --gn $GRAPH_NAME -G $GRAPH_PATH \
  2>&1 | tee -a $OUT

./swarm_metrics -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
  -m 256 -t 1 -b 1 2 4 8 16 32 64 128 256 512 1024 \
  --gn $GRAPH_NAME -G $GRAPH_PATH \
  2>&1 | tee -a $OUT

cd /users/cfoste18/data/cfoste18/swarm/swarm/scripts