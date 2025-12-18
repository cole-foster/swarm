cd /users/cfoste18/data/cfoste18/swarm/swarm/build/scripts

# MARK: DATASET
DATASET_NAME="MSSPACEV1M"
echo "___________ OPTIMIZING FOR ${DATASET_NAME} _____________"
DATASET_PATH="/users/cfoste18/scratch/datasets/MSSPACEV1B/spacev1b_base.i8bin.crop_nb_1000000"
QUERY_PATH="/users/cfoste18/scratch/datasets/MSSPACEV1B/query.i8bin"
GT_PATH="/users/cfoste18/scratch/datasets/MSSPACEV1B/msspacev-gt-1M"

# MARK: GRAPH
GRAPH_NAME="VAMANA"
echo "========================================================="
echo "___________ RUNNING FOR ${GRAPH_NAME} GRAPH _____________"
echo "========================================================="
GRAPH_PATH="/users/cfoste18/scratch/swarm/graphs/MSSPACEV1M-Vamana-R-96-L-256-a-1.2-two_pass-0.graph"

# MARK: >>> LIST TYPE
OUT="/users/cfoste18/data/cfoste18/swarm/swarm/scripts/swarm-${DATASET_NAME}-${GRAPH_NAME}-list-type.log" 
# ./tune_swarm -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
#   -s i -a 0.99 \
#   -m 1 2 4 8 16 32 -t 32 16 8 4 2 1 \
#   --gn $GRAPH_NAME -G $GRAPH_PATH \
#   2>&1 | tee -a $OUT

# ./tune_swarm -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
#   -s e -a 0.99 \
#   -m 1 2 4 8 16 32 -t 32 16 8 4 2 1 \
#   --gn $GRAPH_NAME -G $GRAPH_PATH \
#   2>&1 | tee -a $OUT

# ./tune_swarm -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
#   -s v -a 0.99 \
#   -m 1 2 4 8 16 32 -t 32 16 8 4 2 1 \
#   --gn $GRAPH_NAME -G $GRAPH_PATH \
#   2>&1 | tee -a $OUT


# ./swarm_metrics -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
#   -s i \
#   -m 1 2 4 8 16 32 -t 1 1 1 1 1 1 -b 130 130 123 114 100 71 \
#   --gn $GRAPH_NAME -G $GRAPH_PATH \
#   2>&1 | tee -a $OUT

# ./swarm_metrics -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
#   -s e \
#   -m 1 2 4 8 16 32 -t 1 1 1 1 1 1 -b 130 98 63 35 16 6 \
#   --gn $GRAPH_NAME -G $GRAPH_PATH \
#   2>&1 | tee -a $OUT

./swarm_metrics -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
  -s e \
  -m 16 -t 1 -b 16 \
  --gn $GRAPH_NAME -G $GRAPH_PATH \
  2>&1 | tee -a $OUT

# ./swarm_metrics -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
#   -s v \
#   -m 1 2 4 8 16 32 -t 1 1 1 1 1 1 -b 130 63 30 15 7 4 \
#   --gn $GRAPH_NAME -G $GRAPH_PATH \
#   2>&1 | tee -a $OUT



cd /users/cfoste18/data/cfoste18/swarm/swarm/scripts