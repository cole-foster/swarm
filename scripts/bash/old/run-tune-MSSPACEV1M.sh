cd /users/cfoste18/data/cfoste18/swarm/swarm/build/scripts

# MARK: DATASET
DATASET_NAME="MSSPACEV1M"
echo "___________ OPTIMIZING FOR ${DATASET_NAME} _____________"
DATASET_PATH="/users/cfoste18/scratch/datasets/MSSPACEV1B/spacev1b_base.i8bin.crop_nb_1000000"
QUERY_PATH="/users/cfoste18/scratch/datasets/MSSPACEV1B/query.i8bin"
GT_PATH="/users/cfoste18/scratch/datasets/MSSPACEV1B/msspacev-gt-1M"


# MARK: >>> HNSW
GRAPH_NAME="HNSW"
echo "========================================================="
echo "___________ RUNNING FOR ${GRAPH_NAME} GRAPH _____________"
echo "========================================================="
OUT="/users/cfoste18/data/cfoste18/swarm/swarm/scripts/swarm-${DATASET_NAME}-${GRAPH_NAME}-res.log" 

GRAPH_PATH="/users/cfoste18/scratch/swarm/graphs/MSSPACEV1M-hnsw-M-24-e-800.graph"
./tune_swarm -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
  -m 1 2 3 4 5 6 8 16 32 -t 32 16 10 8 6 5 4 2 1 \
  --gn $GRAPH_NAME -G $GRAPH_PATH \
  2>&1 | tee -a $OUT

GRAPH_PATH="/users/cfoste18/scratch/swarm/graphs/MSSPACEV1M-hnsw-M-32-e-800.graph"
./tune_swarm -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
  -m 1 2 3 4 5 6 8 16 32 -t  32 16 10 8 6 5 4 2 1 \
  --gn $GRAPH_NAME -G $GRAPH_PATH \
  2>&1 | tee -a $OUT

GRAPH_PATH="/users/cfoste18/scratch/swarm/graphs/MSSPACEV1M-hnsw-M-48-e-800.graph"
./tune_swarm -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
  -m 1 2 3 4 5 6 8 16 32 -t  32 16 10 8 6 5 4 2 1 \
  --gn $GRAPH_NAME -G $GRAPH_PATH \
  2>&1 | tee -a $OUT

GRAPH_PATH="/users/cfoste18/scratch/swarm/graphs/MSSPACEV1M-hnsw-M-64-e-800.graph"
./tune_swarm -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
  -m 1 2 3 4 5 6 8 16 32 -t  32 16 10 8 6 5 4 2 1 \
  --gn $GRAPH_NAME -G $GRAPH_PATH \
  2>&1 | tee -a $OUT

GRAPH_PATH="/users/cfoste18/scratch/swarm/graphs/MSSPACEV1M-hnsw-M-80-e-800.graph"
./tune_swarm -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
  -m 1 2 3 4 5 6 8 16 32 -t  32 16 10 8 6 5 4 2 1 \
  --gn $GRAPH_NAME -G $GRAPH_PATH \
  2>&1 | tee -a $OUT


# MARK: >>> VAMANA
GRAPH_NAME="VAMANA"
echo "========================================================="
echo "___________ RUNNING FOR ${GRAPH_NAME} GRAPH _____________"
echo "========================================================="
OUT="/users/cfoste18/data/cfoste18/swarm/swarm/scripts/swarm-${DATASET_NAME}-${GRAPH_NAME}-res.log" 

GRAPH_PATH="/users/cfoste18/scratch/swarm/graphs/MSSPACEV1M-Vamana-R-32-L-256-a-1.2-two_pass-0.graph"
./tune_swarm -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
  -m 1 2 3 4 5 6 8 16 32 -t 32 16 10 8 6 5 4 2 1 \
  --gn $GRAPH_NAME -G $GRAPH_PATH \
  2>&1 | tee -a $OUT

GRAPH_PATH="/users/cfoste18/scratch/swarm/graphs/MSSPACEV1M-Vamana-R-48-L-256-a-1.2-two_pass-0.graph"
./tune_swarm -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
  -m 1 2 3 4 5 6 8 16 32 -t 32 16 10 8 6 5 4 2 1 \
  --gn $GRAPH_NAME -G $GRAPH_PATH \
  2>&1 | tee -a $OUT

GRAPH_PATH="/users/cfoste18/scratch/swarm/graphs/MSSPACEV1M-Vamana-R-64-L-256-a-1.2-two_pass-0.graph"
./tune_swarm -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
  -m 1 2 3 4 5 6 8 16 32 -t 32 16 10 8 6 5 4 2 1 \
  --gn $GRAPH_NAME -G $GRAPH_PATH \
  2>&1 | tee -a $OUT

GRAPH_PATH="/users/cfoste18/scratch/swarm/graphs/MSSPACEV1M-Vamana-R-80-L-256-a-1.2-two_pass-0.graph"
./tune_swarm -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
  -m 1 2 3 4 5 6 8 16 32 -t 32 16 10 8 6 5 4 2 1 \
  --gn $GRAPH_NAME -G $GRAPH_PATH \
  2>&1 | tee -a $OUT

GRAPH_PATH="/users/cfoste18/scratch/swarm/graphs/MSSPACEV1M-Vamana-R-96-L-256-a-1.2-two_pass-0.graph"
./tune_swarm -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
  -m 1 2 3 4 5 6 8 16 32 -t 32 16 10 8 6 5 4 2 1 \
  --gn $GRAPH_NAME -G $GRAPH_PATH \
  2>&1 | tee -a $OUT

  
# # MARK: >>> DEG
# GRAPH_NAME="DEG"
# echo "========================================================="
# echo "___________ RUNNING FOR ${GRAPH_NAME} GRAPH _____________"
# echo "========================================================="
# OUT="/users/cfoste18/data/cfoste18/swarm/swarm/scripts/swarm-${DATASET_NAME}-${GRAPH_NAME}-res.log" 


# GRAPH_PATH="/users/cfoste18/scratch/swarm/graphs/msspacev-1M-DEG-d-32.graph"
# ./tune_swarm -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 1 \
#   -m 1 -t 28 28 32 32 \
#   --gn $GRAPH_NAME -G $GRAPH_PATH \
#   2>&1 | tee -a $OUT

# ./tune_swarm -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 1 \
#   -m 2 -t 12 12 16 16 \
#   --gn $GRAPH_NAME -G $GRAPH_PATH \
#   2>&1 | tee -a $OUT

# ./tune_swarm -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 1 \
#   -m 4 -t 6 6 8 8 \
#   --gn $GRAPH_NAME -G $GRAPH_PATH \
#   2>&1 | tee -a $OUT


# GRAPH_PATH="/users/cfoste18/scratch/swarm/graphs/msspacev-1M-DEG-d-48.graph"
# ./tune_swarm -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 1 \
#   -m 1 -t 28 28 32 32 \
#   --gn $GRAPH_NAME -G $GRAPH_PATH \
#   2>&1 | tee -a $OUT

# ./tune_swarm -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 1 \
#   -m 2 -t 12 12 16 16 \
#   --gn $GRAPH_NAME -G $GRAPH_PATH \
#   2>&1 | tee -a $OUT

# ./tune_swarm -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 1 \
#   -m 4 -t 6 6 8 8 \
#   --gn $GRAPH_NAME -G $GRAPH_PATH \
#   2>&1 | tee -a $OUT


# GRAPH_PATH="/users/cfoste18/scratch/swarm/graphs/msspacev-1M-DEG-d-64.graph"
# ./tune_swarm -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 1 \
#   -m 1 -t 28 28 32 32 \
#   --gn $GRAPH_NAME -G $GRAPH_PATH \
#   2>&1 | tee -a $OUT

# ./tune_swarm -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 1 \
#   -m 2 -t 12 12 16 16 \
#   --gn $GRAPH_NAME -G $GRAPH_PATH \
#   2>&1 | tee -a $OUT

# ./tune_swarm -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 1 \
#   -m 4 -t 6 6 8 8 \
#   --gn $GRAPH_NAME -G $GRAPH_PATH \
#   2>&1 | tee -a $OUT


cd /users/cfoste18/data/cfoste18/swarm/swarm/scripts