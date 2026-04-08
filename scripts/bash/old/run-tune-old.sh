cd /users/cfoste18/data/cfoste18/swarm/swarm/build/scripts

#==========================================================================================
# MARK: MSSPACEV1M
#==========================================================================================
DATASET_NAME="MSSPACEV1M"
echo "___________ RUNNING HNSW ON ${DATASET_NAME} _____________"
DATASET_PATH="/users/cfoste18/scratch/datasets/MSSPACEV1B/spacev1b_base.i8bin.crop_nb_1000000"
QUERY_PATH="/users/cfoste18/scratch/datasets/MSSPACEV1B/query.i8bin"
GT_PATH="/users/cfoste18/scratch/datasets/MSSPACEV1B/msspacev-gt-1M"


# MARK: >>> HNSW
GRAPH_NAME="HNSW"
OUT="/users/cfoste18/data/cfoste18/swarm/swarm/scripts/swarm-${DATASET_NAME}-${GRAPH_NAME}-res.log" 

GRAPH_PATH="/users/cfoste18/scratch/swarm/graphs/MSSPACEV1M-hnsw-M-24-e-800.graph"
./tune_swarm -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 1 \
  -m 1 -t 28 28 32 32 \
  --gn $GRAPH_NAME -G $GRAPH_PATH \
  2>&1 | tee -a $OUT

./tune_swarm -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 1 \
  -m 2 -t 12 12 16 16 \
  --gn $GRAPH_NAME -G $GRAPH_PATH \
  2>&1 | tee -a $OUT

./tune_swarm -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 1 \
  -m 4 -t 6 6 8 8 \
  --gn $GRAPH_NAME -G $GRAPH_PATH \
  2>&1 | tee -a $OUT


GRAPH_PATH="/users/cfoste18/scratch/swarm/graphs/MSSPACEV1M-hnsw-M-32-e-800.graph"
./tune_swarm -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 1 \
  -m 1 -t 28 28 32 32 \
  --gn $GRAPH_NAME -G $GRAPH_PATH \
  2>&1 | tee -a $OUT

./tune_swarm -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 1 \
  -m 2 -t 12 12 16 16 \
  --gn $GRAPH_NAME -G $GRAPH_PATH \
  2>&1 | tee -a $OUT

./tune_swarm -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 1 \
  -m 4 -t 6 6 8 8 \
  --gn $GRAPH_NAME -G $GRAPH_PATH \
  2>&1 | tee -a $OUT

GRAPH_PATH="/users/cfoste18/scratch/swarm/graphs/MSSPACEV1M-hnsw-M-48-e-800.graph"
./tune_swarm -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 1 \
  -m 1 -t 28 28 32 32 \
  --gn $GRAPH_NAME -G $GRAPH_PATH \
  2>&1 | tee -a $OUT

./tune_swarm -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 1 \
  -m 2 -t 12 12 16 16 \
  --gn $GRAPH_NAME -G $GRAPH_PATH \
  2>&1 | tee -a $OUT

./tune_swarm -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 1 \
  -m 4 -t 6 6 8 8 \
  --gn $GRAPH_NAME -G $GRAPH_PATH \
  2>&1 | tee -a $OUT

GRAPH_PATH="/users/cfoste18/scratch/swarm/graphs/MSSPACEV1M-hnsw-M-64-e-800.graph"
./tune_swarm -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 1 \
  -m 1 -t 28 28 32 32 \
  --gn $GRAPH_NAME -G $GRAPH_PATH \
  2>&1 | tee -a $OUT

./tune_swarm -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 1 \
  -m 2 -t 12 12 16 16 \
  --gn $GRAPH_NAME -G $GRAPH_PATH \
  2>&1 | tee -a $OUT

./tune_swarm -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 1 \
  -m 4 -t 6 6 8 8 \
  --gn $GRAPH_NAME -G $GRAPH_PATH \
  2>&1 | tee -a $OUT


# MARK: >>> VAMANA
echo "___________ RUNNING VANAMA ON ${DATASET_NAME} _____________"
GRAPH_NAME="VAMANA"
OUT="/users/cfoste18/data/cfoste18/swarm/swarm/scripts/swarm-${DATASET_NAME}-${GRAPH_NAME}-res.log" 

GRAPH_PATH="/users/cfoste18/scratch/swarm/graphs/MSSPACEV1M-Vamana-R-32-L-256-a-1.2-two_pass-0.graph"
./tune_swarm -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 1 \
  -m 1 -t 28 28 32 32 \
  --gn $GRAPH_NAME -G $GRAPH_PATH \
  2>&1 | tee -a $OUT

./tune_swarm -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 1 \
  -m 2 -t 12 12 16 16 \
  --gn $GRAPH_NAME -G $GRAPH_PATH \
  2>&1 | tee -a $OUT

./tune_swarm -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 1 \
  -m 4 -t 6 6 8 8 \
  --gn $GRAPH_NAME -G $GRAPH_PATH \
  2>&1 | tee -a $OUT

GRAPH_PATH="/users/cfoste18/scratch/swarm/graphs/MSSPACEV1M-Vamana-R-48-L-256-a-1.2-two_pass-0.graph"
./tune_swarm -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 1 \
  -m 1 -t 28 28 32 32 \
  --gn $GRAPH_NAME -G $GRAPH_PATH \
  2>&1 | tee -a $OUT

./tune_swarm -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 1 \
  -m 2 -t 12 12 16 16 \
  --gn $GRAPH_NAME -G $GRAPH_PATH \
  2>&1 | tee -a $OUT

./tune_swarm -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 1 \
  -m 4 -t 6 6 8 8 \
  --gn $GRAPH_NAME -G $GRAPH_PATH \
  2>&1 | tee -a $OUT

GRAPH_PATH="/users/cfoste18/scratch/swarm/graphs/MSSPACEV1M-Vamana-R-64-L-256-a-1.2-two_pass-0.graph"
./tune_swarm -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 1 \
  -m 1 -t 28 28 32 32 \
  --gn $GRAPH_NAME -G $GRAPH_PATH \
  2>&1 | tee -a $OUT

./tune_swarm -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 1 \
  -m 2 -t 12 12 16 16 \
  --gn $GRAPH_NAME -G $GRAPH_PATH \
  2>&1 | tee -a $OUT

./tune_swarm -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 1 \
  -m 4 -t 6 6 8 8 \
  --gn $GRAPH_NAME -G $GRAPH_PATH \
  2>&1 | tee -a $OUT

  
# MARK: >>> DEG
echo "___________ RUNNING DEG ON ${DATASET_NAME} _____________"
GRAPH_NAME="DEG"
OUT="/users/cfoste18/data/cfoste18/swarm/swarm/scripts/swarm-${DATASET_NAME}-${GRAPH_NAME}-res.log" 

GRAPH_PATH="/users/cfoste18/scratch/swarm/graphs/msspacev-1M-DEG-d-32.graph"
./tune_swarm -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 1 \
  -m 1 -t 28 28 32 32 \
  --gn $GRAPH_NAME -G $GRAPH_PATH \
  2>&1 | tee -a $OUT

./tune_swarm -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 1 \
  -m 2 -t 12 12 16 16 \
  --gn $GRAPH_NAME -G $GRAPH_PATH \
  2>&1 | tee -a $OUT

./tune_swarm -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 1 \
  -m 4 -t 6 6 8 8 \
  --gn $GRAPH_NAME -G $GRAPH_PATH \
  2>&1 | tee -a $OUT


GRAPH_PATH="/users/cfoste18/scratch/swarm/graphs/msspacev-1M-DEG-d-48.graph"
./tune_swarm -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 1 \
  -m 1 -t 28 28 32 32 \
  --gn $GRAPH_NAME -G $GRAPH_PATH \
  2>&1 | tee -a $OUT

./tune_swarm -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 1 \
  -m 2 -t 12 12 16 16 \
  --gn $GRAPH_NAME -G $GRAPH_PATH \
  2>&1 | tee -a $OUT

./tune_swarm -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 1 \
  -m 4 -t 6 6 8 8 \
  --gn $GRAPH_NAME -G $GRAPH_PATH \
  2>&1 | tee -a $OUT

GRAPH_PATH="/users/cfoste18/scratch/swarm/graphs/msspacev-1M-DEG-d-64.graph"
./tune_swarm -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 1 \
  -m 1 -t 28 28 32 32 \
  --gn $GRAPH_NAME -G $GRAPH_PATH \
  2>&1 | tee -a $OUT

./tune_swarm -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 1 \
  -m 2 -t 12 12 16 16 \
  --gn $GRAPH_NAME -G $GRAPH_PATH \
  2>&1 | tee -a $OUT

./tune_swarm -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 1 \
  -m 4 -t 6 6 8 8 \
  --gn $GRAPH_NAME -G $GRAPH_PATH \
  2>&1 | tee -a $OUT






# #==========================================================================================
# # MARK: MSSPACEV10M
# #==========================================================================================
# DATASET_NAME="MSSPACEV10M"
# echo "___________ RUNNING SWARM ON ${DATASET_NAME} _____________"
# DATASET_PATH="/users/cfoste18/scratch/datasets/MSSPACEV1B/spacev1b_base.i8bin.crop_nb_10000000"
# QUERY_PATH="/users/cfoste18/scratch/datasets/MSSPACEV1B/query.i8bin"
# GT_PATH="/users/cfoste18/scratch/datasets/MSSPACEV1B/msspacev-gt-10M"
# OUT="/users/cfoste18/data/cfoste18/swarm/swarm/scripts/swarm-${DATASET_NAME}-res.log" 

# ./tune_swarm -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 1 \
#   -m 1 -t 1 1 2 4 8 12 16 20 24 28 32 \
#   -G /users/cfoste18/scratch/swarm/graphs/MSSPACEV10M-hnsw-M-32-e-800.graph \
#   2>&1 | tee -a $OUT

# ./tune_swarm -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 1 \
#   -m 2 -t 1 1 2 4 8 12 16 \
#   -G /users/cfoste18/scratch/swarm/graphs/MSSPACEV10M-hnsw-M-32-e-800.graph \
#   2>&1 | tee -a $OUT

# ./tune_swarm -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 1 \
#   -m 4 -t 1 1 2 4 6 8 \
#   -G /users/cfoste18/scratch/swarm/graphs/MSSPACEV10M-hnsw-M-32-e-800.graph \
#   2>&1 | tee -a $OUT

# ./tune_swarm -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 1 \
#   -m 8 -t 1 1 2 3 4 \
#   -G /users/cfoste18/scratch/swarm/graphs/MSSPACEV10M-hnsw-M-32-e-800.graph \
#   2>&1 | tee -a $OUT

# ./tune_swarm -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 1 \
#   -m 16 -t 1 1 2 \
#   -G /users/cfoste18/scratch/swarm/graphs/MSSPACEV10M-hnsw-M-32-e-800.graph \
#   2>&1 | tee -a $OUT

# ./tune_swarm -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 1 \
#   -m 32 -t 1 1 \
#   -G /users/cfoste18/scratch/swarm/graphs/MSSPACEV10M-hnsw-M-32-e-800.graph \
#   2>&1 | tee -a $OUT


# #==========================================================================================
# # MARK: DEEP10M
# #==========================================================================================
# DATASET_NAME="DEEP10M"
# echo "___________ RUNNING SWARM ON ${DATASET_NAME} _____________"
# DATASET_PATH="/users/cfoste18/scratch/datasets/deep1b/base.1B.fbin.crop_nb_10000000"
# QUERY_PATH="/users/cfoste18/scratch/datasets/deep1b/query.public.10K.fbin"
# GT_PATH="/users/cfoste18/scratch/datasets/deep1b/deep-10M"
# OUT="/users/cfoste18/data/cfoste18/swarm/swarm/scripts/swarm-${DATASET_NAME}-res.log" 

# ./tune_swarm -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 1 \
#   -m 1 -t 1 1 2 4 8 12 16 20 24 28 32 \
#   -G /users/cfoste18/scratch/swarm/graphs/DEEP10M-hnsw-M-64-e-800.graph \
#   2>&1 | tee -a $OUT

# ./tune_swarm -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 1 \
#   -m 2 -t 1 1 2 4 8 12 16 \
#   -G /users/cfoste18/scratch/swarm/graphs/DEEP10M-hnsw-M-64-e-800.graph \
#   2>&1 | tee -a $OUT

# ./tune_swarm -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 1 \
#   -m 4 -t 1 1 2 4 6 8 \
#   -G /users/cfoste18/scratch/swarm/graphs/DEEP10M-hnsw-M-64-e-800.graph \
#   2>&1 | tee -a $OUT

# ./tune_swarm -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 1 \
#   -m 8 -t 1 1 2 3 4 \
#   -G /users/cfoste18/scratch/swarm/graphs/DEEP10M-hnsw-M-64-e-800.graph \
#   2>&1 | tee -a $OUT

# ./tune_swarm -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 1 \
#   -m 16 -t 1 1 2 \
#   -G /users/cfoste18/scratch/swarm/graphs/DEEP10M-hnsw-M-64-e-800.graph \
#   2>&1 | tee -a $OUT

# ./tune_swarm -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 1 \
#   -m 32 -t 1 1 \
#   -G /users/cfoste18/scratch/swarm/graphs/DEEP10M-hnsw-M-64-e-800.graph \
#   2>&1 | tee -a $OUT


# #==========================================================================================
# # MARK: OPENAIARXIV2M
# #==========================================================================================
# DATASET_NAME="OPENAIARXIV2M"
# echo "___________ RUNNING SWARM ON ${DATASET_NAME} _____________"
# DATASET_PATH="/users/cfoste18/scratch/datasets/OpenAIArXiv/openai_base.bin"
# QUERY_PATH="/users/cfoste18/scratch/datasets/OpenAIArXiv/openai_query.bin"
# GT_PATH="/users/cfoste18/scratch/datasets/OpenAIArXiv/openai-2M"
# OUT="/users/cfoste18/data/cfoste18/swarm/swarm/scripts/swarm-${DATASET_NAME}-res.log" 

# ./tune_swarm -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 1 \
#   -m 1 -t 1 1 2 4 8 12 16 20 24 28 32 \
#   -G /users/cfoste18/scratch/swarm/graphs/OPENAIARXIV2M-hnsw-M-32-e-800.graph \
#   2>&1 | tee -a $OUT

# ./tune_swarm -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 1 \
#   -m 2 -t 1 1 2 4 8 12 16 \
#   -G /users/cfoste18/scratch/swarm/graphs/OPENAIARXIV2M-hnsw-M-32-e-800.graph \
#   2>&1 | tee -a $OUT

# ./tune_swarm -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 1 \
#   -m 4 -t 1 1 2 4 6 8 \
#   -G /users/cfoste18/scratch/swarm/graphs/OPENAIARXIV2M-hnsw-M-32-e-800.graph \
#   2>&1 | tee -a $OUT

# ./tune_swarm -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 1 \
#   -m 8 -t 1 1 2 3 4 \
#   -G /users/cfoste18/scratch/swarm/graphs/OPENAIARXIV2M-hnsw-M-32-e-800.graph \
#   2>&1 | tee -a $OUT

# ./tune_swarm -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 1 \
#   -m 16 -t 1 1 2 \
#   -G /users/cfoste18/scratch/swarm/graphs/OPENAIARXIV2M-hnsw-M-32-e-800.graph \
#   2>&1 | tee -a $OUT

# ./tune_swarm -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 1 \
#   -m 32 -t 1 1 \
#   -G /users/cfoste18/scratch/swarm/graphs/OPENAIARXIV2M-hnsw-M-32-e-800.graph \
#   2>&1 | tee -a $OUT


cd /users/cfoste18/data/cfoste18/swarm/swarm/scripts