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

# MARK: MULTI
OUT="/users/cfoste18/data/cfoste18/swarm/swarm/out/swarm-hierarchy-diversity-${DATASET_NAME}-${GRAPH_NAME}-disjoint.log" 
TYPE_SEARCH=3

# SUBSET_SIZE=256
# SUBSET_SIZE=512
# SUBSET_SIZE=1024

SUBSET_SIZE=2048
TOP_BASE="/users/cfoste18/scratch/swarm/graphs/MSSPACEV1M-subsets-hsp-d-128-s-${SUBSET_SIZE}"
./swarm_div -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
  --gn $GRAPH_NAME -G $GRAPH_PATH \
  --ss $SUBSET_SIZE --top_gp "${TOP_BASE}.graph" --top_pivs "${TOP_BASE}.pivots" \
  --top_deg 16 --top_beam 2 --num_starts 16 \
  -m 32 -t 1 \
  --ts $TYPE_SEARCH -T 10000 -a 0.99 -b 2 \
  2>&1 | tee -a $OUT

SUBSET_SIZE=4096
TOP_BASE="/users/cfoste18/scratch/swarm/graphs/MSSPACEV1M-subsets-hsp-d-128-s-${SUBSET_SIZE}"
./swarm_div -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
  --gn $GRAPH_NAME -G $GRAPH_PATH \
  --ss $SUBSET_SIZE --top_gp "${TOP_BASE}.graph" --top_pivs "${TOP_BASE}.pivots" \
  --top_deg 16 --top_beam 2 --num_starts 16 \
  -m 32 -t 1 \
  --ts $TYPE_SEARCH -T 10000 -a 0.99 -b 2 \
  2>&1 | tee -a $OUT

SUBSET_SIZE=8192
TOP_BASE="/users/cfoste18/scratch/swarm/graphs/MSSPACEV1M-subsets-hsp-d-128-s-${SUBSET_SIZE}"
./swarm_div -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
  --gn $GRAPH_NAME -G $GRAPH_PATH \
  --ss $SUBSET_SIZE --top_gp "${TOP_BASE}.graph" --top_pivs "${TOP_BASE}.pivots" \
  --top_deg 16 --top_beam 2 --num_starts 16 \
  -m 32 -t 1 \
  --ts $TYPE_SEARCH -T 10000 -a 0.99 -b 2 \
  2>&1 | tee -a $OUT

SUBSET_SIZE=16384
TOP_BASE="/users/cfoste18/scratch/swarm/graphs/MSSPACEV1M-subsets-hsp-d-128-s-${SUBSET_SIZE}"
./swarm_div -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
  --gn $GRAPH_NAME -G $GRAPH_PATH \
  --ss $SUBSET_SIZE --top_gp "${TOP_BASE}.graph" --top_pivs "${TOP_BASE}.pivots" \
  --top_deg 16 --top_beam 2 --num_starts 16 \
  -m 32 -t 1 \
  --ts $TYPE_SEARCH -T 10000 -a 0.99 -b 2 \
  2>&1 | tee -a $OUT

SUBSET_SIZE=32768
TOP_BASE="/users/cfoste18/scratch/swarm/graphs/MSSPACEV1M-subsets-hsp-d-128-s-${SUBSET_SIZE}"
./swarm_div -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
  --gn $GRAPH_NAME -G $GRAPH_PATH \
  --ss $SUBSET_SIZE --top_gp "${TOP_BASE}.graph" --top_pivs "${TOP_BASE}.pivots" \
  --top_deg 16 --top_beam 2 --num_starts 16 \
  -m 32 -t 1 \
  --ts $TYPE_SEARCH -T 10000 -a 0.99 -b 2 \
  2>&1 | tee -a $OUT


# SUBSET_SIZE=65536
# SUBSET_SIZE=131072


# MARK: SINGLE
OUT="/users/cfoste18/data/cfoste18/swarm/swarm/out/swarm-hierarchy-diversity-${DATASET_NAME}-${GRAPH_NAME}-single.log" 

# SUBSET_SIZE=256
# TOP_BASE="/users/cfoste18/scratch/swarm/graphs/MSSPACEV1M-subsets-hsp-d-128-s-${SUBSET_SIZE}-n-1"

# SUBSET_SIZE=512
# TOP_BASE="/users/cfoste18/scratch/swarm/graphs/MSSPACEV1M-subsets-hsp-d-128-s-${SUBSET_SIZE}-n-1"

# SUBSET_SIZE=1024
# TOP_BASE="/users/cfoste18/scratch/swarm/graphs/MSSPACEV1M-subsets-hsp-d-128-s-${SUBSET_SIZE}-n-1"

# SUBSET_SIZE=2048
# TOP_BASE="/users/cfoste18/scratch/swarm/graphs/MSSPACEV1M-subsets-hsp-d-128-s-${SUBSET_SIZE}-n-1"

# SUBSET_SIZE=4096
# TOP_BASE="/users/cfoste18/scratch/swarm/graphs/MSSPACEV1M-subsets-hsp-d-128-s-${SUBSET_SIZE}-n-1"

# SUBSET_SIZE=8192
# TOP_BASE="/users/cfoste18/scratch/swarm/graphs/MSSPACEV1M-subsets-hsp-d-128-s-${SUBSET_SIZE}-n-1"

# SUBSET_SIZE=16384
# TOP_BASE="/users/cfoste18/scratch/swarm/graphs/MSSPACEV1M-subsets-hsp-d-128-s-${SUBSET_SIZE}-n-1"

# SUBSET_SIZE=32768
# TOP_BASE="/users/cfoste18/scratch/swarm/graphs/MSSPACEV1M-subsets-hsp-d-128-s-${SUBSET_SIZE}-n-1"

# SUBSET_SIZE=65536
# TOP_BASE="/users/cfoste18/scratch/swarm/graphs/MSSPACEV1M-subsets-hsp-d-128-s-${SUBSET_SIZE}-n-1"
# ./swarm_div -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
#   --gn $GRAPH_NAME -G $GRAPH_PATH \
#   --ss $SUBSET_SIZE --top_gp "${TOP_BASE}.graph" --top_pivs "" \
#   --top_deg 16 --top_beam 2 --num_starts 16 \
#   -m 32 -t 1 \
#   --ts $TYPE_SEARCH -T 10000 -a 0.99 -b 2 \
#   2>&1 | tee -a $OUT

# SUBSET_SIZE=131072
# TOP_BASE="/users/cfoste18/scratch/swarm/graphs/MSSPACEV1M-subsets-hsp-d-128-s-${SUBSET_SIZE}-n-1"
# ./swarm_div -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
#   --gn $GRAPH_NAME -G $GRAPH_PATH \
#   --ss $SUBSET_SIZE --top_gp "${TOP_BASE}.graph" --top_pivs "" \
#   --top_deg 16 --top_beam 2 --num_starts 16 \
#   -m 32 -t 1 \
#   --ts $TYPE_SEARCH -T 10000 -a 0.99 -b 2 \
#   2>&1 | tee -a $OUT

# SUBSET_SIZE=262144
# TOP_BASE="/users/cfoste18/scratch/swarm/graphs/MSSPACEV1M-subsets-hsp-d-128-s-${SUBSET_SIZE}-n-1"
# ./swarm_div -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
#   --gn $GRAPH_NAME -G $GRAPH_PATH \
#   --ss $SUBSET_SIZE --top_gp "${TOP_BASE}.graph" --top_pivs "" \
#   --top_deg 16 --top_beam 2 --num_starts 16 \
#   -m 32 -t 1 \
#   --ts $TYPE_SEARCH -T 10000 -a 0.99 -b 2 \
#   2>&1 | tee -a $OUT

# SUBSET_SIZE=524288
# TOP_BASE="/users/cfoste18/scratch/swarm/graphs/MSSPACEV1M-subsets-hsp-d-128-s-${SUBSET_SIZE}-n-1"
# ./swarm_div -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
#   --gn $GRAPH_NAME -G $GRAPH_PATH \
#   --ss $SUBSET_SIZE --top_gp "${TOP_BASE}.graph" --top_pivs "" \
#   --top_deg 16 --top_beam 2 --num_starts 16 \
#   -m 32 -t 1 \
#   --ts $TYPE_SEARCH -T 10000 -a 0.99 -b 2 \
#   2>&1 | tee -a $OUT

# SUBSET_SIZE=1000000
# TOP_BASE="/users/cfoste18/scratch/swarm/graphs/MSSPACEV1M-subsets-hsp-d-128-s-${SUBSET_SIZE}-n-1"
# ./swarm_div -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
#   --gn $GRAPH_NAME -G $GRAPH_PATH \
#   --ss $SUBSET_SIZE --top_gp "${TOP_BASE}.graph" --top_pivs "" \
#   --top_deg 16 --top_beam 2 --num_starts 16 \
#   -m 32 -t 1 \
#   --ts $TYPE_SEARCH -T 10000 -a 0.99 -b 2 \
#   2>&1 | tee -a $OUT

cd /users/cfoste18/data/cfoste18/swarm/swarm/scripts/bash