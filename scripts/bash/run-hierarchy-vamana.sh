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
OUT="/users/cfoste18/data/cfoste18/swarm/swarm/out/swarm-hierarchy-${DATASET_NAME}-${GRAPH_NAME}-vamana.log" 

# SUBSET_SIZE=1000000
# TOP_GRAPH_PATH="/users/cfoste18/scratch/swarm/graphs/MSSPACEV1M-Vamana-R-16-L-256-a-1.2-two_pass-0.graph"
# ./swarm_hierarchy -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
#   --gn $GRAPH_NAME -G $GRAPH_PATH \
#   --ss $SUBSET_SIZE \
#   --top_gn VAMANA \
#   --top_gp $TOP_GRAPH_PATH \
#   --top_pivs "" \
#   --top_beam 1 \
#   --top_deg 16 --num_starts 32 \
#   -m 32 -t 1 \
#   2>&1 | tee -a $OUT

# SUBSET_SIZE=1000000
# TOP_GRAPH_PATH="/users/cfoste18/scratch/swarm/graphs/MSSPACEV1M-Vamana-R-32-L-256-a-1.2-two_pass-0.graph"
# ./swarm_hierarchy -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
#   --gn $GRAPH_NAME -G $GRAPH_PATH \
#   --ss $SUBSET_SIZE \
#   --top_gn VAMANA \
#   --top_gp $TOP_GRAPH_PATH \
#   --top_pivs "" \
#   --top_beam 1 \
#   --top_deg 16 32 --num_starts 32 \
#   -m 32 -t 1 \
#   2>&1 | tee -a $OUT

# SUBSET_SIZE=1000000
# TOP_GRAPH_PATH="/users/cfoste18/scratch/swarm/graphs/MSSPACEV1M-Vamana-R-48-L-256-a-1.2-two_pass-0.graph"
# ./swarm_hierarchy -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
#   --gn $GRAPH_NAME -G $GRAPH_PATH \
#   --ss $SUBSET_SIZE \
#   --top_gn VAMANA \
#   --top_gp $TOP_GRAPH_PATH \
#   --top_pivs "" \
#   --top_beam 1 \
#   --top_deg 16 32 48 --num_starts 32 \
#   -m 32 -t 1 \
#   2>&1 | tee -a $OUT

# SUBSET_SIZE=1000000
# TOP_GRAPH_PATH="/users/cfoste18/scratch/swarm/graphs/MSSPACEV1M-Vamana-R-64-L-256-a-1.2-two_pass-0.graph"
# ./swarm_hierarchy -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
#   --gn $GRAPH_NAME -G $GRAPH_PATH \
#   --ss $SUBSET_SIZE \
#   --top_gn VAMANA \
#   --top_gp $TOP_GRAPH_PATH \
#   --top_pivs "" \
#   --top_beam 1 \
#   --top_deg 16 32 48 64 --num_starts 32 \
#   -m 32 -t 1 \
#   2>&1 | tee -a $OUT

# SUBSET_SIZE=1000000
# TOP_GRAPH_PATH="/users/cfoste18/scratch/swarm/graphs/MSSPACEV1M-Vamana-R-80-L-256-a-1.2-two_pass-0.graph"
# ./swarm_hierarchy -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
#   --gn $GRAPH_NAME -G $GRAPH_PATH \
#   --ss $SUBSET_SIZE \
#   --top_gn VAMANA \
#   --top_gp $TOP_GRAPH_PATH \
#   --top_pivs "" \
#   --top_beam 1 \
#   --top_deg 16 32 48 64 80 --num_starts 32 \
#   -m 32 -t 1 \
#   2>&1 | tee -a $OUT


SUBSET_SIZE=1000000
TOP_GRAPH_PATH="/users/cfoste18/scratch/swarm/graphs/MSSPACEV1M-Vamana-R-96-L-256-a-1.2-two_pass-0.graph"
./swarm_hierarchy -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
  --gn $GRAPH_NAME -G $GRAPH_PATH \
  --ss $SUBSET_SIZE \
  --top_gn VAMANA \
  --top_gp $TOP_GRAPH_PATH \
  --top_pivs "" \
  --top_beam 1 \
  --top_deg 96 --num_starts 32 \
  -m 32 -t 1 \
  2>&1 | tee -a $OUT


# NO PIVOTS

# SUBSET_SIZE=0
# TOP_GRAPH_PATH="/users/cfoste18/scratch/swarm/graphs/MSSPACEV1M-Vamana-R-96-L-256-a-1.2-two_pass-0.graph"
# ./swarm_hierarchy -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
#   --gn $GRAPH_NAME -G $GRAPH_PATH \
#   --ss $SUBSET_SIZE \
#   --top_gn VAMANA \
#   --top_gp "" \
#   --top_pivs "" \
#   --top_beam 1 \
#   --top_deg 16 32 48 64 80 96 --num_starts 32 \
#   -m 32 -t 1 \
#   2>&1 | tee -a $OUT


cd /users/cfoste18/data/cfoste18/swarm/swarm/scripts/bash