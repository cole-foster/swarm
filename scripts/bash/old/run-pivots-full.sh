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


# MARK: NONE
# OUT="/users/cfoste18/data/cfoste18/swarm/swarm/out/swarm-hierarchy-hsp-${DATASET_NAME}-${GRAPH_NAME}-pivs-full-none.log" 
# SUBSET_SIZE=0
# ./swarm_hierarchy -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
#   --gn $GRAPH_NAME -G $GRAPH_PATH \
#   --ss $SUBSET_SIZE \
#   --top_gp "" \
#   --top_pivs "" \
#   --num_starts 1 \
#   -m 32 -t 1 \
#   2>&1 | tee -a $OUT

# ./swarm_hierarchy -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
#   --gn $GRAPH_NAME -G $GRAPH_PATH \
#   --ss $SUBSET_SIZE \
#   --top_gp "" \
#   --top_pivs "" \
#   --num_starts 1 \
#   -m 32 -t 16 \
#   2>&1 | tee -a $OUT



# MARK: SINGLE
# OUT="/users/cfoste18/data/cfoste18/swarm/swarm/out/swarm-hierarchy-hsp-${DATASET_NAME}-${GRAPH_NAME}-pivs-full-single.log" 
# SUBSET_SIZE_VEC=(8192 32768 131072 524288)
# SUBSET_SIZE_VEC=(512 1024 2048 4096 8192 16384 32768 65536 131072)

# for SUBSET_SIZE in ${SUBSET_SIZE_VEC[@]}; do
#   ./swarm_hierarchy -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
#     --gn $GRAPH_NAME -G $GRAPH_PATH \
#     --ss $SUBSET_SIZE \
#     --top_gp "/users/cfoste18/scratch/swarm/graphs/MSSPACEV1M-subsets-hsp-d-128-s-${SUBSET_SIZE}-n-1.graph" \
#     --top_pivs "" \
#     --top_beam 1 2 3 4 5 6 7 8 \
#     --top_deg 48 --num_starts 16 \
#     -m 32 -t 1 \
#     2>&1 | tee -a $OUT
# done; 


# MARK: DISJOINT
OUT="/users/cfoste18/data/cfoste18/swarm/swarm/out/swarm-hierarchy-hsp-${DATASET_NAME}-${GRAPH_NAME}-pivs-full-disjoint-tog.log" 

SUBSET_SIZE_VEC=(256 1024 4096 16384)
for SUBSET_SIZE in ${SUBSET_SIZE_VEC[@]}; do
  ./swarm_hierarchy -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
    --gn $GRAPH_NAME -G $GRAPH_PATH \
    --ss $SUBSET_SIZE \
    --top_gp "/users/cfoste18/scratch/swarm/graphs/MSSPACEV1M-subsets-hsp-d-128-s-${SUBSET_SIZE}.graph" \
    --top_pivs "/users/cfoste18/scratch/swarm/graphs/MSSPACEV1M-subsets-hsp-d-128-s-${SUBSET_SIZE}.pivots" \
    --top_beam 1 2 4 6 8 10 12 16 20 24 28 32 36 40 44 48 52 \
    --top_deg 48 --num_starts 16 \
    -m 32 -t 1 \
    2>&1 | tee -a $OUT
done; 

cd /users/cfoste18/data/cfoste18/swarm/swarm/scripts/bash