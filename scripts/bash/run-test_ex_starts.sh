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

# SETUP TESTS
SUBSET_SIZE_VEC=(32 64 128 256 512 1024 2048 4096 8192 16384)
DEGREE_VEC=(96 80 64 48 32 24 16 8)

OUT="/users/cfoste18/data/cfoste18/swarm/swarm/out/swarm-test-ex-starts-${DATASET_NAME}-${GRAPH_NAME}-new.log"

# recall = 0.99 
for SS in ${SUBSET_SIZE_VEC[@]}; do
  ./test_ex_starts -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
    --gn $GRAPH_NAME -G $GRAPH_PATH  \
    -a 0.99 -m 32 -t 1 -T 5000 \
    -S $SS -d 96 80 64 --ts 1 \
    2>&1 | tee -a $OUT ;
done

# # recall = 0.95
# for SS in ${SUBSET_SIZE_VEC[@]}; do
#   ./test_ex_starts -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
#     --gn $GRAPH_NAME -G $GRAPH_PATH  \
#     -a 0.95 -m 32 -t 1 -T 5000 \
#     -S $SS -d 96 80 64 48 32 --ts 1 \
#     2>&1 | tee -a $OUT ;
# done

# # recall = 0.9
# for SS in ${SUBSET_SIZE_VEC[@]}; do
#   ./test_ex_starts -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
#     --gn $GRAPH_NAME -G $GRAPH_PATH  \
#     -a 0.90 -m 32 -t 1 -T 5000 \
#     -S $SS -d 96 80 64 48 32 24 --ts 1 \
#     2>&1 | tee -a $OUT ;
# done

# # recall = 0.75
# for SS in ${SUBSET_SIZE_VEC[@]}; do
#   ./test_ex_starts -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
#     --gn $GRAPH_NAME -G $GRAPH_PATH  \
#     -a 0.75 -m 32 -t 1 -T 5000 \
#     -S $SS -d 80 64 48 32 24 16 --ts 1 \
#     2>&1 | tee -a $OUT ;
# done

# # recall = 0.65
# for SS in ${SUBSET_SIZE_VEC[@]}; do
#   ./test_ex_starts -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
#     --gn $GRAPH_NAME -G $GRAPH_PATH  \
#     -a 0.65 -m 32 -t 1 -T 5000 \
#     -S $SS -d 64 48 32 24 16 8 --ts 1 \
#     2>&1 | tee -a $OUT ;
# done

# # recall = 0.50
# for SS in ${SUBSET_SIZE_VEC[@]}; do
#   ./test_ex_starts -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
#     --gn $GRAPH_NAME -G $GRAPH_PATH  \
#     -a 0.50 -m 32 -t 1 -T 5000 \
#     -S $SS -d 48 32 24 16 8 --ts 1 \
#     2>&1 | tee -a $OUT ;
# done

# # recall = 0.35
# for SS in ${SUBSET_SIZE_VEC[@]}; do
#   ./test_ex_starts -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
#     --gn $GRAPH_NAME -G $GRAPH_PATH  \
#     -a 0.35 -m 32 -t 1 -T 5000 \
#     -S $SS -d 48 32 24 16 8 --ts 1 \
#     2>&1 | tee -a $OUT ;
# done

# # recall = 0.25 
# for SS in ${SUBSET_SIZE_VEC[@]}; do
#   ./test_ex_starts -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
#     --gn $GRAPH_NAME -G $GRAPH_PATH  \
#     -a 0.25 -m 32 -t 1 -T 5000 \
#     -S $SS -d 32 24 16 8 --ts 1 \
#     2>&1 | tee -a $OUT ;
# done


# # single redistribution
# OUT="/users/cfoste18/data/cfoste18/swarm/swarm/out/swarm-test-ex-starts-${DATASET_NAME}-${GRAPH_NAME}-2.log"
# for SS in ${SUBSET_SIZE_VEC[@]}; do
#   ./test_ex_starts -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
#     --gn $GRAPH_NAME -G $GRAPH_PATH  \
#     -a 0.75 -m 32 -t 1 -T 0 \
#     -S $SS -d "${DEGREE_VEC[@]}" --ts 2 \
#     2>&1 | tee -a $OUT ;
# done

# # no redistribution
# OUT="/users/cfoste18/data/cfoste18/swarm/swarm/out/swarm-test-ex-starts-${DATASET_NAME}-${GRAPH_NAME}-0.log"
# for SS in ${SUBSET_SIZE_VEC[@]}; do
#   ./test_ex_starts -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
#     --gn $GRAPH_NAME -G $GRAPH_PATH  \
#     -a 0.75 -m 32 -t 1 -T 0 \
#     -S $SS -d "${DEGREE_VEC[@]}" --ts 0 \
#     2>&1 | tee -a $OUT ;
# done

cd /users/cfoste18/data/cfoste18/swarm/swarm/scripts/bash