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
RECALL_VEC=(0.99 0.95 0.90 0.75 0.50)

# m=32
OUT="/users/cfoste18/data/cfoste18/swarm/swarm/out/swarm-test-${DATASET_NAME}-${GRAPH_NAME}-m-32.log"
for RR in ${RECALL_VEC[@]}; do
  ./test_ex_starts -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
    --gn $GRAPH_NAME -G $GRAPH_PATH  \
    -a $RR -m 32 -t 1 -T 5000 \
    -S 1024 --ts 1 -d 16 \
    2>&1 | tee -a $OUT ;
done

# m=16
OUT="/users/cfoste18/data/cfoste18/swarm/swarm/out/swarm-test-${DATASET_NAME}-${GRAPH_NAME}-m-16.log"
for RR in ${RECALL_VEC[@]}; do
  ./test_ex_starts -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
    --gn $GRAPH_NAME -G $GRAPH_PATH  \
    -a $RR -m 16 -t 2 -T 5000 \
    -S 512 --ts 1 -d 16 \
    2>&1 | tee -a $OUT ;
done

# m=8
OUT="/users/cfoste18/data/cfoste18/swarm/swarm/out/swarm-test-${DATASET_NAME}-${GRAPH_NAME}-m-8.log"
for RR in ${RECALL_VEC[@]}; do
  ./test_ex_starts -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
    --gn $GRAPH_NAME -G $GRAPH_PATH  \
    -a $RR -m 8 -t 4 -T 5000 \
    -S 256 --ts 1 -d 16 \
    2>&1 | tee -a $OUT ;
done

# m=4
OUT="/users/cfoste18/data/cfoste18/swarm/swarm/out/swarm-test-${DATASET_NAME}-${GRAPH_NAME}-m-4.log"
for RR in ${RECALL_VEC[@]}; do
  ./test_ex_starts -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
    --gn $GRAPH_NAME -G $GRAPH_PATH  \
    -a $RR -m 4 -t 8 -T 5000 \
    -S 128 --ts 1 -d 16 \
    2>&1 | tee -a $OUT ;
done

# m=2
OUT="/users/cfoste18/data/cfoste18/swarm/swarm/out/swarm-test-${DATASET_NAME}-${GRAPH_NAME}-m-2.log"
for RR in ${RECALL_VEC[@]}; do
  ./test_ex_starts -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
    --gn $GRAPH_NAME -G $GRAPH_PATH  \
    -a $RR -m 2 -t 16 -T 5000 \
    -S 64 --ts 1 -d 16 \
    2>&1 | tee -a $OUT ;
done

# m=1
OUT="/users/cfoste18/data/cfoste18/swarm/swarm/out/swarm-test-${DATASET_NAME}-${GRAPH_NAME}-m-1.log"
for RR in ${RECALL_VEC[@]}; do
  ./test_ex_starts -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
    --gn $GRAPH_NAME -G $GRAPH_PATH  \
    -a $RR -m 1 -t 32 -T 5000 \
    -S 32 --ts 1 -d 16 \
    2>&1 | tee -a $OUT ;
done

cd /users/cfoste18/data/cfoste18/swarm/swarm/scripts/bash