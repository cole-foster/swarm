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

# MARK: VARY M
DEGREE_TOP_VEC=(64 48 32 24 16 12 8 4)

# MTOP=32
# OUT="/users/cfoste18/data/cfoste18/swarm/swarm/out/swarm-two-stage-${DATASET_NAME}-${GRAPH_NAME}-MTOP-${MTOP}.log"
# ./swarm_two_stage -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
#   --gn $GRAPH_NAME -G $GRAPH_PATH  \
#   -a 0.99 -m 32 -t 1 -T 1000 \
#   -S 512 --ts 1 \
#   --dt "${DEGREE_TOP_VEC[@]}" --mt $MTOP \
#   2>&1 | tee -a $OUT 

# MTOP=16
# OUT="/users/cfoste18/data/cfoste18/swarm/swarm/out/swarm-two-stage-${DATASET_NAME}-${GRAPH_NAME}-MTOP-${MTOP}.log"
# ./swarm_two_stage -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
#   --gn $GRAPH_NAME -G $GRAPH_PATH  \
#   -a 0.99 -m 32 -t 1 -T 1000 \
#   -S 256 --ts 1 \
#   --dt "${DEGREE_TOP_VEC[@]}" --mt $MTOP \
#   2>&1 | tee -a $OUT 

MTOP=8
OUT="/users/cfoste18/data/cfoste18/swarm/swarm/out/swarm-two-stage-${DATASET_NAME}-${GRAPH_NAME}-MTOP-${MTOP}.log"
./swarm_two_stage -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
  --gn $GRAPH_NAME -G $GRAPH_PATH  \
  -a 0.99 -m 32 -t 1 -T 1000 \
  -S 128 --ts 1 \
  --dt "${DEGREE_TOP_VEC[@]}" --mt $MTOP \
  2>&1 | tee -a $OUT 

MTOP=4
OUT="/users/cfoste18/data/cfoste18/swarm/swarm/out/swarm-two-stage-${DATASET_NAME}-${GRAPH_NAME}-MTOP-${MTOP}.log"
./swarm_two_stage -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
  --gn $GRAPH_NAME -G $GRAPH_PATH  \
  -a 0.99 -m 32 -t 1 -T 1000 \
  -S 64 --ts 1 \
  --dt "${DEGREE_TOP_VEC[@]}" --mt $MTOP \
  2>&1 | tee -a $OUT 

MTOP=2
OUT="/users/cfoste18/data/cfoste18/swarm/swarm/out/swarm-two-stage-${DATASET_NAME}-${GRAPH_NAME}-MTOP-${MTOP}.log"
./swarm_two_stage -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
  --gn $GRAPH_NAME -G $GRAPH_PATH  \
  -a 0.99 -m 32 -t 1 -T 1000 \
  -S 32 --ts 1 \
  --dt "${DEGREE_TOP_VEC[@]}" --mt $MTOP \
  2>&1 | tee -a $OUT 

MTOP=1
OUT="/users/cfoste18/data/cfoste18/swarm/swarm/out/swarm-two-stage-${DATASET_NAME}-${GRAPH_NAME}-MTOP-${MTOP}.log"
./swarm_two_stage -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
  --gn $GRAPH_NAME -G $GRAPH_PATH  \
  -a 0.99 -m 32 -t 1 -T 1000 \
  -S 16 --ts 1 \
  --dt "${DEGREE_TOP_VEC[@]}" --mt $MTOP \
  2>&1 | tee -a $OUT 



# MARK: VARY PIVOTS

# SETUP TESTS
# DEGREE_TOP_VEC=(64 48 32 24 16 12 8 4 2)

# SUBSET_SIZE=32
# OUT="/users/cfoste18/data/cfoste18/swarm/swarm/out/swarm-two-stage-${DATASET_NAME}-${GRAPH_NAME}-S-${SUBSET_SIZE}.log"
# BEAM_TOP_VEC=(1 1 1 1 2 2 5 11 30)
# for i in "${!DEGREE_TOP_VEC[@]}"; do
#   ./swarm_two_stage -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
#     --gn $GRAPH_NAME -G $GRAPH_PATH  \
#     -a 0.99 -m 32 -t 1 -T 0 \
#     -S $SUBSET_SIZE --ts 1 \
#     --dt "${DEGREE_TOP_VEC[i]}" --bt "${BEAM_TOP_VEC[i]}" --mt 32 \
#     --search_bottom 0 \
#     2>&1 | tee -a $OUT 
# done

# SUBSET_SIZE=64
# OUT="/users/cfoste18/data/cfoste18/swarm/swarm/out/swarm-two-stage-${DATASET_NAME}-${GRAPH_NAME}-S-${SUBSET_SIZE}.log"
# BEAM_TOP_VEC=(1 1 1 1 1 2 3 14 19)
# for i in "${!DEGREE_TOP_VEC[@]}"; do
#   ./swarm_two_stage -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
#     --gn $GRAPH_NAME -G $GRAPH_PATH  \
#     -a 0.99 -m 32 -t 1 -T 0 \
#     -S $SUBSET_SIZE --ts 1 \
#     --dt "${DEGREE_TOP_VEC[i]}" --bt "${BEAM_TOP_VEC[i]}" --mt 32 \
#     --search_bottom 0 \
#     2>&1 | tee -a $OUT 
# done

# SUBSET_SIZE=128
# OUT="/users/cfoste18/data/cfoste18/swarm/swarm/out/swarm-two-stage-${DATASET_NAME}-${GRAPH_NAME}-S-${SUBSET_SIZE}.log"
# BEAM_TOP_VEC=(1 1 1 1 2 3 4 5 22)
# for i in "${!DEGREE_TOP_VEC[@]}"; do
#   ./swarm_two_stage -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
#     --gn $GRAPH_NAME -G $GRAPH_PATH  \
#     -a 0.99 -m 32 -t 1 -T 0 \
#     -S $SUBSET_SIZE --ts 1 \
#     --dt "${DEGREE_TOP_VEC[i]}" --bt "${BEAM_TOP_VEC[i]}" --mt 32 \
#     --search_bottom 0 \
#     2>&1 | tee -a $OUT 
# done

# SUBSET_SIZE=256
# OUT="/users/cfoste18/data/cfoste18/swarm/swarm/out/swarm-two-stage-${DATASET_NAME}-${GRAPH_NAME}-S-${SUBSET_SIZE}.log"
# BEAM_TOP_VEC=(1 1 1 1 1 5 4 10 51)
#   for i in "${!DEGREE_TOP_VEC[@]}"; do
#   ./swarm_two_stage -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
#     --gn $GRAPH_NAME -G $GRAPH_PATH  \
#     -a 0.99 -m 32 -t 1 -T 0 \
#     -S $SUBSET_SIZE --ts 1 \
#     --dt "${DEGREE_TOP_VEC[i]}" --bt "${BEAM_TOP_VEC[i]}" --mt 32 \
#     --search_bottom 0 \
#     2>&1 | tee -a $OUT 
# done

# SUBSET_SIZE=512
# OUT="/users/cfoste18/data/cfoste18/swarm/swarm/out/swarm-two-stage-${DATASET_NAME}-${GRAPH_NAME}-S-${SUBSET_SIZE}.log"
# BEAM_TOP_VEC=(1 1 1 1 1 1 1 6 4)
# for i in "${!DEGREE_TOP_VEC[@]}"; do
#   ./swarm_two_stage -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
#     --gn $GRAPH_NAME -G $GRAPH_PATH  \
#     -a 0.99 -m 32 -t 1 -T 0 \
#     -S $SUBSET_SIZE --ts 1 \
#     --dt "${DEGREE_TOP_VEC[i]}" --bt "${BEAM_TOP_VEC[i]}" --mt 32 \
#     --search_bottom 0 \
#     2>&1 | tee -a $OUT 
# done

# SUBSET_SIZE=1024
# OUT="/users/cfoste18/data/cfoste18/swarm/swarm/out/swarm-two-stage-${DATASET_NAME}-${GRAPH_NAME}-S-${SUBSET_SIZE}.log"
# BEAM_TOP_VEC=(1 1 1 1 1 2 4 8 8)
# for i in "${!DEGREE_TOP_VEC[@]}"; do
#   ./swarm_two_stage -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
#     --gn $GRAPH_NAME -G $GRAPH_PATH  \
#     -a 0.99 -m 32 -t 1 -T 0 \
#     -S $SUBSET_SIZE --ts 1 \
#     --dt "${DEGREE_TOP_VEC[i]}" --bt "${BEAM_TOP_VEC[i]}" --mt 32 \
#     --search_bottom 0 \
#     2>&1 | tee -a $OUT 
# done

# SUBSET_SIZE=2048
# OUT="/users/cfoste18/data/cfoste18/swarm/swarm/out/swarm-two-stage-${DATASET_NAME}-${GRAPH_NAME}-S-${SUBSET_SIZE}.log"
# BEAM_TOP_VEC=(1 1 1 2 1 1 4 7 22)
# for i in "${!DEGREE_TOP_VEC[@]}"; do
# ./swarm_two_stage -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
#   --gn $GRAPH_NAME -G $GRAPH_PATH  \
#   -a 0.99 -m 32 -t 1 -T 0 \
#   -S $SUBSET_SIZE --ts 1 \
#     --dt "${DEGREE_TOP_VEC[i]}" --bt "${BEAM_TOP_VEC[i]}" --mt 32 \
#     --search_bottom 0 \
#   2>&1 | tee -a $OUT 
# done

# SUBSET_SIZE=4096
# OUT="/users/cfoste18/data/cfoste18/swarm/swarm/out/swarm-two-stage-${DATASET_NAME}-${GRAPH_NAME}-S-${SUBSET_SIZE}.log"
# BEAM_TOP_VEC=(1 1 1 3 1 2 2 7 10)
# for i in "${!DEGREE_TOP_VEC[@]}"; do
#   ./swarm_two_stage -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
#     --gn $GRAPH_NAME -G $GRAPH_PATH  \
#     -a 0.99 -m 32 -t 1 -T 0 \
#     -S $SUBSET_SIZE --ts 1 \
#     --dt "${DEGREE_TOP_VEC[i]}" --bt "${BEAM_TOP_VEC[i]}" --mt 32 \
#     --search_bottom 0 \
#     2>&1 | tee -a $OUT 
# done

# SUBSET_SIZE=64
# OUT="/users/cfoste18/data/cfoste18/swarm/swarm/out/swarm-two-stage-${DATASET_NAME}-${GRAPH_NAME}-S-${SUBSET_SIZE}.log"
# ./swarm_two_stage -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
#   --gn $GRAPH_NAME -G $GRAPH_PATH  \
#   -a 0.99 -m 32 -t 1 -T 1000 \
#   -S $SUBSET_SIZE --ts 1 \
#   --dt "${DEGREE_TOP_VEC[@]}" --mt 32 \
#   2>&1 | tee -a $OUT 

# SUBSET_SIZE=128
# OUT="/users/cfoste18/data/cfoste18/swarm/swarm/out/swarm-two-stage-${DATASET_NAME}-${GRAPH_NAME}-S-${SUBSET_SIZE}.log"
# ./swarm_two_stage -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
#   --gn $GRAPH_NAME -G $GRAPH_PATH  \
#   -a 0.99 -m 32 -t 1 -T 1000 \
#   -S $SUBSET_SIZE --ts 1 \
#   --dt "${DEGREE_TOP_VEC[@]}" --mt 32 \
#   2>&1 | tee -a $OUT 

# SUBSET_SIZE=256
# OUT="/users/cfoste18/data/cfoste18/swarm/swarm/out/swarm-two-stage-${DATASET_NAME}-${GRAPH_NAME}-S-${SUBSET_SIZE}.log"
# ./swarm_two_stage -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
#   --gn $GRAPH_NAME -G $GRAPH_PATH  \
#   -a 0.99 -m 32 -t 1 -T 1000 \
#   -S $SUBSET_SIZE --ts 1 \
#   --dt "${DEGREE_TOP_VEC[@]}" --mt 32 \
#   2>&1 | tee -a $OUT 

# SUBSET_SIZE=512
# OUT="/users/cfoste18/data/cfoste18/swarm/swarm/out/swarm-two-stage-${DATASET_NAME}-${GRAPH_NAME}-S-${SUBSET_SIZE}.log"
# ./swarm_two_stage -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
#   --gn $GRAPH_NAME -G $GRAPH_PATH  \
#   -a 0.99 -m 32 -t 1 -T 1000 \
#   -S $SUBSET_SIZE --ts 1 \
#   --dt "${DEGREE_TOP_VEC[@]}" --mt 32 \
#   2>&1 | tee -a $OUT 

# SUBSET_SIZE=1024
# OUT="/users/cfoste18/data/cfoste18/swarm/swarm/out/swarm-two-stage-${DATASET_NAME}-${GRAPH_NAME}-S-${SUBSET_SIZE}.log"
# ./swarm_two_stage -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
#   --gn $GRAPH_NAME -G $GRAPH_PATH  \
#   -a 0.99 -m 32 -t 1 -T 1000 \
#   -S $SUBSET_SIZE --ts 1 \
#   --dt "${DEGREE_TOP_VEC[@]}" --mt 32 \
#   2>&1 | tee -a $OUT 

# SUBSET_SIZE=2048
# OUT="/users/cfoste18/data/cfoste18/swarm/swarm/out/swarm-two-stage-${DATASET_NAME}-${GRAPH_NAME}-S-${SUBSET_SIZE}.log"
# ./swarm_two_stage -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
#   --gn $GRAPH_NAME -G $GRAPH_PATH  \
#   -a 0.99 -m 32 -t 1 -T 1000 \
#   -S $SUBSET_SIZE --ts 1 \
#   --dt "${DEGREE_TOP_VEC[@]}" --mt 32 \
#   2>&1 | tee -a $OUT 

# SUBSET_SIZE=4096
# OUT="/users/cfoste18/data/cfoste18/swarm/swarm/out/swarm-two-stage-${DATASET_NAME}-${GRAPH_NAME}-S-${SUBSET_SIZE}.log"
# ./swarm_two_stage -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
#   --gn $GRAPH_NAME -G $GRAPH_PATH  \
#   -a 0.99 -m 32 -t 1 -T 1000 \
#   -S $SUBSET_SIZE --ts 1 \
#   --dt "${DEGREE_TOP_VEC[@]}" --mt 32 \
#   2>&1 | tee -a $OUT 



# full redistribution
# ./swarm_two_stage -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
#   --gn $GRAPH_NAME -G $GRAPH_PATH  \
#   -a 0.99 -m 32 -t 1 -T 10000 \
#   -S $SUBSET_SIZE --ts 1 \
#   --dt "${DEGREE_TOP_VEC[@]}" --bt "${BEAM_TOP_VEC[@]}" --mt 32 \
#   2>&1 | tee -a $OUT 

# ./swarm_two_stage -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
#   --gn $GRAPH_NAME -G $GRAPH_PATH  \
#   -a 0.99 -m 32 -t 1 -T 10000 \
#   -S $SUBSET_SIZE --ts 1 \
#   --dt "${DEGREE_TOP_VEC[@]}" --bt "${BEAM_TOP_VEC[@]}" --mt 16 \
#   2>&1 | tee -a $OUT 

# ./swarm_two_stage -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
#   --gn $GRAPH_NAME -G $GRAPH_PATH  \
#   -a 0.99 -m 32 -t 1 -T 10000 \
#   -S $SUBSET_SIZE --ts 1 \
#   --dt "${DEGREE_TOP_VEC[@]}" --bt "${BEAM_TOP_VEC[@]}" --mt 8 \
#   2>&1 | tee -a $OUT 

# ./swarm_two_stage -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
#   --gn $GRAPH_NAME -G $GRAPH_PATH  \
#   -a 0.99 -m 32 -t 1 -T 10000 \
#   -S $SUBSET_SIZE --ts 1 \
#   --dt "${DEGREE_TOP_VEC[@]}" --bt "${BEAM_TOP_VEC[@]}" --mt 4 \
#   2>&1 | tee -a $OUT 

# ./swarm_two_stage -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
#   --gn $GRAPH_NAME -G $GRAPH_PATH  \
#   -a 0.99 -m 32 -t 1 -T 10000 \
#   -S $SUBSET_SIZE --ts 1 \
#   --dt "${DEGREE_TOP_VEC[@]}" --bt "${BEAM_TOP_VEC[@]}" --mt 2 \
#   2>&1 | tee -a $OUT 

# ./swarm_two_stage -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
#   --gn $GRAPH_NAME -G $GRAPH_PATH  \
#   -a 0.99 -m 32 -t 1 -T 10000 \
#   -S $SUBSET_SIZE --ts 1 \
#   --dt "${DEGREE_TOP_VEC[@]}" --bt "${BEAM_TOP_VEC[@]}" --mt 1 \
#   2>&1 | tee -a $OUT 

# no top for comparisoin
# ./swarm_two_stage -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 \
#   --gn $GRAPH_NAME -G $GRAPH_PATH  \
#   -a 0.99 -m 1 -t 32 -T 10000 \
#   -S $SUBSET_SIZE --ts 1 \
#   --dt 16 --bt 1 --mt 0 --search_top 0 \
#   2>&1 | tee -a $OUT 



cd /users/cfoste18/data/cfoste18/swarm/swarm/scripts/bash