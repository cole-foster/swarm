# !/bin/bash
# SBATCH -J eval-large
# SBATCH -o slurms/slurm-%j.out
# SBATCH -p batch
# SBATCH --account=carney-bkimia-condo
# SBATCH -N 1
# SBATCH -n 24
# SBATCH --mem=750GB
# SBATCH -t 24:00:00

# Cole Foster
DATA_DIR="/users/cfoste18/data/cfoste18/datasets/"
GRAPH_DIR="/users/cfoste18/data/cfoste18/swarm/graphs/"
RESULTS_DIR="/users/cfoste18/data/cfoste18/swarm/results/5-6/"
LOG_DIR="/users/cfoste18/data/cfoste18/swarm/logs/"

# ================================== DATASETS =====================================================

# MARK: >> DEEP
#   DEEP10M
DATASET_DEEP10M="${DATA_DIR}deep1b/base.1B.fbin.crop_nb_10000000"
QUERY_DEEP10M="${DATA_DIR}deep1b/query.public.10K.fbin"
GT_DEEP10M="${DATA_DIR}deep1b/deep-10M"
#   DEEP100M
DATASET_DEEP100M="${DATA_DIR}deep1b/base.1B.fbin.crop_nb_100000000"
QUERY_DEEP100M="${DATA_DIR}deep1b/query.public.10K.fbin"
GT_DEEP100M="${DATA_DIR}deep1b/deep-100M"
#   DEEP1B
DATASET_DEEP1B="${DATA_DIR}deep1b/base.1B.fbin"
QUERY_DEEP1B="${DATA_DIR}deep1b/query.public.10K.fbin"
GT_DEEP1B="${DATA_DIR}deep1b/deep_new_groundtruth.public.10K.bin"
#
#
# MARK: >> SIFT
#   SIFT10M
DATASET_SIFT10M="${DATA_DIR}bigann/base.1B.u8bin.crop_nb_10000000"
QUERY_SIFT10M="${DATA_DIR}bigann/query.public.10K.u8bin"
GT_SIFT10M="${DATA_DIR}bigann/bigann-10M"
#   SIFT100M
DATASET_SIFT100M="${DATA_DIR}bigann/base.1B.u8bin.crop_nb_100000000"
QUERY_SIFT100M="${DATA_DIR}bigann/query.public.10K.u8bin"
GT_SIFT100M="${DATA_DIR}bigann/bigann-100M"
#   SIFT1B
DATASET_SIFT1B="${DATA_DIR}bigann/base.1B.u8bin"
QUERY_SIFT1B="${DATA_DIR}bigann/query.public.10K.u8bin"
GT_SIFT1B="${DATA_DIR}bigann/GT.public.1B.ibin"
#
#
# MARK: >> SPACEV
#   MSSPACEV1M
DATASET_MSSPACEV1M="${DATA_DIR}MSSPACEV1B/spacev1b_base.i8bin.crop_nb_1000000"
QUERY_MSSPACEV1M="${DATA_DIR}MSSPACEV1B/query.i8bin"
GT_MSSPACEV1M="${DATA_DIR}MSSPACEV1B/msspacev-gt-1M"
#   MSSPACEV10M
DATASET_MSSPACEV10M="${DATA_DIR}MSSPACEV1B/spacev1b_base.i8bin.crop_nb_10000000"
QUERY_MSSPACEV10M="${DATA_DIR}MSSPACEV1B/query.i8bin"
GT_MSSPACEV10M="${DATA_DIR}MSSPACEV1B/msspacev-gt-10M"
#   MSSPACEV100M
DATASET_MSSPACEV100M="${DATA_DIR}MSSPACEV1B/spacev1b_base.i8bin.crop_nb_100000000"
QUERY_MSSPACEV100M="${DATA_DIR}MSSPACEV1B/query.i8bin"
GT_MSSPACEV100M="${DATA_DIR}MSSPACEV1B/msspacev-gt-100M"
#   MSSPACEV1B
DATASET_MSSPACEV1B="${DATA_DIR}MSSPACEV1B/spacev1b_base.i8bin"
QUERY_MSSPACEV1B="${DATA_DIR}MSSPACEV1B/query.i8bin"
GT_MSSPACEV1B="${DATA_DIR}MSSPACEV1B/public_query_gt100.bin"
#
#
# MARK: >> TEXT2IMAGE
#   TEXT2IMAGE1M
DATASET_TEXT2IMAGE1M="${DATA_DIR}text2image1B/base.1B.fbin.crop_nb_1000000"
QUERY_TEXT2IMAGE1M="${DATA_DIR}text2image1B/query.public.100K.fbin"
GT_TEXT2IMAGE1M="${DATA_DIR}text2image1B/text2image-1M"
#   TEXT2IMAGE10M
DATASET_TEXT2IMAGE10M="${DATA_DIR}text2image1B/base.1B.fbin.crop_nb_10000000"
QUERY_TEXT2IMAGE10M="${DATA_DIR}text2image1B/query.public.100K.fbin"
GT_TEXT2IMAGE10M="${DATA_DIR}text2image1B/text2image-10M"
#   TEXT2IMAGE100M
DATASET_TEXT2IMAGE100M="${DATA_DIR}text2image1B/base.1B.fbin.crop_nb_100000000"
QUERY_TEXT2IMAGE100M="${DATA_DIR}text2image1B/query.public.100K.fbin"
GT_TEXT2IMAGE100M="${DATA_DIR}text2image1B/text2image-100M"
#   TEXT2IMAGE1B
# DATASET_TEXT2IMAGE1B="${DATA_DIR}text2image1B/base.1B.fbin.crop_nb_100000000"
# QUERY_TEXT2IMAGE1B="${DATA_DIR}text2image1B/query.public.100K.fbin"
# GT_TEXT2IMAGE1B="${DATA_DIR}text2image1B/text2image-100M"
#
#
# MARK: >> MSMARCO
#   MSMARCO1M
DATASET_MSMARCO1M="${DATA_DIR}msmarco_websearch/vectors.bin.crop_nb_1000000"
QUERY_MSMARCO1M="${DATA_DIR}msmarco_websearch/query.bin"
GT_MSMARCO1M="${DATA_DIR}msmarco_websearch/msmarco-1M-gt100"
#   MSMARCO10M
DATASET_MSMARCO10M="${DATA_DIR}msmarco_websearch/vectors.bin.crop_nb_10000000"
QUERY_MSMARCO10M="${DATA_DIR}msmarco_websearch/query.bin"
GT_MSMARCO10M="${DATA_DIR}msmarco_websearch/msmarco-10M-gt100"
#   MSMARCO100M
DATASET_MSMARCO100M="${DATA_DIR}msmarco_websearch/vectors.bin"
QUERY_MSMARCO100M="${DATA_DIR}msmarco_websearch/query.bin"
GT_MSMARCO100M="${DATA_DIR}msmarco_websearch/msmarco-100M-gt100"
#
#
# MARK: >> YFCC
#   YFCC1M
# DATASET_YFCC1M="${DATA_DIR}YFCC100MImages/yfcc100m_vecs_sampled_1m.fbin.crop_nb_1000000"
# QUERY_YFCC1M="${DATA_DIR}YFCC100MImages/yfcc100m_query_vecs.fbin"
# GT_YFCC1M="${DATA_DIR}YFCC100MImages/yfcc100m_query_gt100_sampled_1m.bin"
#   YFCC10M
DATASET_YFCC10M="${DATA_DIR}YFCC100MImages/yfcc100m_vecs_sampled_10m.fbin.crop_nb_10000000"
QUERY_YFCC10M="${DATA_DIR}YFCC100MImages/yfcc100m_query_vecs.fbin"
GT_YFCC10M="${DATA_DIR}YFCC100MImages/yfcc100m_query_gt100_sampled_10m.bin"
#   YFCC100M
DATASET_YFCC100M="${DATA_DIR}YFCC100MImages/yfcc100m_vecs.fbin"
QUERY_YFCC100M="${DATA_DIR}YFCC100MImages/yfcc100m_query_vecs.fbin"
GT_YFCC100M="${DATA_DIR}YFCC100MImages/yfcc100m_query_gt100.bin"

# =====================================================================================================================
cd /users/cfoste18/data/cfoste18/swarm/swarm/build/scripts


# CONSTANT PARAMS
# RECALL_VEC=(0.80 0.90 0.95 0.99 0.995 0.999)
# WORKERS_VEC=(1 2 4 8 16 32)
# TEAM_VEC=(32 16 8 4 2 1)
# TALLY_VEC=(0 0 0 0 0 0)
# TALLY_VEC=(0 2 4 7 13 28) # 80% consensus

# WORKERS_VEC=(1 2 3 4 6 8 12 24)
# TEAM_VEC=(24 12 8 6 4 3 2 1)
# TALLY_VEC=(0 0 0 0 0 0 0 0) # 80% consensus

# #-----------------------------------------------------------------------------------------------------------------------
# # MARK: DEEP
# DATASET_NAME="DEEP10M"
# echo "========================================================="
# echo "__________ RUNNING FOR DATASET=${DATASET_NAME} __________"
# echo "========================================================="
# DATASET_PATH=$DATASET_DEEP10M
# QUERY_PATH=$QUERY_DEEP10M
# GT_PATH=$GT_DEEP10M
# OUT="${LOG_DIR}swarm-${DATASET_NAME}.log"
# GRAPH_NAME="VAMANA"
# GRAPH_PATH="${GRAPH_DIR}DEEP10M-Vamana-R-64-L-128-a-1.05-two_pass-1.graph"
# GRAPH_PATH="${GRAPH_DIR}DEEP100M-Vamana-R-64-L-128-a-1.05-two_pass-1.graph"
# GRAPH_PATH="${GRAPH_DIR}DEEP1B-Vamana-R-64-L-128-a-1.05-two_pass-1.graph"

# RECALL_VEC=(0.99)
# WORKERS_VEC=(1 2 4 8 16 32)
# TEAM_VEC=(32 16 8 4 2 1)

# TALLY_VEC=(0 0 0 0 0 0)
# ./run_swarm -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 -a "${RECALL_VEC[@]}" -T 10000 \
#   --gn $GRAPH_NAME -G $GRAPH_PATH --method "SWARM-BAREBONES" \
#   -m "${WORKERS_VEC[@]}" -t "${TEAM_VEC[@]}" -M "${TALLY_VEC[@]}" -b 64 \
#   -o $RESULTS_DIR 2>&1 | tee -a $OUTLOG

# TALLY_VEC=(0 2 4 7 13 28) # 80% consensus
# ./run_swarm -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 -a "${RECALL_VEC[@]}" -T 10000 \
#   --gn $GRAPH_NAME -G $GRAPH_PATH --method "SWARM-CBT-80" \
#   -m "${WORKERS_VEC[@]}" -t "${TEAM_VEC[@]}" -b 64 \
#   -M "${TALLY_VEC[@]}" \
#   -o $RESULTS_DIR 2>&1 | tee -a $OUTLOG

# TALLY_VEC=(0 0 0 0 0 0)
# DT_VEC=(0 0 16 16 16 16)
# BT_VEC=(2 2 2 2 2 2)
# MT_VEC=(0 0 0 0 0 0)
# ./run_swarm -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 -a "${RECALL_VEC[@]}" -T 10000 \
#   --gn $GRAPH_NAME -G $GRAPH_PATH --method "SWARM-2S" \
#   -m "${WORKERS_VEC[@]}" -t "${TEAM_VEC[@]}" -b 64 \
#   -M "${TALLY_VEC[@]}" \
#   --dt "${DT_VEC[@]}" --bt "${BT_VEC[@]}" --Mt "${MT_VEC[@]}"  \
#   -o $RESULTS_DIR 2>&1 | tee -a $OUTLOG

# TALLY_VEC=(0 2 4 7 13 28) # 80% consensus
# DT_VEC=(0 0 16 16 16 16)
# BT_VEC=(2 2 2 2 2 2)
# MT_VEC=(0 0 0 0 0 0)
# ./run_swarm -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 -a "${RECALL_VEC[@]}" -T 10000 \
#   --gn $GRAPH_NAME -G $GRAPH_PATH --method "SWARM-2S-CBT-80" \
#   -m "${WORKERS_VEC[@]}" -t "${TEAM_VEC[@]}" -b 64 \
#   -M "${TALLY_VEC[@]}" \
#   --dt "${DT_VEC[@]}" --bt "${BT_VEC[@]}" --Mt "${MT_VEC[@]}"  \
#   -o $RESULTS_DIR 2>&1 | tee -a $OUTLOG


# # -----------------------------------------------------------------------------------------------------------------------
# # MARK: SIFT
# DATASET_NAME="SIFT10M"
# echo "========================================================="
# echo "__________ RUNNING FOR DATASET=${DATASET_NAME} __________"
# echo "========================================================="
# DATASET_PATH=$DATASET_SIFT10M
# QUERY_PATH=$QUERY_SIFT10M
# GT_PATH=$GT_SIFT10M
# OUT="${LOG_DIR}swarm-${DATASET_NAME}.log"
# GRAPH_NAME="VAMANA"
# GRAPH_PATH="${GRAPH_DIR}SIFT10M-Vamana-R-64-L-128-a-1.15-two_pass-1.graph"
# # GRAPH_PATH="${GRAPH_DIR}SIFT100M-Vamana-R-64-L-128-a-1.15-two_pass-1.graph"
# # GRAPH_PATH="${GRAPH_DIR}SIFT1B-Vamana-R-64-L-128-a-1.15-two_pass-1.graph"

# RECALL_VEC=(0.99)
# WORKERS_VEC=(1 2 4 8 16 32)
# TEAM_VEC=(32 16 8 4 2 1)

# TALLY_VEC=(0 0 0 0 0 0)
# ./run_swarm -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 -a "${RECALL_VEC[@]}" -T 10000 \
#   --gn $GRAPH_NAME -G $GRAPH_PATH --method "SWARM-BAREBONES" \
#   -m "${WORKERS_VEC[@]}" -t "${TEAM_VEC[@]}" -M "${TALLY_VEC[@]}" -b 64 \
#   -o $RESULTS_DIR 2>&1 | tee -a $OUTLOG

# TALLY_VEC=(0 1 2 4 8 16) # 50% consensus
# ./run_swarm -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 -a "${RECALL_VEC[@]}" -T 10000 \
#   --gn $GRAPH_NAME -G $GRAPH_PATH --method "SWARM-CBT-50" \
#   -m "${WORKERS_VEC[@]}" -t "${TEAM_VEC[@]}" -b 64 \
#   -M "${TALLY_VEC[@]}" \
#   -o $RESULTS_DIR 2>&1 | tee -a $OUTLOG

# TALLY_VEC=(0 2 4 7 13 28) # 80% consensus
# ./run_swarm -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 -a "${RECALL_VEC[@]}" -T 10000 \
#   --gn $GRAPH_NAME -G $GRAPH_PATH --method "SWARM-CBT-80" \
#   -m "${WORKERS_VEC[@]}" -t "${TEAM_VEC[@]}" -b 64 \
#   -M "${TALLY_VEC[@]}" \
#   -o $RESULTS_DIR 2>&1 | tee -a $OUTLOG

# TALLY_VEC=(0 0 0 0 0 0)
# DT_VEC=(0 0 16 16 16 16)
# BT_VEC=(2 2 2 2 2 2)
# MT_VEC=(0 0 0 0 0 0)
# ./run_swarm -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 -a "${RECALL_VEC[@]}" -T 10000 \
#   --gn $GRAPH_NAME -G $GRAPH_PATH --method "SWARM-2S" \
#   -m "${WORKERS_VEC[@]}" -t "${TEAM_VEC[@]}" -b 64 \
#   -M "${TALLY_VEC[@]}" \
#   --dt "${DT_VEC[@]}" --bt "${BT_VEC[@]}" --Mt "${MT_VEC[@]}"  \
#   -o $RESULTS_DIR 2>&1 | tee -a $OUTLOG

# TALLY_VEC=(0 2 4 7 13 28) # 80% consensus
# DT_VEC=(0 0 16 16 16 16)
# BT_VEC=(2 2 2 2 2 2)
# MT_VEC=(0 0 0 0 0 0)
# ./run_swarm -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 -a "${RECALL_VEC[@]}" -T 10000 \
#   --gn $GRAPH_NAME -G $GRAPH_PATH --method "SWARM-2S-CBT-80" \
#   -m "${WORKERS_VEC[@]}" -t "${TEAM_VEC[@]}" -b 64 \
#   -M "${TALLY_VEC[@]}" \
#   --dt "${DT_VEC[@]}" --bt "${BT_VEC[@]}" --Mt "${MT_VEC[@]}"  \
#   -o $RESULTS_DIR 2>&1 | tee -a $OUTLOG


# -----------------------------------------------------------------------------------------------------------------------
# MARK: MSSPACEV
DATASET_NAME="MSSPACEV10M"
echo "========================================================="
echo "__________ RUNNING FOR DATASET=${DATASET_NAME} __________"
echo "========================================================="
DATASET_PATH=$DATASET_MSSPACEV10M
QUERY_PATH=$QUERY_MSSPACEV10M
GT_PATH=$GT_MSSPACEV10M
OUT="${LOG_DIR}swarm-${DATASET_NAME}.log"
GRAPH_NAME="VAMANA"
GRAPH_PATH="${GRAPH_DIR}MSSPACEV10M-Vamana-R-64-L-128-a-1.1-two_pass-1.graph"
# GRAPH_PATH="${GRAPH_DIR}MSSPACEV100M-Vamana-R-64-L-128-a-1.1-two_pass-1.graph"
# GRAPH_PATH="${GRAPH_DIR}MSSPACEV1B-Vamana-R-64-L-128-a-1.1-two_pass-1.graph"

RECALL_VEC=(0.99)
WORKERS_VEC=(1 2 4 8 16)
TEAM_VEC=(32 16 8 4 2)

TALLY_VEC=(0 0 0 0 0 0)
./run_swarm -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 -a "${RECALL_VEC[@]}" -T 10000 \
  --gn $GRAPH_NAME -G $GRAPH_PATH --method "SWARM-BAREBONES" \
  -m "${WORKERS_VEC[@]}" -t "${TEAM_VEC[@]}" -M "${TALLY_VEC[@]}" -b 64 \
  -o $RESULTS_DIR 2>&1 | tee -a $OUTLOG

# TALLY_VEC=(0 0 4 7 13 28) # 80% consensus
# ./run_swarm -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 -a "${RECALL_VEC[@]}" -T 10000 \
#   --gn $GRAPH_NAME -G $GRAPH_PATH --method "SWARM-C-80" \
#   -m "${WORKERS_VEC[@]}" -t "${TEAM_VEC[@]}" -M "${TALLY_VEC[@]}" -b 64 \
#   -o $RESULTS_DIR 2>&1 | tee -a $OUTLOG

# TALLY_VEC=(0 0 2 4 8) # 50% consensus
# ./run_swarm -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 -a "${RECALL_VEC[@]}" -T 10000 \
#   --gn $GRAPH_NAME -G $GRAPH_PATH --method "SWARM-C-80" \
#   -m "${WORKERS_VEC[@]}" -t "${TEAM_VEC[@]}" -M "${TALLY_VEC[@]}" -b 64 \
#   -o $RESULTS_DIR 2>&1 | tee -a $OUTLOG

# TALLY_VEC=(0 0 2 4 8) # 50% consensus
# DT_VEC=(16 16 16 16 16)
# BT_VEC=(2 2 2 2 2)
# MT_VEC=(0 0 0 0 0)
# ./run_swarm -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 -a "${RECALL_VEC[@]}" -T 10000 \
#   --gn $GRAPH_NAME -G $GRAPH_PATH --method "SWARM-C-50-2S" \
#   -m "${WORKERS_VEC[@]}" -t "${TEAM_VEC[@]}" -M "${TALLY_VEC[@]}" -b 64 \
#   --dt "${DT_VEC[@]}" --bt "${BT_VEC[@]}" --Mt "${MT_VEC[@]}"  \
#   -o $RESULTS_DIR 2>&1 | tee -a $OUTLOG


# TALLY_VEC=(0 2 4 7 13 28) # 80% consensus
# ./run_swarm -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 1 -a "${RECALL_VEC[@]}" -T 10000 \
#   --gn $GRAPH_NAME -G $GRAPH_PATH --method "SWARM-K" \
#   -m "${WORKERS_VEC[@]}" -t "${TEAM_VEC[@]}" -b 64 \
#   -M "${TALLY_VEC[@]}" \
#   -o $RESULTS_DIR 2>&1 | tee -a $OUTLOG

# TALLY_VEC=(0 2 4 7 13 28) # 80% consensus
# ./run_swarm -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 -a "${RECALL_VEC[@]}" -T 10000 \
#   --gn $GRAPH_NAME -G $GRAPH_PATH --method "SWARM-K" \
#   -m "${WORKERS_VEC[@]}" -t "${TEAM_VEC[@]}" -b 64 \
#   -M "${TALLY_VEC[@]}" \
#   -o $RESULTS_DIR 2>&1 | tee -a $OUTLOG

# TALLY_VEC=(0 0 0 0 0 0) # 80% consensus
# ./run_swarm -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 100 -a "${RECALL_VEC[@]}" -T 10000 \
#   --gn $GRAPH_NAME -G $GRAPH_PATH --method "SWARM-K" \
#   -m "${WORKERS_VEC[@]}" -t "${TEAM_VEC[@]}" -b 64 \
#   -M "${TALLY_VEC[@]}" \
#   -o $RESULTS_DIR 2>&1 | tee -a $OUTLOG

# TALLY_VEC=(0 0 0 0 0 0)
# DT_VEC=(0 0 16 16 16 16)
# BT_VEC=(2 2 2 2 2 2)
# MT_VEC=(0 0 0 0 0 0)
# ./run_swarm -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 -a "${RECALL_VEC[@]}" -T 10000 \
#   --gn $GRAPH_NAME -G $GRAPH_PATH --method "SWARM-2S" \
#   -m "${WORKERS_VEC[@]}" -t "${TEAM_VEC[@]}" -b 64 \
#   -M "${TALLY_VEC[@]}" \
#   --dt "${DT_VEC[@]}" --bt "${BT_VEC[@]}" --Mt "${MT_VEC[@]}"  \
#   -o $RESULTS_DIR 2>&1 | tee -a $OUTLOG

# TALLY_VEC=(0 2 4 7 13 28) # 80% consensus
# DT_VEC=(0 0 16 16 16 16)
# BT_VEC=(2 2 2 2 2 2)
# MT_VEC=(0 0 0 0 0 0)
# ./run_swarm -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 -a "${RECALL_VEC[@]}" -T 10000 \
#   --gn $GRAPH_NAME -G $GRAPH_PATH --method "SWARM-2S-CBT-80" \
#   -m "${WORKERS_VEC[@]}" -t "${TEAM_VEC[@]}" -b 64 \
#   -M "${TALLY_VEC[@]}" \
#   --dt "${DT_VEC[@]}" --bt "${BT_VEC[@]}" --Mt "${MT_VEC[@]}"  \
#   -o $RESULTS_DIR 2>&1 | tee -a $OUTLOG

# # -----------------------------------------------------------------------------------------------------------------------
# # MARK: TEXT2IMAGE
# DATASET_NAME="TEXT2IMAGE10M"
# echo "========================================================="
# echo "__________ RUNNING FOR DATASET=${DATASET_NAME} __________"
# echo "========================================================="
# DATASET_PATH=$DATASET_TEXT2IMAGE10M
# QUERY_PATH=$QUERY_TEXT2IMAGE10M
# GT_PATH=$GT_TEXT2IMAGE10M
# OUT="${LOG_DIR}swarm-term-${DATASET_NAME}.log"
# GRAPH_NAME="VAMANA"
# GRAPH_PATH="${GRAPH_DIR}TEXT2IMAGE10M-Vamana-R-100-L-200-a-1-two_pass-1.graph"
# # GRAPH_PATH="${GRAPH_DIR}TEXT2IMAGE100M-Vamana-R-100-L-200-a-1-two_pass-1.graph"

# RECALL_VEC=(0.99)
# WORKERS_VEC=(1 2 4 8 16 32)
# TEAM_VEC=(32 16 8 4 2 1)

# TALLY_VEC=(0 0 0 0 0 0)
# ./run_swarm -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 -a "${RECALL_VEC[@]}" -T 10000 \
#   --gn $GRAPH_NAME -G $GRAPH_PATH --method "SWARM-BAREBONES" \
#   -m "${WORKERS_VEC[@]}" -t "${TEAM_VEC[@]}" -M "${TALLY_VEC[@]}" -b 64 \
#   -o $RESULTS_DIR 2>&1 | tee -a $OUTLOG

# TALLY_VEC=(0 2 4 7 13 28) # 80% consensus
# ./run_swarm -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 -a "${RECALL_VEC[@]}" -T 10000 \
#   --gn $GRAPH_NAME -G $GRAPH_PATH --method "SWARM-CBT-80" \
#   -m "${WORKERS_VEC[@]}" -t "${TEAM_VEC[@]}" -b 64 \
#   -M "${TALLY_VEC[@]}" \
#   -o $RESULTS_DIR 2>&1 | tee -a $OUTLOG

# TALLY_VEC=(0 0 0 0 0 0)
# DT_VEC=(0 0 16 16 16 16)
# BT_VEC=(2 2 2 2 2 2)
# MT_VEC=(0 0 0 0 0 0)
# ./run_swarm -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 -a "${RECALL_VEC[@]}" -T 10000 \
#   --gn $GRAPH_NAME -G $GRAPH_PATH --method "SWARM-2S" \
#   -m "${WORKERS_VEC[@]}" -t "${TEAM_VEC[@]}" -b 64 \
#   -M "${TALLY_VEC[@]}" \
#   --dt "${DT_VEC[@]}" --bt "${BT_VEC[@]}" --Mt "${MT_VEC[@]}"  \
#   -o $RESULTS_DIR 2>&1 | tee -a $OUTLOG

# TALLY_VEC=(0 2 4 7 13 28) # 80% consensus
# DT_VEC=(0 0 16 16 16 16)
# BT_VEC=(2 2 2 2 2 2)
# MT_VEC=(0 0 0 0 0 0)
# ./run_swarm -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 -a "${RECALL_VEC[@]}" -T 10000 \
#   --gn $GRAPH_NAME -G $GRAPH_PATH --method "SWARM-2S-CBT-80" \
#   -m "${WORKERS_VEC[@]}" -t "${TEAM_VEC[@]}" -b 64 \
#   -M "${TALLY_VEC[@]}" \
#   --dt "${DT_VEC[@]}" --bt "${BT_VEC[@]}" --Mt "${MT_VEC[@]}"  \
#   -o $RESULTS_DIR 2>&1 | tee -a $OUTLOG

# # -----------------------------------------------------------------------------------------------------------------------
# # MARK: MSMARCO
# DATASET_NAME="MSMARCO10M"
# echo "========================================================="
# echo "__________ RUNNING FOR DATASET=${DATASET_NAME} __________"
# echo "========================================================="
# DATASET_PATH=$DATASET_MSMARCO10M
# QUERY_PATH=$QUERY_MSMARCO10M
# GT_PATH=$GT_MSMARCO10M
# OUT="${LOG_DIR}swarm-${DATASET_NAME}.log"
# GRAPH_NAME="VAMANA"
# GRAPH_PATH="${GRAPH_DIR}MSMARCO10M-Vamana-R-64-L-128-a-1-two_pass-0.graph" 
# # GRAPH_PATH="${GRAPH_DIR}MSMARCO100M-Vamana-R-64-L-128-a-1-two_pass-0.graph" 

# RECALL_VEC=(0.99)
# WORKERS_VEC=(1 2 4 8 16 32)
# TEAM_VEC=(32 16 8 4 2 1)

# TALLY_VEC=(0 0 0 0 0 0)
# ./run_swarm -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 -a "${RECALL_VEC[@]}" -T 10000 \
#   --gn $GRAPH_NAME -G $GRAPH_PATH --method "SWARM-BAREBONES" \
#   -m "${WORKERS_VEC[@]}" -t "${TEAM_VEC[@]}" -M "${TALLY_VEC[@]}" -b 64 \
#   -o $RESULTS_DIR 2>&1 | tee -a $OUTLOG

# TALLY_VEC=(0 2 4 7 13 28) # 80% consensus
# ./run_swarm -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 -a "${RECALL_VEC[@]}" -T 10000 \
#   --gn $GRAPH_NAME -G $GRAPH_PATH --method "SWARM-CBT-80" \
#   -m "${WORKERS_VEC[@]}" -t "${TEAM_VEC[@]}" -b 64 \
#   -M "${TALLY_VEC[@]}" \
#   -o $RESULTS_DIR 2>&1 | tee -a $OUTLOG

# TALLY_VEC=(0 0 0 0 0 0)
# DT_VEC=(0 0 16 16 16 16)
# BT_VEC=(2 2 2 2 2 2)
# MT_VEC=(0 0 0 0 0 0)
# ./run_swarm -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 -a "${RECALL_VEC[@]}" -T 10000 \
#   --gn $GRAPH_NAME -G $GRAPH_PATH --method "SWARM-2S" \
#   -m "${WORKERS_VEC[@]}" -t "${TEAM_VEC[@]}" -b 64 \
#   -M "${TALLY_VEC[@]}" \
#   --dt "${DT_VEC[@]}" --bt "${BT_VEC[@]}" --Mt "${MT_VEC[@]}"  \
#   -o $RESULTS_DIR 2>&1 | tee -a $OUTLOG

# TALLY_VEC=(0 2 4 7 13 28) # 80% consensus
# DT_VEC=(0 0 16 16 16 16)
# BT_VEC=(2 2 2 2 2 2)
# MT_VEC=(0 0 0 0 0 0)
# ./run_swarm -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 -a "${RECALL_VEC[@]}" -T 10000 \
#   --gn $GRAPH_NAME -G $GRAPH_PATH --method "SWARM-2S-CBT-80" \
#   -m "${WORKERS_VEC[@]}" -t "${TEAM_VEC[@]}" -b 64 \
#   -M "${TALLY_VEC[@]}" \
#   --dt "${DT_VEC[@]}" --bt "${BT_VEC[@]}" --Mt "${MT_VEC[@]}"  \
#   -o $RESULTS_DIR 2>&1 | tee -a $OUTLOG


# # -----------------------------------------------------------------------------------------------------------------------
# # MARK: YFCC
# DATASET_NAME="YFCC10M"
# echo "========================================================="
# echo "__________ RUNNING FOR DATASET=${DATASET_NAME} __________"
# echo "========================================================="
# DATASET_PATH=$DATASET_YFCC10M
# QUERY_PATH=$QUERY_YFCC10M
# GT_PATH=$GT_YFCC10M
# OUT="${LOG_DIR}swarm-${DATASET_NAME}.log"
# GRAPH_NAME="VAMANA"
# GRAPH_PATH="${GRAPH_DIR}YFCC10M-Vamana-R-64-L-128-a-1.1-two_pass-1.graph"
# # GRAPH_PATH="${GRAPH_DIR}YFCC100M-Vamana-R-64-L-128-a-1.1-two_pass-0.graph"

# RECALL_VEC=(0.99)
# WORKERS_VEC=(1 2 4 8 16 32)
# TEAM_VEC=(32 16 8 4 2 1)

# TALLY_VEC=(0 0 0 0 0 0)
# ./run_swarm -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 -a "${RECALL_VEC[@]}" -T 10000 \
#   --gn $GRAPH_NAME -G $GRAPH_PATH --method "SWARM-BAREBONES" \
#   -m "${WORKERS_VEC[@]}" -t "${TEAM_VEC[@]}" -M "${TALLY_VEC[@]}" -b 64 \
#   -o $RESULTS_DIR 2>&1 | tee -a $OUTLOG

# TALLY_VEC=(0 2 4 7 13 28) # 80% consensus
# ./run_swarm -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 -a "${RECALL_VEC[@]}" -T 10000 \
#   --gn $GRAPH_NAME -G $GRAPH_PATH --method "SWARM-CBT-80" \
#   -m "${WORKERS_VEC[@]}" -t "${TEAM_VEC[@]}" -b 64 \
#   -M "${TALLY_VEC[@]}" \
#   -o $RESULTS_DIR 2>&1 | tee -a $OUTLOG

# TALLY_VEC=(0 0 0 0 0 0)
# DT_VEC=(0 0 16 16 16 16)
# BT_VEC=(2 2 2 2 2 2)
# MT_VEC=(0 0 0 0 0 0)
# ./run_swarm -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 -a "${RECALL_VEC[@]}" -T 10000 \
#   --gn $GRAPH_NAME -G $GRAPH_PATH --method "SWARM-2S" \
#   -m "${WORKERS_VEC[@]}" -t "${TEAM_VEC[@]}" -b 64 \
#   -M "${TALLY_VEC[@]}" \
#   --dt "${DT_VEC[@]}" --bt "${BT_VEC[@]}" --Mt "${MT_VEC[@]}"  \
#   -o $RESULTS_DIR 2>&1 | tee -a $OUTLOG

# TALLY_VEC=(0 2 4 7 13 28) # 80% consensus
# DT_VEC=(0 0 16 16 16 16)
# BT_VEC=(2 2 2 2 2 2)
# MT_VEC=(0 0 0 0 0 0)
# ./run_swarm -D $DATASET_NAME -P $DATASET_PATH -Q $QUERY_PATH --gt_path $GT_PATH -k 10 -a "${RECALL_VEC[@]}" -T 10000 \
#   --gn $GRAPH_NAME -G $GRAPH_PATH --method "SWARM-2S-CBT-80" \
#   -m "${WORKERS_VEC[@]}" -t "${TEAM_VEC[@]}" -b 64 \
#   -M "${TALLY_VEC[@]}" \
#   --dt "${DT_VEC[@]}" --bt "${BT_VEC[@]}" --Mt "${MT_VEC[@]}"  \
#   -o $RESULTS_DIR 2>&1 | tee -a $OUTLOG