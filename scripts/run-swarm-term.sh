# Cole Foster
# March 23rd, 2026
DATA_DIR="/jobtmp/cfoste18/datasets/"
GRAPH_DIR="/users/cfoste18/data/cfoste18/swarm/graphs/"
# RESULTS_DIR="/users/cfoste18/scratch/swarm/results/"
RESULTS_DIR="/users/cfoste18/data/cfoste18/swarm/"
LOG_DIR="/users/cfoste18/data/cfoste18/swarm/logs/"

# ================================== DATASETS =====================================================

# MARK: >> DEEP
#   DEEP10M
DATASET_DEEP10M="${DATA_DIR}deep1b/base.1B.fbin.crop_nb_10000000"
QUERY_DEEP10M="${DATA_DIR}deep1b/query.public.10K.fbin"
GT_DEEP10M="${DATA_DIR}deep1b/deep-10M"
#   DEEP100M
DATASET_DEEP100M="/users/cfoste18/scratch/datasets/deep1b/base.1B.fbin.crop_nb_100000000"
QUERY_DEEP100M="/users/cfoste18/scratch/datasets/deep1b/query.public.10K.fbin"
GT_DEEP100M="/users/cfoste18/scratch/datasets/deep1b/deep-100M"
#   DEEP1B
DATASET_DEEP1B="/users/cfoste18/scratch/datasets/deep1b/base.1B.fbin"
QUERY_DEEP1B="/users/cfoste18/scratch/datasets/deep1b/query.public.10K.fbin"
GT_DEEP1B="/users/cfoste18/scratch/datasets/deep1b/deep_new_groundtruth.public.10K.bin"
#
#
# MARK: >> SIFT
#   SIFT10M
DATASET_SIFT10M="/users/cfoste18/scratch/datasets/bigann/base.1B.u8bin.crop_nb_10000000"
QUERY_SIFT10M="/users/cfoste18/scratch/datasets/bigann/query.public.10K.u8bin"
GT_SIFT10M="/users/cfoste18/scratch/datasets/bigann/bigann-10M"
#   SIFT100M
DATASET_SIFT100M="/users/cfoste18/scratch/datasets/bigann/base.1B.u8bin.crop_nb_100000000"
QUERY_SIFT100M="/users/cfoste18/scratch/datasets/bigann/query.public.10K.u8bin"
GT_SIFT100M="/users/cfoste18/scratch/datasets/bigann/bigann-100M"
#   SIFT1B
DATASET_SIFT1B="/users/cfoste18/scratch/datasets/bigann/base.1B.u8bin"
QUERY_SIFT1B="/users/cfoste18/scratch/datasets/bigann/query.public.10K.u8bin"
GT_SIFT1B="/users/cfoste18/scratch/datasets/bigann/GT.public.1B.ibin"
#
#
# MARK: >> SPACEV
#   MSSPACEV1M
DATASET_MSSPACEV1M="/users/cfoste18/scratch/datasets/MSSPACEV1B/spacev1b_base.i8bin.crop_nb_1000000"
QUERY_MSSPACEV1M="/users/cfoste18/scratch/datasets/MSSPACEV1B/query.i8bin"
GT_MSSPACEV1M="/users/cfoste18/scratch/datasets/MSSPACEV1B/msspacev-gt-1M"
#   MSSPACEV10M
DATASET_MSSPACEV10M="/users/cfoste18/scratch/datasets/MSSPACEV1B/spacev1b_base.i8bin.crop_nb_10000000"
QUERY_MSSPACEV10M="/users/cfoste18/scratch/datasets/MSSPACEV1B/query.i8bin"
GT_MSSPACEV10M="/users/cfoste18/scratch/datasets/MSSPACEV1B/msspacev-gt-10M"
#   MSSPACEV100M
DATASET_MSSPACEV100M="/users/cfoste18/scratch/datasets/MSSPACEV1B/spacev1b_base.i8bin.crop_nb_100000000"
QUERY_MSSPACEV100M="/users/cfoste18/scratch/datasets/MSSPACEV1B/query.i8bin"
GT_MSSPACEV100M="/users/cfoste18/scratch/datasets/MSSPACEV1B/msspacev-gt-100M"
#   MSSPACEV1B
DATASET_MSSPACEV1B="/users/cfoste18/scratch/datasets/MSSPACEV1B/spacev1b_base.i8bin"
QUERY_MSSPACEV1B="/users/cfoste18/scratch/datasets/MSSPACEV1B/query.i8bin"
GT_MSSPACEV1B="/users/cfoste18/scratch/datasets/MSSPACEV1B/public_query_gt100.bin"
#
#
# MARK: >> TEXT2IMAGE
#   TEXT2IMAGE1M
DATASET_TEXT2IMAGE1M="/users/cfoste18/scratch/datasets/text2image1B/base.1B.fbin.crop_nb_1000000"
QUERY_TEXT2IMAGE1M="/users/cfoste18/scratch/datasets/text2image1B/query.public.100K.fbin"
GT_TEXT2IMAGE1M="/users/cfoste18/scratch/datasets/text2image1B/text2image-1M"
#   TEXT2IMAGE10M
DATASET_TEXT2IMAGE10M="/users/cfoste18/scratch/datasets/text2image1B/base.1B.fbin.crop_nb_10000000"
QUERY_TEXT2IMAGE10M="/users/cfoste18/scratch/datasets/text2image1B/query.public.100K.fbin"
GT_TEXT2IMAGE10M="/users/cfoste18/scratch/datasets/text2image1B/text2image-10M"
#   TEXT2IMAGE100M
DATASET_TEXT2IMAGE100M="/users/cfoste18/scratch/datasets/text2image1B/base.1B.fbin.crop_nb_100000000"
QUERY_TEXT2IMAGE100M="/users/cfoste18/scratch/datasets/text2image1B/query.public.100K.fbin"
GT_TEXT2IMAGE100M="/users/cfoste18/scratch/datasets/text2image1B/text2image-100M"
#   TEXT2IMAGE1B
# DATASET_TEXT2IMAGE1B="/users/cfoste18/scratch/datasets/text2image1B/base.1B.fbin.crop_nb_100000000"
# QUERY_TEXT2IMAGE1B="/users/cfoste18/scratch/datasets/text2image1B/query.public.100K.fbin"
# GT_TEXT2IMAGE1B="/users/cfoste18/scratch/datasets/text2image1B/text2image-100M"
#
#
# MARK: >> MSMARCO
#   MSMARCO1M
DATASET_MSMARCO1M="/users/cfoste18/scratch/datasets/msmarco_websearch/vectors.bin.crop_nb_1000000"
QUERY_MSMARCO1M="/users/cfoste18/scratch/datasets/msmarco_websearch/query.bin"
GT_MSMARCO1M="/users/cfoste18/scratch/datasets/msmarco_websearch/msmarco-1M-gt100"
#   MSMARCO10M
DATASET_MSMARCO10M="/users/cfoste18/scratch/datasets/msmarco_websearch/vectors.bin.crop_nb_10000000"
QUERY_MSMARCO10M="/users/cfoste18/scratch/datasets/msmarco_websearch/query.bin"
GT_MSMARCO10M="/users/cfoste18/scratch/datasets/msmarco_websearch/msmarco-10M-gt100"
#   MSMARCO100M
DATASET_MSMARCO100M="/users/cfoste18/scratch/datasets/msmarco_websearch/vectors.bin"
QUERY_MSMARCO100M="/users/cfoste18/scratch/datasets/msmarco_websearch/query.bin"
GT_MSMARCO100M="/users/cfoste18/scratch/datasets/msmarco_websearch/msmarco-100M-gt100"
#
#
# MARK: >> YFCC
#   YFCC1M
# DATASET_YFCC1M="/users/cfoste18/scratch/datasets/YFCC100MImages/yfcc100m_vecs_sampled_1m.fbin.crop_nb_1000000"
# QUERY_YFCC1M="/users/cfoste18/scratch/datasets/YFCC100MImages/yfcc100m_query_vecs.fbin"
# GT_YFCC1M="/users/cfoste18/scratch/datasets/YFCC100MImages/yfcc100m_query_gt100_sampled_1m.bin"
#   YFCC10M
DATASET_YFCC10M="/users/cfoste18/scratch/datasets/YFCC100MImages/yfcc100m_vecs_sampled_10m.fbin.crop_nb_10000000"
QUERY_YFCC10M="/users/cfoste18/scratch/datasets/YFCC100MImages/yfcc100m_query_vecs.fbin"
GT_YFCC10M="/users/cfoste18/scratch/datasets/YFCC100MImages/yfcc100m_query_gt100_sampled_10m.bin"
#   YFCC100M
DATASET_YFCC100M="/users/cfoste18/scratch/datasets/YFCC100MImages/yfcc100m_vecs.fbin"
QUERY_YFCC100M="/users/cfoste18/scratch/datasets/YFCC100MImages/yfcc100m_query_vecs.fbin"
GT_YFCC100M="/users/cfoste18/scratch/datasets/YFCC100MImages/yfcc100m_query_gt100.bin"

# =====================================================================================================================
cd /users/cfoste18/data/cfoste18/swarm/swarm/build/scripts















