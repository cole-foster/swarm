///@file eval.cpp
///@author Cole Foster (cole_foster@brown.edu)
///@brief
///@version 0.1
///@date 2025-10-28
///
///@copyright Copyright (c) 2025
///
///

#include <swarm/eval.hpp>
#include <swarm/utils.hpp>

#include <cmath>
#include <unordered_set>


namespace swarm {

// load the queries from path
std::vector<const data_t*> Eval::load_queries(std::string path) { 
  if (dataset_name_ == DatasetName::MSSPACEV1M) {
    num_queries_ = 0;
    dimension_ = 100;
    utils::load_dataset_i8bin(path, queries_, num_queries_, dimension_);
  } else {
    throw std::runtime_error("Loader not initialized for dataset: " + to_string(dataset_name_));
  }
  return get_queries(); 
}

std::vector<const data_t*> Eval::get_queries() {
  if (!queries_) return {};
  std::vector<const data_t*> vec_queries(num_queries_);
  for (size_t i = 0; i < num_queries_; i++) {
    vec_queries[i] = queries_ + i*dimension_;
  }
  return vec_queries;
}

void Eval::load_groundtruth(std::string path) {
  if (dataset_name_ == DatasetName::MSSPACEV1M) {
    utils::load_groundtruth(path, gt_k_, gt_neighbors_, gt_distances_);
  } else {
    throw std::runtime_error("Loader not initialized for dataset: " + to_string(dataset_name_));
  }
}

// measure the average recall of the results given
double Eval::measure_recall(const std::vector<std::vector<pair_t>>& results, size_t k) {
  if (gt_neighbors_.empty()) throw std::runtime_error("Eval() has no GT loaded\n");
  size_t num_queries = results.size();
  if (num_queries > num_queries_) throw std::runtime_error("Too many results given to Eval()\n");
  if (k > gt_k_) throw std::runtime_error("Too many neighbors (k) given to Eval()\n");

  // measuring average recall
  size_t hit_count = 0;
  for (size_t q = 0; q < num_queries; q++) {
    const std::vector<index_t>& gt_knn = gt_neighbors_[q]; // gt results
    std::vector<pair_t> est_vec = results[q];
    if (est_vec.size() > k) est_vec.resize(k);  // trimming: assuming elements are ordered by distance, if > k

    // remove duplicates frome est_knn
    std::vector<index_t> est_knn;
    for (size_t i = 0; i < est_vec.size(); i++) {
      index_t val1 = est_vec[i].second;
      if (val1 == INVALID_INDEX) continue;
      est_knn.push_back(val1);

      // invalidate the duplicate results
      for (size_t j = i + 1; j < est_vec.size(); j++) {
        if (val1 == est_vec[j].second) {
          est_vec[j].second = INVALID_INDEX;
        }
      }
    }

    // use double pointer to measure recall
    size_t it_est = 0, it_gt = 0;
    while (it_est < est_knn.size() && it_est < k) {
      bool flag_stop = false;

      // incremenet it_gt to match it_est
      while (est_knn[it_est] != gt_knn[it_gt]) {
        it_gt++;
        if (it_gt >= gt_knn.size() || it_gt >= k) {
          flag_stop = true;
          break;
        }
      }
      if (flag_stop) break;

      // mark as correct (if correct)
      if (est_knn[it_est] == gt_knn[it_gt]) {
        hit_count++;
      }
      it_est++;
    }
  }
  double recall = (double) hit_count / (double) (num_queries * k);
  return recall;
}

// L2 distance to identify duplicate vectors
static bool is_duplicate(const data_t* vec1, const data_t* vec2, size_t dimension) {

  float dist = 0;
  for (size_t d = 0; d < dimension; d++) {
    float t = vec1[d] - vec2[d];
    dist += t * t;
  }
  dist = std::sqrt(dist);
  
  bool duplicate = (dist < 0.0001);
  return duplicate;
}


double Eval::measure_recall_duplicates(const std::vector<std::vector<pair_t>>& results, size_t k) {
  if (gt_neighbors_.empty()) throw std::runtime_error("Eval() has no GT loaded\n");
  size_t num_queries = results.size();
  if (num_queries > num_queries_) throw std::runtime_error("Too many results given to Eval()\n");
  if (k > gt_k_) throw std::runtime_error("Too many neighbors (k) given to Eval()\n");

  const size_t dim = dataset_->get_dimension();

  // measuring average recall
  size_t hit_count = 0;
  for (size_t q = 0; q < num_queries; q++) {
    const std::vector<index_t>& gt_knn = gt_neighbors_[q]; // gt results
    std::vector<pair_t> est_vec = results[q];
    if (est_vec.size() > k) est_vec.resize(k);  // trimming: assuming elements are ordered by distance, if > k

    // remove duplicates frome est_knn
    std::vector<index_t> est_knn;
    for (size_t i = 0; i < est_vec.size(); i++) {
      index_t val1 = est_vec[i].second;
      if (val1 == INVALID_INDEX) continue;
      est_knn.push_back(val1);

      // invalidate the duplicate results
      for (size_t j = i + 1; j < est_vec.size(); j++) {
        if (val1 == est_vec[j].second) {
          est_vec[j].second = INVALID_INDEX;
        }
      }
    }

    // use double pointer to measure recall
    size_t it_est = 0, it_gt = 0;
    while (it_est < est_knn.size() && it_est < k) {
      const index_t est_neighbor = est_knn[it_est];
      const data_t* est_neighbor_ptr = dataset_->get_index_data_ptr(est_neighbor);
      bool flag_stop = false;
      bool flag_duplicate = false;

      // increment so that it_gt matches it_est
      while (est_neighbor != gt_knn[it_gt]) {
        if (is_duplicate(est_neighbor_ptr, dataset_->get_index_data_ptr(gt_knn[it_gt]), dim)) {
          flag_duplicate = true;
          break;
        } else {
          it_gt++;
          if (it_gt >= gt_knn.size() || it_gt >= k) {
            flag_stop = true;
            break;
          }
        }
      }
      if (flag_stop) break;

      // mark as correct (if correct)
      if (est_neighbor == gt_knn[it_gt] || flag_duplicate) {
        hit_count++;
      }
      it_est++;
    }
  }
  double recall = (double) hit_count / (double) (num_queries * k);
  return recall;
}

double Eval::measure_recall_duplicates_slow(const std::vector<std::vector<pair_t>>& results, size_t k) {
  if (gt_neighbors_.empty()) throw std::runtime_error("Eval() has no GT loaded\n");
  size_t num_queries = results.size();
  if (num_queries > num_queries_) throw std::runtime_error("Too many results given to Eval()\n");
  if (k > gt_k_) throw std::runtime_error("Too many neighbors (k) given to Eval()\n");

  const size_t dim = dataset_->get_dimension();

  // measuring average recall
  size_t hit_count = 0;
  for (size_t q = 0; q < num_queries; q++) {

    // if (q < 10) {
    //   printf("GT=%u, %.4f, EST=%u, %.4f\n", gt_neighbors_[q][0], gt_distances_[q][0], results[q][0].second, results[q][0].first);
    // }

    // gt results
    std::vector<index_t> gt_knn = gt_neighbors_[q]; 
    if (gt_knn.size() > k) gt_knn.resize(k);  // trimming: assuming elements are ordered by distance, if > k

    // est results, no duplicates
    std::vector<index_t> est_knn;
    {
      std::vector<pair_t> est_vec = results[q];
      if (est_vec.size() > k) est_vec.resize(k);  // trimming: assuming elements are ordered by distance, if > k

      std::unordered_set<index_t> setid;
      for (auto v : est_vec) {
        setid.insert(v.second);
      }
      est_knn.clear();
      est_knn.insert(est_knn.begin(), setid.begin(), setid.end());
    }

    // now, measure recall
    for (index_t est_neighbor : est_knn) {
      bool flag_found = false;

      // check if it matches the id of any of them
      if (std::find(gt_knn.begin(), gt_knn.end(), est_neighbor) != gt_knn.end()) {
        hit_count++;
        flag_found = true;
      }

      // check if it is a duplicate of any of them
      // if (!flag_found) {
      //   const data_t* est_neighbor_ptr = dataset_->get_index_data_ptr(est_neighbor);
      //   for (index_t gtn : gt_knn) {
      //     if (is_duplicate(est_neighbor_ptr, dataset_->get_index_data_ptr(gt_knn[gtn]), dim)) {
      //       hit_count++;
      //       flag_found = true;
      //       break;
      //     }
      //   }
      // }
    }
  }
  double recall = (double) hit_count / (double) (num_queries * k);
  return recall;
}

};  // namespace swarm