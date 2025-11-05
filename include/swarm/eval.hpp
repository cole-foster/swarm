#pragma once
///@file eval.hpp
///@author Cole Foster (cole_foster@brown.edu)
///@brief 
///@version 0.1
///@date 2025-10-28
///
///@copyright Copyright (c) 2025
///
///

#include <swarm/common.hpp>
#include <swarm/dataset.hpp>

namespace swarm {



class Eval {
 public:

  Eval(const Dataset* dataset) : dataset_(dataset), dataset_name_(dataset->get_dataset_name()) {};
  ~Eval() {
    if (queries_) delete[] queries_;
  }

  // load the queries from path
  std::vector<const data_t*> load_queries(std::string path);
  void load_groundtruth(std::string path);

  std::vector<const data_t*> get_queries();
  double measure_recall(const std::vector<std::vector<pair_t>>& results, size_t k);
  double measure_recall_duplicates(const std::vector<std::vector<pair_t>>& results, size_t k);
  double measure_recall_duplicates_slow(const std::vector<std::vector<pair_t>>& results, size_t k);

  // getters
  size_t get_num_queries() const { return num_queries_; }
  size_t get_k() const { return gt_k_; }


 private:
  const Dataset* dataset_{nullptr};
  DatasetName dataset_name_{DatasetName::invalid};

  data_t* queries_{nullptr};             
  size_t num_queries_ = 0;       
  size_t dimension_ = 0;

  size_t gt_k_;                                        
  std::vector<std::vector<index_t>> gt_neighbors_{};  
  std::vector<std::vector<float>> gt_distances_{};    
}; // class Eval





}; // namespace swarm