///@file beam-search.hpp
///@author Cole Foster (cole_foster@brown.edu)
///@brief
///@version 0.1
///@date 2025-10-24
///
///@copyright Copyright (c) 2025
///
///

#include "common.hpp"
#include "dataset.hpp"
#include "graph.hpp"
#include "list.hpp"


#include <queue>


/*

  To DO:
  - move it all to the .cpp file
  - worker thread functions cannot be class member functions

*/


namespace swarm {


/// BeamSearch
/// Only one instance may exist at a time
///
class BeamSearch {
 public:
  BeamSearch() = delete;  // needs to have a dataset/graph defined
  BeamSearch(const Dataset* dataset, const Graph* graph);
  ~BeamSearch();

  // set search-time parameters
  inline void set_params(size_t k, size_t beam_width, size_t max_steps = 10000) {
    k_ = k;
    beam_width_ = beam_width;
    if (beam_width_ < k_) beam_width_ = k;
    max_steps_ = max_steps;
    if (visited_list_) 
      visited_list_->renew();
  }

  // search functions
  void search(const data_t* query, std::vector<pair_t>& results);  // float& latency
  void search_sequential(const std::vector<const data_t*>& queries, std::vector<std::vector<pair_t>>& results); 
  void search(const std::vector<const data_t*>& queries, std::vector<std::vector<pair_t>>& results);

  // multithreading
  void spawn_threads(size_t num_threads);
  void kill_threads();

  // beam search function
  std::priority_queue<pair_t> beam_search_(const data_t* query, TagArray& visited_list); 

 private:

  // compute distances
  inline float compute_distance_(index_t index1, index_t index2) const {
    return dataset_->compute_distance(index1, index2);
  }
  inline float compute_distance_(index_t index1, const data_t* index2_ptr) const {
    return dataset_->compute_distance(index1, index2_ptr);
  }
  inline float compute_distance_(const data_t* index1_ptr, index_t index2) const {
    return dataset_->compute_distance(index1_ptr, index2);
  }
  inline float compute_distance_(const data_t* index1_ptr, const data_t* index2_ptr) const {
    return dataset_->compute_distance(index1_ptr, index2_ptr);
  }

  inline index_t* get_neighbors_(index_t index, index_t& num_neighbors) const {
    return graph_->get_neighbors(index, num_neighbors);
  }

  // dataset
  const Dataset* dataset_{nullptr};  // non-owning view, cannot change dataset
  const size_t dataset_size_{0};

  // graph
  const Graph* graph_{nullptr};  // non-owning view, cannot change graph

  // search time params
  size_t k_{1};
  size_t beam_width_{1};
  size_t max_steps_{1000};
  std::vector<index_t> start_nodes_{};
  TagArray* visited_list_{nullptr};

  // threads
  size_t num_threads_ = 1;

};  // class BeamSearch

};  // namespace swarm