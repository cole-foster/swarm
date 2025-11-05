///@file swarm-search.cpp
///@author Cole Foster (cole_foster@brown.edu)
///@brief 
///@version 0.1
///@date 2025-10-27
///
///@copyright Copyright (c) 2025
///
///

#include <swarm/swarm-search.hpp>



namespace swarm {

SwarmSearch::SwarmSearch(const Dataset* dataset, const Graph* graph)
    : dataset_(dataset), dataset_size_(dataset->get_dataset_size()), graph_(graph) {
  
  // set several random start nodes equal to the degree
  srand(4);
  size_t graph_degree = graph_->get_degree();
  start_nodes_.resize(MAX_CORES);
  for (size_t t = 0; t < MAX_CORES; t++) {
    start_nodes_[t].resize(graph_degree);
    for (size_t i = 0; i < graph_degree; i++) {
      start_nodes_[t][i] = rand() % dataset_size_;
    }
  }
}

SwarmSearch::~SwarmSearch() {
  kill_threads();
}

void SwarmSearch::set_params(size_t k, size_t beam_width, size_t max_tally, size_t max_steps) {
  k_ = k;
  beam_width_ = beam_width;
  // if (beam_width_ < k_) beam_width_ = k;
  if (max_tally > num_threads_per_team_) {
    printf("given max_tally=%u, greater than num_threads_per_team_=%u, defaulting to latter\n", max_tally, num_threads_per_team_);
    max_tally = num_threads_per_team_;
  }
  max_tally_ = max_tally;
  max_steps_ = max_steps;

  // renewing the visited lists to prevent reset mid-batch
  if (thread_pool_)
    thread_pool_->renew();
}

}; // namespace swarm