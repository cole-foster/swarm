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
  start_node_selector_ = new StartNodes(graph_);
  start_nodes_.resize(MAX_CORES);
  for (size_t c = 0; c < MAX_CORES; c++) {
    start_nodes_[c] = start_node_selector_->select_random(32, c);
  }
  start_nodes_top_.resize(MAX_CORES);
}

SwarmSearch::~SwarmSearch() {
  if (start_node_selector_) delete start_node_selector_;
  kill_threads();
}

void SwarmSearch::set_params(size_t k, size_t beam_width, size_t max_steps, size_t max_tally) {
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


void SwarmSearch::set_params_top(size_t k, size_t beam_width, size_t max_neighbors, size_t max_steps) {
  k_top_ = k;
  beam_width_top_ = beam_width;
  max_neighbors_top_ = max_neighbors;
  max_steps_top_ = max_steps;
}

}; // namespace swarm