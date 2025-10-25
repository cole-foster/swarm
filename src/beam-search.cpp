///@file beam-search.cpp
///@author Cole Foster (cole_foster@brown.edu)
///@brief
///@version 0.1
///@date 2025-10-24
///
///@copyright Copyright (c) 2025
///
///
#include "beam-search.hpp"

namespace swarm {

BeamSearch::BeamSearch(const Dataset* dataset, const Graph* graph)
    : dataset_(dataset), dataset_size_(dataset->get_dataset_size()), graph_(graph) {

  // set several random start nodes equal to the degree
  srand(4);
  size_t graph_degree = graph_->get_degree();
  start_nodes_.resize(graph_degree);
  for (size_t i = 0; i < graph_degree; i++) {
    start_nodes_[i] = rand() % dataset_size_;
  }
    
  // initialize the visited list
  visited_list_ = new TagArray(dataset_size_);
}

BeamSearch::~BeamSearch() {
  if (visited_list_) delete visited_list_;
}

// convert queue to vec, reversing order
void queue_to_vec(std::priority_queue<pair_t>& queue, std::vector<pair_t>& vec) {
  size_t sz = queue.size();
  vec.resize(sz);
  size_t it = sz - 1;
  while (!queue.empty()) {
    vec[it] = queue.top();
    queue.pop();
    it--;
  }
}

void BeamSearch::search(const data_t* query, std::vector<pair_t>& results) {
  std::priority_queue<pair_t> candidates;
  beam_search_(query, candidates);

  // convert to the results
  while (candidates.size() > k_) candidates.pop();
  queue_to_vec(candidates, results);
  return;
}

// beam search
void BeamSearch::beam_search_(const data_t* query_ptr, std::priority_queue<pair_t>& top_candidates) {
  visited_list_->reset();

  while (top_candidates.size() > 0) top_candidates.pop(); // top b points found (largest first)
  std::priority_queue<pair_t> candidate_set; // all other nodes (smallest first)

  // First examine the start nodes
  for (const index_t& start_node : start_nodes_) {
    float dist = compute_distance_(query_ptr, start_node);
    visited_list_->insert(start_node);

    if (top_candidates.size() < beam_width_ || dist <= top_candidates.top().first) {
      candidate_set.emplace(-dist, start_node);
      top_candidates.emplace(dist, start_node);
      if (top_candidates.size() > beam_width_) 
        top_candidates.pop();
    }
  }

  //> Perform the beam search loop
  size_t num_steps = 1; // counting the start nodes as a step :)
  while (!candidate_set.empty()) {
    index_t current_node = candidate_set.top().second;
    float current_dist = -candidate_set.top().first;
    candidate_set.pop();

    // stop if we have explored all points in our beam
    if ((current_dist > top_candidates.top().first) && (top_candidates.size() >= beam_width_)) break;

    // stop if we exceed the max number of steps
    if (num_steps++ > max_steps_) break;

    // iterate through the neighbors
    index_t num_neighbors;
    index_t* neighbors = get_neighbors_(current_node, num_neighbors);
    for (size_t i = 0; i < num_neighbors; i++) {
      index_t neighbor_node = neighbors[i];

      // skip if already visited
      if (!visited_list_->insert(neighbor_node)) continue;

      // compute distance
      float neighbor_dist = compute_distance_(query_ptr, neighbor_node); 

      // update beam
      if (top_candidates.size() < beam_width_ || neighbor_dist <= top_candidates.top().first) {
        candidate_set.emplace(-neighbor_dist, neighbor_node);
        top_candidates.emplace(neighbor_dist, neighbor_node);
        if (top_candidates.size() > beam_width_) 
          top_candidates.pop();
      }
    }
  }

  return;
}



};  // namespace swarm