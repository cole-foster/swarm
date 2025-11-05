///@file beam-search.cpp
///@author Cole Foster (cole_foster@brown.edu)
///@brief
///@version 0.1
///@date 2025-10-24
///
///@copyright Copyright (c) 2025
///
///
#include <swarm/beam-search.hpp>
#include <swarm/utils.hpp>

#include <cerrno>
#include <chrono>
#include <cstdio>
#include <ctime>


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
  kill_threads();
}

void BeamSearch::set_params(size_t k, size_t beam_width, size_t max_steps) {
  k_ = k;
  beam_width_ = beam_width;
  if (beam_width_ < k_) beam_width_ = k;
  max_steps_ = max_steps;

  // renew the visited list to avoid reset during query-time
  if (visited_list_) visited_list_->renew();
  if (thread_pool_) thread_pool_->renew();
}

// MARK: SEARCH
// process a single query
void BeamSearch::search(const data_t* query, std::vector<pair_t>& results, double& latency) {
  auto tStart = std::chrono::high_resolution_clock::now();
  std::priority_queue<pair_t> candidates = beam_search_(query, *visited_list_);
  utils::queue_to_vec(candidates, results);
  auto tEnd = std::chrono::high_resolution_clock::now();
  latency = std::chrono::duration_cast<std::chrono::duration<double>>(tEnd - tStart).count();
  return;
}

// process a batch of queries
void BeamSearch::search_sequential(const std::vector<const data_t*>& queries, std::vector<std::vector<pair_t>>& results,
                                   std::vector<double>& latencies) {
  size_t num_queries = queries.size();
  results.resize(num_queries);
  latencies.resize(num_queries);
  for (size_t q = 0; q < num_queries; q++) {
    BeamSearch::search(queries[q], results[q], latencies[q]);
  }
}

// beam search
std::priority_queue<pair_t> BeamSearch::beam_search_(const data_t* query_ptr, TagArray& visited_list) const {
  visited_list.reset();
  std::priority_queue<pair_t> top_candidates;  // top b points found (largest first)
  std::priority_queue<pair_t> candidate_set;   // all other nodes (smallest first)

  // First examine the start nodes
  for (const index_t& start_node : start_nodes_) {
    float dist = compute_distance_(query_ptr, start_node);
    visited_list.insert(start_node);

    if (top_candidates.size() < beam_width_ || dist <= top_candidates.top().first) {
      candidate_set.emplace(-dist, start_node);
      top_candidates.emplace(dist, start_node);
      if (top_candidates.size() > beam_width_) top_candidates.pop();
    }
  }

  //> Perform the beam search loop
  size_t num_steps = 1;  // counting the start nodes as a step :)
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
      if (!visited_list.insert(neighbor_node)) continue;

      // compute distance
      float neighbor_dist = compute_distance_(query_ptr, neighbor_node);

      // update beam
      if (top_candidates.size() < beam_width_ || neighbor_dist <= top_candidates.top().first) {
        candidate_set.emplace(-neighbor_dist, neighbor_node);
        top_candidates.emplace(neighbor_dist, neighbor_node);
        if (top_candidates.size() > beam_width_) top_candidates.pop();
      }
    }
  }

  while (top_candidates.size() > k_) top_candidates.pop();
  return top_candidates;
}

};  // namespace swarm