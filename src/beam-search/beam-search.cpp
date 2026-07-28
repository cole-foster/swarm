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

#include <chrono>

namespace swarm {

namespace {
using profile_clock_t = std::chrono::steady_clock;

inline uint64_t elapsed_ns(profile_clock_t::time_point begin, profile_clock_t::time_point end) {
  return static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(end - begin).count());
}
}  // namespace

BeamSearch::BeamSearch(const Dataset* dataset, const Graph* graph)
    : dataset_(dataset), dataset_size_(dataset->get_dataset_size()), graph_(graph) {

  // Match the single-stage SwarmSearch thread-0 initialization.
  start_node_selector_ = new StartNodes(graph_);
  start_nodes_ = start_node_selector_->select_random(32, 0);

  // initialize the visited list
  visited_list_ = new TagArray(dataset_size_);
}

BeamSearch::~BeamSearch() {
  if (start_node_selector_) delete start_node_selector_;
  if (visited_list_) delete visited_list_;
  kill_threads();
}

void BeamSearch::set_params(size_t k, size_t beam_width, size_t max_steps,
                            size_t max_neighbors, size_t max_beam_width) {
  if (k == 0 || beam_width == 0) {
    throw std::runtime_error("BeamSearch k and beam_width must be positive");
  }
  k_ = k;
  beam_width_ = std::max(beam_width, k_);
  max_beam_width_ =
      max_beam_width == 0 ? beam_width_ : std::max(max_beam_width, beam_width_);
  max_steps_ = max_steps;
  max_neighbors_ = max_neighbors;

  // renew the visited list to avoid reset during query-time
  if (visited_list_) visited_list_->renew();
  if (thread_pool_) thread_pool_->renew();
}

// MARK: SEARCH
// process a single query
void BeamSearch::search(const data_t* query, std::vector<pair_t>& results, double& latency) {
  reset_query_stats(1);
  BeamSearchStats stats;
  auto tStart = std::chrono::high_resolution_clock::now();
  Beam candidates = beam_search_(query, *visited_list_, &stats);
  auto tEnd = std::chrono::high_resolution_clock::now();
  results = candidates.get_pair_vec();
  latency = std::chrono::duration<double, std::milli>(tEnd - tStart).count();
  if (profiling_enabled_) {
    stats.query_ns = static_cast<uint64_t>(latency * 1.0e6);
  }
  set_query_stats(0, stats);
  return;
}

// process a batch of queries
void BeamSearch::search_sequential(const std::vector<const data_t*>& queries, std::vector<std::vector<pair_t>>& results,
                                   std::vector<double>& latencies) {
  size_t num_queries = queries.size();
  results.resize(num_queries);
  latencies.resize(num_queries);
  reset_query_stats(num_queries);
  for (size_t q = 0; q < num_queries; q++) {
    BeamSearchStats stats;
    const auto start = std::chrono::high_resolution_clock::now();
    Beam candidates = beam_search_(queries[q], *visited_list_, &stats);
    const auto end = std::chrono::high_resolution_clock::now();
    results[q] = candidates.get_pair_vec();
    latencies[q] = std::chrono::duration<double, std::milli>(end - start).count();
    if (profiling_enabled_) {
      stats.query_ns = static_cast<uint64_t>(latencies[q] * 1.0e6);
    }
    set_query_stats(q, stats);
  }
}

// beam search
Beam BeamSearch::beam_search_(const data_t* query_ptr, TagArray& visited_list,
                              BeamSearchStats* stats) const {
  visited_list.reset();
  Beam beam(k_);

  // Initialize exactly as SwarmSearch does: score every start and retain k.
  for (const index_t& start_node : start_nodes_) {
    profile_clock_t::time_point distance_start;
    if (profiling_enabled_) distance_start = profile_clock_t::now();
    float dist = compute_distance_(query_ptr, start_node);
    if (stats) {
      stats->distance_computations++;
      if (profiling_enabled_) {
        stats->distance_ns += elapsed_ns(distance_start, profile_clock_t::now());
      }
    }

    profile_clock_t::time_point beam_start;
    if (profiling_enabled_) beam_start = profile_clock_t::now();
    beam.insert(start_node, dist);
    if (stats && profiling_enabled_) {
      stats->beam_ns += elapsed_ns(beam_start, profile_clock_t::now());
    }
  }

  beam.resize(std::max(k_, std::max(max_beam_width_, beam_width_)));
  for (const Candidate& candidate : beam.get_beam_vec()) {
    profile_clock_t::time_point visited_start;
    if (profiling_enabled_) visited_start = profile_clock_t::now();
    const bool inserted = visited_list.insert(candidate.id);
    if (stats) {
      stats->visited_attempts++;
      stats->visited_nodes += inserted ? 1 : 0;
      if (profiling_enabled_) {
        stats->visited_list_ns += elapsed_ns(visited_start, profile_clock_t::now());
      }
    }
  }
  beam.reset_marks();

  // Standard beam-position termination, with a private non-atomic visited set.
  size_t num_steps = 0;
  while (++num_steps <= max_steps_) {
    profile_clock_t::time_point beam_start;
    if (profiling_enabled_) beam_start = profile_clock_t::now();
    const size_t beam_position = beam.get_next_and_mark();
    if (stats && profiling_enabled_) {
      stats->beam_ns += elapsed_ns(beam_start, profile_clock_t::now());
    }
    if (beam_position >= beam.size() || beam_position >= beam_width_) break;

    const index_t current_node = beam.at(beam_position)->id;
    if (stats) stats->explored_nodes++;
    index_t num_neighbors;
    const index_t* neighbors = get_neighbors_(current_node, num_neighbors);
    for (index_t i = 0; i < num_neighbors; i++) {
      if (max_neighbors_ > 0 && i >= max_neighbors_) break;
      const index_t neighbor_node = neighbors[i];

      profile_clock_t::time_point visited_start;
      if (profiling_enabled_) visited_start = profile_clock_t::now();
      const bool inserted = visited_list.insert(neighbor_node);
      if (stats) {
        stats->visited_attempts++;
        stats->visited_nodes += inserted ? 1 : 0;
        if (profiling_enabled_) {
          stats->visited_list_ns += elapsed_ns(visited_start, profile_clock_t::now());
        }
      }
      if (!inserted) continue;

      if (stats) stats->distance_computations++;
      profile_clock_t::time_point distance_start;
      if (profiling_enabled_) distance_start = profile_clock_t::now();
      const float neighbor_dist = compute_distance_(query_ptr, neighbor_node);
      if (stats && profiling_enabled_) {
        stats->distance_ns += elapsed_ns(distance_start, profile_clock_t::now());
      }

      if (profiling_enabled_) beam_start = profile_clock_t::now();
      beam.insert(neighbor_node, neighbor_dist);
      if (stats && profiling_enabled_) {
        stats->beam_ns += elapsed_ns(beam_start, profile_clock_t::now());
      }
    }
  }

  beam.resize(k_);
  return beam;
}

};  // namespace swarm
