///@file swarm-search.cpp
///@author Cole Foster (cole_foster@brown.edu)
///@brief
///@version 0.1
///@date 2025-10-27
///
///@copyright Copyright (c) 2025
///
///

#include <chrono>
#include <limits>
#include <omp.h>
#include <swarm/swarm-search.hpp>

namespace swarm {

// MARK: THREADS
// Allocate exactly one reusable visited list for each OpenMP query team.
void SwarmSearch::spawn_beam_threads(size_t num_teams) {
  if (num_teams == 0) {
    throw std::invalid_argument("Beam search requires at least one team");
  }
  if (num_teams > static_cast<size_t>(std::numeric_limits<int>::max())) {
    throw std::invalid_argument("Beam search team count exceeds the OpenMP limit");
  }

  kill_beam_threads();
  num_beam_teams_ = num_teams;
  beam_visited_lists_.resize(num_beam_teams_);
  beam_search_queues_.resize(num_beam_teams_);

  // Disable dynamic team sizing so the OpenMP thread id always indexes a
  // prepared TagArray. OMP_PLACES/OMP_PROC_BIND may be used for affinity.
  omp_set_dynamic(0);
#pragma omp parallel num_threads(static_cast<int>(num_beam_teams_))
  {
    const size_t team_id = static_cast<size_t>(omp_get_thread_num());
    beam_visited_lists_[team_id] = std::make_unique<TagArray>(dataset_size_);
    beam_search_queues_[team_id] = std::make_unique<SearchBeam>(
        std::max<size_t>(1, std::max(SP_.k, SP_.beam_width)));
  }

  for (size_t team_id = 0; team_id < num_beam_teams_; ++team_id) {
    if (!beam_visited_lists_[team_id] || !beam_search_queues_[team_id]) {
      kill_beam_threads();
      throw std::runtime_error("OpenMP did not initialize every beam-search worker");
    }
  }
}

void SwarmSearch::kill_beam_threads() {
  beam_visited_lists_.clear();
  beam_search_queues_.clear();
  num_beam_teams_ = 0;
}


// MARK: SEARCH
/* Public beam search function: one independent query per OpenMP team. */
void SwarmSearch::search_beam(const std::vector<const data_t*>& queries, std::vector<std::vector<pair_t>>& results,
                              std::vector<double>& latencies) {
  if (num_beam_teams_ == 0 || beam_visited_lists_.size() != num_beam_teams_ ||
      beam_search_queues_.size() != num_beam_teams_) {
    throw std::runtime_error("ERROR: Beam search threads not initialized");
  }

  switch (dataset_->get_distance_type()) {
    case DistanceType::L2:
      return search_beam_impl_<DistanceType::L2>(queries, results, latencies);
    case DistanceType::IP:
      return search_beam_impl_<DistanceType::IP>(queries, results, latencies);
    default:
      throw std::runtime_error("ERROR: Beam search has an invalid distance type");
  }
}

template <DistanceType Metric>
void SwarmSearch::search_beam_impl_(
    const std::vector<const data_t*>& queries,
    std::vector<std::vector<pair_t>>& results,
    std::vector<double>& latencies) {
  // prepare the searcher
  size_t num_queries = queries.size();
  results.resize(num_queries);
  latencies.resize(num_queries);
  const std::vector<index_t>& start_nodes = *get_start_nodes(0);
  size_t total_distances = 0;
  size_t total_hops = 0;

#pragma omp parallel for num_threads(static_cast<int>(num_beam_teams_)) schedule(static) reduction(+ : total_distances, total_hops)
  for (size_t q = 0; q < num_queries; q++) {
    auto tStart = std::chrono::high_resolution_clock::now();
    const size_t team_id = static_cast<size_t>(omp_get_thread_num());
    TagArray& visited_list = *beam_visited_lists_[team_id];
    SearchBeam& candidates = *beam_search_queues_[team_id];
    size_t local_distances = 0;
    size_t local_hops = 0;

    // init the beam
    beam_init_beam_<Metric>(queries[q], start_nodes, candidates, visited_list,
                            local_distances, local_hops);

    // perform the beam search
    internal_beam_search<Metric>(queries[q], candidates, visited_list,
                                 local_distances, local_hops);

    // save the result
    results[q] = candidates.get_pair_vec();
    auto tEnd = std::chrono::high_resolution_clock::now();
    latencies[q] = std::chrono::duration<double, std::milli>(tEnd - tStart).count();
    total_distances += local_distances;
    total_hops += local_hops;
  }

#ifdef _RECORD_METRICS
  // The parallel search path uses no atomic work scheduling or hot-loop metric
  // updates. Preserve the existing public counters with one update per batch.
  metrics_hops_.fetch_add(total_hops, std::memory_order_relaxed);
  metrics_distance_computations_.fetch_add(total_distances, std::memory_order_relaxed);
#endif

  return;
}

// MARK: INIT
/* Initialize a conventional beam without shared/atomic swarm state. */
template <DistanceType Metric>
void SwarmSearch::beam_init_beam_(const data_t* query, const std::vector<index_t>& start_nodes,
                                  SearchBeam& beam, TagArray& visited_list,
                                  size_t& local_distances, size_t& local_hops) const {
  visited_list.reset();
  beam.clear();
  beam.resize(std::max<size_t>(1, std::max(SP_.k, SP_.beam_width)));

  for (const index_t start_node : start_nodes) {
    if (!visited_list.insert(start_node)) continue;
    beam.insert(start_node, compute_distance_<Metric>(query, start_node));
    local_distances++;
  }
  if (!start_nodes.empty()) local_hops++;
}

// MARK: VISITED
/**
 * @brief beam search: no communication across threads
 *
 * @param query
 * @param beam
 * @param visited_list
 */
template <DistanceType Metric>
void SwarmSearch::internal_beam_search(const data_t* query, SearchBeam& beam,
                                       TagArray& visited_list, size_t& local_distances,
                                       size_t& local_hops) const {
  /* re-init the beam list */
  beam.resize(std::max(SP_.k, SP_.beam_width));
  beam.reset_marks();

  /* perform the beam search loop using this team's visited list */
  size_t num_steps = 0;
  while (++num_steps <= SP_.max_steps) {
    size_t beam_pos = beam.get_next_and_mark();
    if (beam_pos >= beam.size()) break;  // nothing left to explore

    /* stopping criteria */
    if (beam_pos >= SP_.beam_width) {
      break;
    }

    /* exploring this node */
    const Candidate& current_candidate = *beam.at(beam_pos);
    index_t current_node = current_candidate.id;
    local_hops++;

    /* iterate through the neighbors */
    index_t num_neighbors;
    const index_t* neighbors = get_neighbors_(current_node, num_neighbors);
    for (index_t i = 0; i < num_neighbors; i++) {
      if (SP_.max_neighbors > 0 && i >= SP_.max_neighbors) break;
      index_t neighbor_node = neighbors[i];

      if (!visited_list.insert(neighbor_node)) continue;

      // add to the beam (if applicable)
      float neighbor_dist = compute_distance_<Metric>(query, neighbor_node);
      local_distances++;
      beam.insert(neighbor_node, neighbor_dist);
    }
  }

  beam.resize(SP_.k);
}

};  // namespace swarm
