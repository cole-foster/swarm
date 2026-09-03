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
#include <swarm/swarm-search.hpp>
#include <swarm/utils.hpp>

namespace swarm {

// MARK: CONSTRUCT
SwarmSearch::SwarmSearch(const Dataset* dataset, const Graph* graph)
    : dataset_(dataset), dataset_size_(dataset->get_dataset_size()), graph_(graph) {
  // set several random start nodes equal to the degree
  start_node_selector_ = new StartNodes(graph_);
  start_nodes_.resize(MAX_CORES);
  for (size_t c = 0; c < MAX_CORES; c++) {
    start_nodes_[c] = start_node_selector_->select_random(32, c);
  }
}

SwarmSearch::~SwarmSearch() {
  if (start_node_selector_) delete start_node_selector_;
  kill_beam_threads();
  kill_threads();
}

// MARK: SEARCH
/* public swarm search function, normal search */
void SwarmSearch::search(const std::vector<const data_t*>& queries, std::vector<std::vector<pair_t>>& results,
                         std::vector<double>& latencies) {
  if (!thread_pool_) throw std::runtime_error("ERROR: SwarmSearch, threads not initialized");
  if (SP_.beam_merge_type != BeamMergeType::Locked &&
      SP_.beam_queue_type != BeamQueueType::Search) {
    throw std::invalid_argument("beam merges leader, sort, and kway require --beam-queue search");
  }
  thread_pool_->search(queries, thread_main, results, latencies);
  return;
}

template <typename BeamType>
void SwarmSearch::swarm_init_beam_impl_(const data_t* query, const std::vector<index_t>& start_nodes,
                                        BeamType& beam) const {
  beam.clear();
  beam.resize(SP_.k_top);

#ifdef _RECORD_METRICS
  const size_t local_distances = start_nodes.size();
#endif

  for (const index_t start_node : start_nodes) {
    beam.insert(start_node, compute_distance_(query, start_node));
  }

#ifdef _RECORD_METRICS
  metrics_distance_computations_top_.fetch_add(local_distances);
  metrics_hops_top_.fetch_add(1);
  metrics_distance_computations_.fetch_add(local_distances);
  metrics_hops_.fetch_add(1);
#endif
}

template <typename BeamType>
void SwarmSearch::swarm_search_visited_impl_(const data_t* query, BeamType& beam, ThreadContext& ctx) const {
  const size_t team_id = ctx.team_id_;
  AtomicVisitedBitset& team_list = *ctx.thread_pool_->team_list_[team_id];
  std::atomic<int>& team_tally = ctx.thread_pool_->team_tally_[team_id];

  size_t local_distances = 0;
  size_t local_hops = 0;

  beam.resize(std::max(SP_.k, std::max(SP_.max_beam_width, SP_.beam_width)));
  const auto init_beam = beam.get_beam_vec();
  for (const Candidate& candidate : init_beam) team_list.insert(candidate.id);
  beam.reset_marks();

  bool flag_tallied = false;
  size_t num_steps = 0;
  while (++num_steps <= SP_.max_steps) {
    const size_t beam_pos = beam.get_next_and_mark();
    if (beam_pos >= beam.size()) break;
    if (check_termination_(beam_pos, team_tally, flag_tallied)) break;

    const index_t current_node = beam.at(beam_pos)->id;
    local_hops++;

    index_t num_neighbors;
    const index_t* neighbors = get_neighbors_(current_node, num_neighbors);
    beam.begin_batch();
    for (index_t i = 0; i < num_neighbors; i++) {
      if (SP_.max_neighbors > 0 && i >= SP_.max_neighbors) break;
      const index_t neighbor_node = neighbors[i];
      if (!team_list.insert(neighbor_node)) continue;

      const float neighbor_dist = compute_distance_(query, neighbor_node);
      local_distances++;
      beam.insert(neighbor_node, neighbor_dist);
    }
    beam.end_batch();
  }

#ifdef _RECORD_METRICS
  metrics_hops_.fetch_add(local_hops);
  metrics_distance_computations_.fetch_add(local_distances);
#endif

  beam.resize(SP_.k);
}

// MARK: MAIN
/* main function run continuously by the threads */
void* thread_main(void* arg) {
  /* init search context */
  ThreadContext& ctx = *reinterpret_cast<ThreadContext*>(arg);
  const SwarmSearch& searcher = *ctx.searcher_;
  const SwarmSearchParams& SP = searcher.get_search_params();

  /* init thread context */
  const size_t thread_id = ctx.thread_id_;
  const size_t team_id = ctx.team_id_;
  const std::vector<index_t>& start_nodes = *searcher.get_start_nodes(thread_id);
  std::chrono::time_point<std::chrono::high_resolution_clock> tStart, tEnd;

  /* init pool context */
  ThreadPool& pool = *ctx.thread_pool_;
  std::atomic<uint>& query_id = pool.team_query_id_[team_id];
  pthread_mutex_t* mutex = &pool.team_mutex_[team_id];
  pthread_barrier_t* barrier = &pool.team_barrier_[team_id];
  AtomicVisitedBitset& team_list = *pool.team_list_[team_id];
  Beam& team_beam = pool.team_beam_[team_id];
  const SearchBeamViews& team_search_beams = pool.team_search_beams_[team_id];
  BeamMergeWorkspace& merge_workspace = pool.team_merge_workspace_[team_id];
  std::atomic<int>& team_tally = pool.team_tally_[team_id];

  /* initialize the search */
  if (thread_id == 0) {
    // Include per-query list reset and team setup in reported latency.
    tStart = std::chrono::high_resolution_clock::now();
    query_id.store(pool.query_counter_.fetch_add(1));  // increment, pass to other threads
    team_list.reset();  // initializes shared list for next iter
    team_beam.clear();
    if (SP.beam_merge_type == BeamMergeType::Locked ||
        SP.beam_merge_type == BeamMergeType::Leader) {
      team_beam.resize(SP.k);
    }
    team_tally.store(0);
  }

  // Batch search over the queries
  pthread_barrier_wait(barrier);
  uint q = query_id.load(std::memory_order_relaxed);
  while (q < pool.num_queries_) {

    const data_t* query = (*pool.queries_)[q];
    auto merge_candidates = [&](const auto& candidates) {
      pthread_mutex_lock(mutex);
      for (size_t i = 0; i < candidates.size(); i++) {
        const Candidate& candidate = *candidates.at(i);
        team_beam.insert(candidate.id, candidate.dist);
      }
      pthread_mutex_unlock(mutex);
    };
    auto search_and_merge = [&](auto& candidates) {
      searcher.swarm_init_beam_impl_(query, start_nodes, candidates);
      searcher.swarm_search_visited_impl_(query, candidates, ctx);
      if (SP.beam_merge_type == BeamMergeType::Locked) merge_candidates(candidates);
    };

    switch (SP.beam_queue_type) {
      case BeamQueueType::Baseline: {
        Beam candidates = searcher.swarm_init_beam_(query, start_nodes);
        candidates = searcher.swarm_search_visited_(query, candidates, ctx);
        if (SP.beam_merge_type == BeamMergeType::Locked) merge_candidates(candidates);
        break;
      }
      case BeamQueueType::Cursor: {
        CursorBeam candidates(SP.k_top);
        search_and_merge(candidates);
        break;
      }
      case BeamQueueType::Search:
        search_and_merge(ctx.search_beam_);
        break;
      case BeamQueueType::Batch:
        search_and_merge(ctx.batch_beam_);
        break;
    }
    pthread_barrier_wait(barrier);

    // team leader saves result and increments thread
    if (thread_id == 0) {
      switch (SP.beam_merge_type) {
        case BeamMergeType::Locked:
          (*pool.results_)[q] = team_beam.get_pair_vec();
          break;
        case BeamMergeType::Leader:
          merge_search_beams_incremental(team_search_beams, SP.k, team_beam);
          (*pool.results_)[q] = team_beam.get_pair_vec();
          break;
        case BeamMergeType::Sort:
          merge_search_beams_sort(team_search_beams, SP.k, merge_workspace, (*pool.results_)[q]);
          break;
        case BeamMergeType::KWay:
          merge_search_beams_kway(team_search_beams, SP.k, merge_workspace, (*pool.results_)[q]);
          break;
      }
      tEnd = std::chrono::high_resolution_clock::now();
      (*pool.latencies_)[q] = std::chrono::duration<double, std::milli>(tEnd - tStart).count();
      tStart = std::chrono::high_resolution_clock::now();
      query_id.store(pool.query_counter_.fetch_add(1));  // increment, pass to other threads
      team_list.reset();  // initializes shared list for next iter
      team_beam.clear();
      team_tally.store(0);
    }

    // all threads wait until done
    pthread_barrier_wait(barrier);
    q = query_id.load(std::memory_order_relaxed);
  }

  return nullptr;
}

// MARK: STARTS
/* init the beam from the start nodes */
Beam SwarmSearch::swarm_init_beam_(const data_t* query, const std::vector<index_t>& start_nodes) const {
  Beam beam(SP_.k_top);
  swarm_init_beam_impl_(query, start_nodes, beam);
  return beam;
}  // fn swarm_search_starts_exhaustive_

// MARK: TERM
bool SwarmSearch::check_termination_(size_t beam_position) const {
  if (beam_position >= SP_.beam_width) {
    return true;
  }
  return false;
}

/* termination condition:  */
bool SwarmSearch::check_termination_(size_t beam_position, std::atomic<int>& tally, bool& flag_tallied) const {
  
  /* no tally-based termination condition */
  if (SP_.max_tally == 0) {
    return check_termination_(beam_position);
  }

  /* tally-based termination condition */
  if (!flag_tallied && beam_position >= SP_.beam_width) {
    flag_tallied = true;
    tally.fetch_add(1, std::memory_order_relaxed);
  }
  /* check if tally has been reached. If so, done */
  if (tally.load(std::memory_order_relaxed) >= (int) SP_.max_tally) {
    return true;
  }
  return false;
}

// MARK: VISITED
/**
 * @brief swarm search: no communication across threads
 *
 * @param query
 * @param beam
 * @param ctx
 * @return Beam
 */
Beam SwarmSearch::swarm_search_visited_(const data_t* query, Beam& beam, ThreadContext& ctx) const {
  swarm_search_visited_impl_(query, beam, ctx);
  return beam;
}

};  // namespace swarm
