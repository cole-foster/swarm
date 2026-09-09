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

// MARK: API
/* public swarm search function, normal search */
void SwarmSearch::search(const std::vector<const data_t*>& queries, std::vector<std::vector<pair_t>>& results,
                         std::vector<double>& latencies) {
  if (!thread_pool_) throw std::runtime_error("ERROR: SwarmSearch, threads not initialized");
  switch (dataset_->get_distance_type()) {
    case DistanceType::L2:
      return thread_pool_->search(queries, &thread_main<DistanceType::L2>, results, latencies);
    case DistanceType::IP:
      return thread_pool_->search(queries, &thread_main<DistanceType::IP>, results, latencies);
    default:
      throw std::runtime_error("ERROR: Swarm search has an invalid distance type");
  }
}

// MARK: MAIN
/* main function run continuously by the threads */
template <DistanceType Metric>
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
  TeamContext& team = *pool.team_info_[team_id];
  std::atomic<uint>& query_id = team.query_id_;
  pthread_barrier_t* barrier = &team.barrier_;
  AtomicVisitedBitset& team_list = team.visited_;
  const SearchBeamViews& team_search_beams = team.search_beams_;
  BeamMergeWorkspace& merge_workspace = team.merge_workspace_;
  std::atomic<int>& team_tally = team.tally_;

  /* initialize the search */
  if (thread_id == 0) {
    // Include per-query list reset and team setup in reported latency.
    tStart = std::chrono::high_resolution_clock::now();
    query_id.store(pool.query_counter_->fetch_add(1));  // increment, pass to other threads
    team_list.reset();                                  // initializes shared list for next iter
    team_tally.store(0);
  }

  // Batch search over the queries
  pthread_barrier_wait(barrier);
  uint q = query_id.load(std::memory_order_relaxed);
  while (q < pool.num_queries_) {
    const data_t* query = (*pool.queries_)[q];
    searcher.swarm_init_beam_<Metric>(query, start_nodes, ctx.search_beam_);
    searcher.internal_swarm_search_<Metric>(query, ctx.search_beam_, ctx);
    pthread_barrier_wait(barrier);

    // team leader saves result and increments thread
    if (thread_id == 0) {
      merge_search_beams(team_search_beams, SP.k, merge_workspace, (*pool.results_)[q]);
      tEnd = std::chrono::high_resolution_clock::now();
      (*pool.latencies_)[q] = std::chrono::duration<double, std::milli>(tEnd - tStart).count();
      tStart = std::chrono::high_resolution_clock::now();
      query_id.store(pool.query_counter_->fetch_add(1));  // increment, pass to other threads
      team_list.reset();                                  // initializes shared list for next iter
      team_tally.store(0);
    }

    // all threads wait until done
    pthread_barrier_wait(barrier);
    q = query_id.load(std::memory_order_relaxed);
  }

  return nullptr;
}

// MARK: START
/* initialize beam: explore all given nodes */
template <DistanceType Metric>
void SwarmSearch::swarm_init_beam_(const data_t* query, const std::vector<index_t>& start_nodes,
                                   SearchBeam& beam) const {
  beam.clear();
  beam.resize(SP_.k);

  for (const index_t start_node : start_nodes) {
    beam.insert(start_node, compute_distance_<Metric>(query, start_node));
  }
#ifdef _RECORD_METRICS
  const size_t local_distances = start_nodes.size();
  metrics_distance_computations_.fetch_add(local_distances);
  metrics_hops_.fetch_add(1);
#endif
}

// MARK: TERM
/* terminate: when past b'th position */
bool SwarmSearch::check_termination_(size_t beam_position) const {
  if (beam_position >= SP_.beam_width) {
    return true;
  }
  return false;
}

/* terminate: consensus-based termination condition */
// FIX: increment if max beam width surpassed
// FIX: decrement counter if a newly found node is benefical (updates beam)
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
  if (tally.load(std::memory_order_relaxed) >= (int)SP_.max_tally) {
    return true;
  }
  return false;
}

// MARK: SEARCH
template <DistanceType Metric>
void SwarmSearch::internal_swarm_search_(const data_t* query, SearchBeam& beam, ThreadContext& ctx) const {
  const size_t team_id = ctx.team_id_;
  TeamContext& team = *ctx.thread_pool_->team_info_[team_id];
  AtomicVisitedBitset& team_list = team.visited_;
  std::atomic<int>& team_tally = team.tally_;

  size_t local_distances = 0;
  size_t local_hops = 0;

  // reset the beam
  beam.resize(std::max(SP_.k, std::max(SP_.max_beam_width, SP_.beam_width)));
  for (size_t position = 0; position < beam.size(); ++position) {
    team_list.insert(beam.at(position)->id);
  }
  beam.reset_marks();

  // beam search loop
  bool flag_tallied = false;
  size_t num_steps = 0;
  while (++num_steps <= SP_.max_steps) {
    // check the termination condition
    const size_t beam_pos = beam.get_next_and_mark();
    if (beam_pos >= beam.size()) break;
    if (check_termination_(beam_pos, team_tally, flag_tallied)) break;

    // node to explore
    const index_t current_node = beam.at(beam_pos)->id;
    local_hops++;

    // visit the neighbors
    index_t num_neighbors;
    const index_t* neighbors = get_neighbors_(current_node, num_neighbors);
    for (index_t i = 0; i < num_neighbors; i++) {
      if (SP_.max_neighbors > 0 && i >= SP_.max_neighbors) break;

      // check it hasn't been visited
      const index_t neighbor_node = neighbors[i];
      if (!team_list.insert(neighbor_node)) continue;

      const float neighbor_dist = compute_distance_<Metric>(query, neighbor_node);
      local_distances++;
      beam.insert(neighbor_node, neighbor_dist);
    }
  }

#ifdef _RECORD_METRICS
  metrics_hops_.fetch_add(local_hops);
  metrics_distance_computations_.fetch_add(local_distances);
#endif

  beam.resize(SP_.k);
}

};  // namespace swarm
