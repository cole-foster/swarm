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

namespace {
using profile_clock_t = std::chrono::steady_clock;

inline uint64_t elapsed_ns(profile_clock_t::time_point begin, profile_clock_t::time_point end) {
  return static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(end - begin).count());
}
}  // namespace

// MARK: CONSTRUCT
SwarmSearch::SwarmSearch(const Dataset* dataset, const Graph* graph)
    : dataset_(dataset), dataset_size_(dataset->get_dataset_size()), graph_(graph) {
  start_nodes_.resize(MAX_CORES);
  if (!graph_) return;

  // set several random start nodes equal to the degree
  start_node_selector_ = new StartNodes(graph_);
  for (size_t c = 0; c < MAX_CORES; c++) {
    start_nodes_[c] = start_node_selector_->select_random(32, c);
  }
}

SwarmSearch::~SwarmSearch() {
  if (start_node_selector_) delete start_node_selector_;
  kill_threads();
}

// MARK: SEARCH
/* public swarm search function, normal search */
void SwarmSearch::search(const std::vector<const data_t*>& queries, std::vector<std::vector<pair_t>>& results,
                         std::vector<double>& latencies) {
  if (!thread_pool_) throw std::runtime_error("ERROR: SwarmSearch, threads not initialized");
  thread_pool_->search(queries, thread_main, results, latencies);
  return;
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
  const size_t num_threads = ctx.num_threads_per_team_;
  const std::vector<index_t>& start_nodes = *searcher.get_start_nodes(thread_id);
  std::chrono::time_point<std::chrono::high_resolution_clock> tStart, tEnd;

  /* init pool context */
  ThreadPool& pool = *ctx.thread_pool_;
  std::atomic<uint>& query_id = pool.team_query_id_[team_id];
  pthread_mutex_t* mutex = &pool.team_mutex_[team_id];
  pthread_barrier_t* barrier = &pool.team_barrier_[team_id];
  TagArrayShared& team_list = *pool.team_list_[team_id];
  Beam& team_beam = pool.team_beam_[team_id];
  std::atomic<int>& team_tally = pool.team_tally_[team_id];

  /* initialize the search */
  if (thread_id == 0) {
    query_id.store(pool.query_counter_.fetch_add(1));  // increment, pass to other threads
    team_list.reset();  // initializes shared list for next iter
    team_beam.clear();
    team_beam.resize(SP.k * num_threads);
    team_tally.store(0);
  }

  // Batch search over the queries
  pthread_barrier_wait(barrier);
  tStart = std::chrono::high_resolution_clock::now();
  uint q = query_id.load(std::memory_order_relaxed);
  while (q < pool.num_queries_) {
    ThreadProfile profile;
    ThreadProfile* profile_ptr = nullptr;
    profile_clock_t::time_point profile_query_start;
    if (searcher.profiling_enabled()) {
      profile.valid = true;
      profile.query_id = q;
      profile.team_id = team_id;
      profile.thread_id = thread_id;
      profile.worker_id = team_id * num_threads + thread_id;
      profile_ptr = &profile;
      profile_query_start = profile_clock_t::now();
    }

    /* initialize the beam */
    profile_clock_t::time_point init_start;
    if (profile_ptr) init_start = profile_clock_t::now();
    Beam candidates = searcher.swarm_init_beam_((*pool.queries_)[q], start_nodes, profile_ptr);
    if (profile_ptr) profile.init_ns = elapsed_ns(init_start, profile_clock_t::now());

    /* perform the search over the graph */
    profile_clock_t::time_point search_start;
    if (profile_ptr) search_start = profile_clock_t::now();
    candidates = searcher.swarm_search_visited_((*pool.queries_)[q], candidates, ctx, profile_ptr);
    if (profile_ptr) profile.search_ns = elapsed_ns(search_start, profile_clock_t::now());

    // merge the queues
    profile_clock_t::time_point merge_wait_start;
    if (profile_ptr) merge_wait_start = profile_clock_t::now();
    pthread_mutex_lock(mutex);  // lock
    profile_clock_t::time_point merge_start;
    if (profile_ptr) {
      merge_start = profile_clock_t::now();
      profile.merge_wait_ns += elapsed_ns(merge_wait_start, merge_start);
      profile.merge_candidates += candidates.size();
    }
    team_beam.insert(candidates);
    if (profile_ptr) profile.merge_ns += elapsed_ns(merge_start, profile_clock_t::now());
    pthread_mutex_unlock(mutex);  // unlock
    profile_clock_t::time_point barrier_start;
    if (profile_ptr) barrier_start = profile_clock_t::now();
    pthread_barrier_wait(barrier);
    profile_clock_t::time_point barrier_end;
    if (profile_ptr) {
      barrier_end = profile_clock_t::now();
      profile.barrier_ns += elapsed_ns(barrier_start, barrier_end);
      profile.query_ns = elapsed_ns(profile_query_start, barrier_end);
      pool.profile_records_[q * num_threads + thread_id] = profile;
    }
    tEnd = std::chrono::high_resolution_clock::now();

    // team leader saves result and increments thread
    if (thread_id == 0) {
      (*pool.results_)[q] = team_beam.get_pair_vec();
      (*pool.latencies_)[q] = std::chrono::duration<double, std::milli>(tEnd - tStart).count();
      query_id.store(pool.query_counter_.fetch_add(1));  // increment, pass to other threads
      team_list.reset();  // initializes shared list for next iter
      team_beam.clear();
      team_tally.store(0);
    }

    // all threads wait until done
    pthread_barrier_wait(barrier);
    tStart = std::chrono::high_resolution_clock::now();
    q = query_id.load(std::memory_order_relaxed);
  }

  return nullptr;
}

// MARK: STARTS
/* init the beam from the start nodes */
Beam SwarmSearch::swarm_init_beam_(const data_t* query, const std::vector<index_t>& start_nodes,
                                   ThreadProfile* profile) const {
  Beam beam(SP_.k_top);

#ifdef _RECORD_METRICS
  size_t local_distances = start_nodes.size();
#endif

  // Examine the start nodes
  for (const index_t& start_node : start_nodes) {
    profile_clock_t::time_point distance_start;
    if (profile) distance_start = profile_clock_t::now();
    float dist = compute_distance_(query, start_node);
    if (profile) {
      profile->distance_ns += elapsed_ns(distance_start, profile_clock_t::now());
      profile->distance_computations++;
    }

    profile_clock_t::time_point beam_start;
    if (profile) beam_start = profile_clock_t::now();
    beam.insert(start_node, dist);
    if (profile) profile->beam_ns += elapsed_ns(beam_start, profile_clock_t::now());
  }

#ifdef _RECORD_METRICS
  metrics_distance_computations_top_.fetch_add(local_distances);
  metrics_hops_top_.fetch_add(1);
  metrics_distance_computations_.fetch_add(local_distances);
  metrics_hops_.fetch_add(1);
#endif

  beam.resize(SP_.k_top);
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
Beam SwarmSearch::swarm_search_visited_(const data_t* query, Beam& beam, ThreadContext& ctx,
                                        ThreadProfile* profile) const {
  const size_t thread_id = ctx.thread_id_;
  const size_t team_id = ctx.team_id_;
  TagArrayShared& team_list = *(*ctx.thread_pool_).team_list_[team_id];
  std::atomic<int>& team_tally = (*ctx.thread_pool_).team_tally_[team_id];

  size_t local_distances = 0;
  size_t local_hops = 0;

  /* re-init the beam list */
  beam.resize(std::max(SP_.k, std::max(SP_.max_beam_width, SP_.beam_width)));
  {  // update the shared list
    auto init_beam = beam.get_beam_vec();
    for (auto v : init_beam) {
      profile_clock_t::time_point visited_start;
      if (profile) visited_start = profile_clock_t::now();
      const bool inserted = team_list.insert(v.id);
      if (profile) {
        profile->visited_list_ns += elapsed_ns(visited_start, profile_clock_t::now());
        profile->visited_attempts++;
        profile->visited_nodes += inserted ? 1 : 0;
      }
    }
  }
  beam.reset_marks();

  /* perform the swarm search loop: shared visited list */
  bool flag_tallied = false;
  size_t num_steps = 0;
  while (++num_steps <= SP_.max_steps) {

    profile_clock_t::time_point beam_start;
    if (profile) beam_start = profile_clock_t::now();
    size_t beam_pos = beam.get_next_and_mark();
    if (profile) profile->beam_ns += elapsed_ns(beam_start, profile_clock_t::now());
    if (beam_pos >= beam.size()) break;  // nothing left to explore

    /* stopping criteria */
    if (SP_.max_tally > 0 && profile) {
      const auto atomic_start = profile_clock_t::now();
      const bool terminate = check_termination_(beam_pos, team_tally, flag_tallied);
      profile->atomic_ns += elapsed_ns(atomic_start, profile_clock_t::now());
      if (terminate) break;
    } else {
      if (check_termination_(beam_pos, team_tally, flag_tallied)) {
        break;
      }
    }

    /* exploring this node */
    const Candidate& current_candidate = *beam.at(beam_pos);
    index_t current_node = current_candidate.id;
    local_hops++;
    if (profile) profile->explored_nodes++;

    /* iterate through the neighbors */
    index_t num_neighbors;
    const index_t* neighbors = get_neighbors_(current_node, num_neighbors);
    for (index_t i = 0; i < num_neighbors; i++) {
      if (SP_.max_neighbors > 0 && i >= SP_.max_neighbors) break;
      index_t neighbor_node = neighbors[i];

      // skip if already visited (SHARED LIST)
      profile_clock_t::time_point visited_start;
      if (profile) visited_start = profile_clock_t::now();
      const bool inserted = team_list.insert(neighbor_node);
      if (profile) {
        profile->visited_list_ns += elapsed_ns(visited_start, profile_clock_t::now());
        profile->visited_attempts++;
        profile->visited_nodes += inserted ? 1 : 0;
      }
      if (!inserted) continue;

      // add to the beam (if applicable)
      profile_clock_t::time_point distance_start;
      if (profile) distance_start = profile_clock_t::now();
      float neighbor_dist = compute_distance_(query, neighbor_node);
      if (profile) {
        profile->distance_ns += elapsed_ns(distance_start, profile_clock_t::now());
        profile->distance_computations++;
      }
      local_distances++;
      if (profile) beam_start = profile_clock_t::now();
      beam.insert(neighbor_node, neighbor_dist);
      if (profile) profile->beam_ns += elapsed_ns(beam_start, profile_clock_t::now());
    }
  }

#ifdef _RECORD_METRICS
  metrics_hops_.fetch_add(local_hops);
  metrics_distance_computations_.fetch_add(local_distances);
#endif

  beam.resize(SP_.k);
  return beam;
}

};  // namespace swarm
