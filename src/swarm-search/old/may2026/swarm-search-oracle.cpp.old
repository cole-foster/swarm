///@file swarm-search-oracle.cpp
///@author Cole Foster (cole_foster@brown.edu)
///@brief
///@version 0.1
///@date 2026-01-06
///
///@copyright Copyright (c) 2025
///

#include <chrono>
#include <swarm/swarm-search.hpp>
#include <swarm/utils.hpp>

namespace swarm {

// function for parallel searches, using the thread pool
void SwarmSearch::search_oracle(const std::vector<const data_t*>& queries, std::vector<std::vector<pair_t>>& results,
                                   std::vector<double>& latencies) {
  if (!thread_pool_) throw std::runtime_error("ERROR: SwarmSearch, threads not initialized");
  thread_pool_->search(queries, thread_main_oracle, results, latencies);
  return;
}

// MARK: MAIN
/* continuously run by the threads */
void* thread_main_oracle(void* arg) {

  /* thread context */
  SwarmSearchContext& ctx = *reinterpret_cast<SwarmSearchContext*>(arg);
  const size_t thread_id = ctx.thread_id_;
  const size_t team_id = ctx.team_id_;
  const size_t num_threads = ctx.num_threads_per_team_;
  TagArray& visited_list = *ctx.visited_list_;

  /* thread pool context */
  SwarmSearchThreadPool& pool = *ctx.thread_pool_;
  std::atomic<uint>& query_id = pool.team_query_id_[team_id];
  pthread_mutex_t* mutex = &pool.team_mutex_[team_id];
  pthread_barrier_t* barrier = &pool.team_barrier_[team_id];
  TagArrayShared& team_list = *pool.team_list_[team_id];
  UniquePriorityQueue& team_queue = pool.team_queue_[team_id];
  Beam& team_beam = pool.team_beam_[team_id];
  std::atomic<uint>& team_tally = pool.team_tally_[team_id];

  // init search context
  const SwarmSearch& searcher = *ctx.searcher_;
  const size_t k = searcher.get_k();
  const std::vector<index_t> start_nodes = *searcher.get_start_nodes(ctx.thread_id_);
  std::chrono::time_point<std::chrono::high_resolution_clock> tStart, tEnd;

  // initialize search
  if (thread_id == 0) {
    query_id.store(pool.query_counter_.fetch_add(1, std::memory_order_relaxed));  // increment, pass to other threads
    team_list.reset();                   // initializes shared list for next iter
    team_tally.store(0);
    team_beam.resize(k*num_threads);
  }

  // Batch search over the queries
  pthread_barrier_wait(barrier);
  tStart = std::chrono::high_resolution_clock::now();
  uint q = query_id.load(std::memory_order_relaxed);
  while (q < pool.num_queries_) {

    /* exhaustive search over the potential start nodes */
    auto top_candidates = searcher.swarm_search_starts_exhaustive_((*pool.queries_)[q], start_nodes);

    /* redistribute the start nodes across all workers */
    pthread_mutex_lock(mutex); 
    team_beam.insert(top_candidates);
    pthread_mutex_unlock(mutex); 
    pthread_barrier_wait(barrier);

    top_candidates.clear();
    for (size_t t = 0; t < k; t++) { 
      size_t node_id = (t*num_threads) + thread_id;
      if (node_id >= team_beam.size()) break;
      Candidate start_node = *team_beam.at(node_id);
      top_candidates.insert(start_node);
    }

    /* search over bottom layer (full) graph */
    auto candidates = searcher.swarm_search_oracle_((*pool.queries_)[q], top_candidates, team_list, team_tally);

    /* merge the final results */
    pthread_mutex_lock(mutex);
    utils::merge_queues(team_queue, candidates, k);
    pthread_mutex_unlock(mutex);
    pthread_barrier_wait(barrier);
    tEnd = std::chrono::high_resolution_clock::now();

    /* team leader saves result and increments thread */
    if (thread_id == 0) {
      utils::queue_to_vec(team_queue, (*pool.results_)[q]);
      (*pool.latencies_)[q] = std::chrono::duration<double, std::milli>(tEnd - tStart).count();
      query_id.store(pool.query_counter_.fetch_add( 1, std::memory_order_relaxed));  // increment, pass to other threads
      team_list.reset();                   // initializes shared list for next iter
      team_queue.clear();                  // clear the queue/set for the next query
      team_tally.store(0);
      team_beam.clear();
    }

    // all threads wait until done
    pthread_barrier_wait(barrier);
    tStart = std::chrono::high_resolution_clock::now();
    q = query_id.load(std::memory_order_relaxed);
  }

  return nullptr;
}  // fn thread_main_oracle



// MARK: TOP SEARCH
///@brief Search to get start node from top layer. Shared visited list
///
///@param query
///@param start_nodes
///@param visited_list
///@param shared_list
///@return Beam
///
Beam SwarmSearch::swarm_search_starts_exhaustive_(const data_t* query, const std::vector<index_t>& start_nodes) const {
  Beam beam(k_);

#ifdef _RECORD_METRICS
  size_t local_distances = 0;
#endif

  // Examine the start nodes
  for (const index_t& start_node : start_nodes) {
    float dist = compute_distance_(query, start_node);
#ifdef _RECORD_METRICS
    local_distances++;
#endif
    beam.insert(start_node, dist);
  }

#ifdef _RECORD_METRICS
  metrics_distance_computations_top_.fetch_add(local_distances);
  metrics_hops_top_.fetch_add(1);
#endif

  return beam;
}  // fn swarm_search_starts_exhaustive_




// MARK: ORACLE
// Swarm Search: normal beam search, no communication across threads
// the shared list acts as a shared visited list
Beam SwarmSearch::swarm_search_oracle_(const data_t* query, Beam& beam, TagArrayShared& shared_list, std::atomic<uint>& tally) const {

#ifdef _RECORD_METRICS
  size_t local_distances = 0;
#endif

  /* re-init the beam list */
  size_t max_beam_size = std::max(beam_width_, k_);
  beam.resize(max_beam_size);
  {
    auto init_beam = beam.get_beam_vector();
    for (auto v : init_beam) {
      shared_list.insert(v.id);
    }
  }
  beam.reset_marks();

  //> Perform the beam search loop
  bool flag_tallied = false;
  size_t num_steps = 0;
  while (++num_steps <= max_steps_) {
    size_t next_beam_pos = beam.get_next_and_mark();

    // stopping criteria: if nothing left to explore
    if (next_beam_pos >= beam.size()) break;

    // stopping criteria: explored all nodes in the beam
    if (max_tally_ == 0) {
      if (next_beam_pos >= beam_width_) break;
    }
    // stopping criteria: continue until all searches are satisfied
    else {
      // if the beam size has been exceeded, signal to others but continue
      if (!flag_tallied && next_beam_pos >= beam_width_) {
        flag_tallied = true;
        tally.fetch_add(1, std::memory_order_relaxed);
      }

      // if the max_tally has been reached, stop
      if (tally.load(std::memory_order_relaxed) >= max_tally_) break;
    }

    // explore this node
    const Candidate& current_candidate = *beam.at(next_beam_pos);
    index_t current_node = current_candidate.id;
    float current_dist = current_candidate.dist;

    // iterate through the neighbors
    index_t num_neighbors;
    const index_t* neighbors = get_neighbors_(current_node, num_neighbors);
    for (size_t i = 0; i < num_neighbors; i++) {
      if (max_neighbors_ > 0 && i >= max_neighbors_) break;
      index_t neighbor_node = neighbors[i];

      // skip if already visited by any thread
      if (!shared_list.insert(neighbor_node)) continue;

      // add to the beam (if applicable)
      float neighbor_dist = compute_distance_(query, neighbor_node);
#ifdef _RECORD_METRICS
      local_distances++;
#endif
      beam.insert(neighbor_node, neighbor_dist);
    }
  }

#ifdef _RECORD_METRICS
  metrics_hops_.fetch_add(num_steps - 1);
  metrics_distance_computations_.fetch_add(local_distances);
#endif

  beam.resize(k_);
  return beam;
}  // fn swarm_search_oracle_

};  // namespace swarm