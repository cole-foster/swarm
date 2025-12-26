///@file swarm-search-visited.cpp
///@author Cole Foster (cole_foster@brown.edu)
///@brief
///@version 0.1
///@date 2025-10-28
///
///@copyright Copyright (c) 2025
///
///

#include <chrono>

#include <swarm/swarm-search.hpp>
#include <swarm/utils.hpp>

namespace swarm {

// function for parallel searches, using the thread pool
void SwarmSearch::search_visited(const std::vector<const data_t*>& queries, std::vector<std::vector<pair_t>>& results,
                                 std::vector<double>& latencies) {
  if (!thread_pool_) throw std::runtime_error("ERROR: SwarmSearch, threads not initialized");
  thread_pool_->search(queries, thread_main_visited, results, latencies);
  return;
}

// main fn the threads continuously run
void* thread_main_visited(void* arg) {
  // init thread context
  SwarmSearchContext& ctx = *reinterpret_cast<SwarmSearchContext*>(arg);
  const size_t thread_id = ctx.thread_id_;
  const size_t team_id = ctx.team_id_;
  TagArray& visited_list = *ctx.visited_list_;

  // init pool context
  SwarmSearchThreadPool& pool = *ctx.thread_pool_;
  std::atomic<uint>& query_id = pool.team_query_id_[team_id];
  pthread_mutex_t* mutex = &pool.team_mutex_[team_id];
  pthread_barrier_t* barrier = &pool.team_barrier_[team_id];
  TagArrayShared& team_list = *pool.team_list_[team_id];
  UniquePriorityQueue& team_queue = pool.team_queue_[team_id];
  std::atomic<uint>& team_tally = pool.team_tally_[team_id];

  // init search context
  const SwarmSearch& searcher = *ctx.searcher_;
  const size_t k = searcher.get_k();
  const std::vector<index_t>& start_nodes = *searcher.get_start_nodes(ctx.thread_id_);
  std::chrono::time_point<std::chrono::high_resolution_clock> tStart, tEnd;

  // initialize search
  if (thread_id == 0) {
    query_id.store(pool.query_counter_.fetch_add(
        1, std::memory_order_relaxed));  // increment the counter, pass value to other threads on team
    team_list.reset();                   // initializes shared list for next iter
    team_tally.store(0);
#ifdef _RECORD_REDUNDANCY
    searcher.metrics_reset_rundandancy();
#endif
  }

  // Batch search over the queries
  pthread_barrier_wait(barrier);
  tStart = std::chrono::high_resolution_clock::now();
  uint q = query_id.load(std::memory_order_relaxed);
  while (q < pool.num_queries_) {
    // perform the search over the graph
    auto candidates =
        searcher.beam_search_visited_((*pool.queries_)[q], start_nodes, visited_list, team_list, team_tally, (size_t) q, thread_id);

    // merge the queues
    pthread_mutex_lock(mutex);  // lock
    utils::merge_queues(team_queue, candidates, k);
    pthread_mutex_unlock(mutex);  // unlock

    // wait until queue is finished updating from all threads
    pthread_barrier_wait(barrier);
    tEnd = std::chrono::high_resolution_clock::now();

    // team leader saves result and increments thread
    if (thread_id == 0) {
      utils::queue_to_vec(team_queue, (*pool.results_)[q]);
      (*pool.latencies_)[q] = std::chrono::duration<double, std::milli>(tEnd - tStart).count();
      query_id.store(pool.query_counter_.fetch_add(
          1, std::memory_order_relaxed));  // increment counter, pass value to other threads on team
      team_list.reset();                   // initializes shared list for next iter
      team_queue.clear();                  // clear the queue/set for the next query
      team_tally.store(0);
#ifdef _RECORD_REDUNDANCY
      /* update count for unique explored/visited nodes, then reset */
      searcher.metrics_update_rundundancy();
      searcher.metrics_reset_rundandancy();
#endif
    }

    // all threads wait until done
    pthread_barrier_wait(barrier);
    tStart = std::chrono::high_resolution_clock::now();
    q = query_id.load(std::memory_order_relaxed);
  }

  return nullptr;
}

// Swarm Search: normal beam search, no communication across threads
// the shared list acts as a shared visited list
Beam SwarmSearch::beam_search_visited_(const data_t* query, const std::vector<index_t>& start_nodes,
                                       TagArray& visited_list, TagArrayShared& shared_list,
                                       std::atomic<uint>& tally, size_t query_id, size_t worker_id) const {
  // visited_list.reset(); not using this here, shared visited list

#ifdef _RECORD_METRICS
  size_t local_distances = 0;
  size_t local_hops = 0;
#endif
#ifdef _RECORD_REDUNDANCY
  std::unordered_set<index_t> local_explored_list;
  std::unordered_set<index_t> local_visited_list;
#endif

  size_t max_beam_size = std::max(beam_width_, k_);
  Beam beam(max_beam_size);

  // First examine the start nodes
  for (const index_t& start_node : start_nodes) {
    float dist = compute_distance_(query, start_node);
#ifdef _RECORD_METRICS
    local_distances++;
#endif
#ifdef _RECORD_REDUNDANCY
    local_visited_list.insert(start_node);
#endif
    shared_list.insert(start_node);  // shared visited list
    beam.insert(start_node, dist);
  }

  //> Perform the beam search loop
  bool flag_tallied = false;
  size_t num_steps = 1;  // counting the start nodes as a step :)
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
#ifdef _RECORD_METRICS
    local_hops++;
#endif
#ifdef _RECORD_REDUNDANCY
    local_explored_list.insert(current_node);
#endif

    // iterate through the neighbors
    index_t num_neighbors;
    const index_t* neighbors = get_neighbors_(current_node, num_neighbors);
    for (size_t i = 0; i < num_neighbors; i++) {
      index_t neighbor_node = neighbors[i];

      // skip if already visited by any thread
      if (!shared_list.insert(neighbor_node)) continue;

      // add to the beam (if applicable)
      float neighbor_dist = compute_distance_(query, neighbor_node);
#ifdef _RECORD_METRICS
      local_distances++;
#endif
#ifdef _RECORD_REDUNDANCY
      local_visited_list.insert(neighbor_node);
#endif
      beam.insert(neighbor_node, neighbor_dist);
    }
  }

#ifdef _RECORD_METRICS
  metrics_hops_.fetch_add(local_hops);
  metrics_distance_computations_.fetch_add(local_distances);
  if(metrics_per_query) {
    metrics_per_query_hops_[query_id][worker_id] = local_hops;
    metrics_per_query_distances_[query_id][worker_id] = local_distances;
  }
#endif
#ifdef _RECORD_REDUNDANCY
  pthread_mutex_lock(&redundancy_mutex_);  // lock
  metrics_list_explored_.insert(local_explored_list.begin(), local_explored_list.end());
  metrics_list_visited_.insert(local_visited_list.begin(), local_visited_list.end());
  pthread_mutex_unlock(&redundancy_mutex_);  // unlock
#endif

  beam.resize(k_);
  return beam;
}

};  // namespace swarm