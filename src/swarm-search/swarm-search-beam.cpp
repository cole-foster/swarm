///@file swarm-search-explored.cpp
///@author Cole Foster (cole_foster@brown.edu)
///@brief
///@version 0.1
///@date 2025-10-28
///
///@copyright Copyright (c) 2025
///
///

#include <chrono>

#include "swarm-search.hpp"
#include "utils.hpp"

namespace swarm {

// function for parallel searches, using the thread pool
void SwarmSearch::search_beam(const std::vector<const data_t*>& queries, std::vector<std::vector<pair_t>>& results,
                                  std::vector<double>& latencies) {
  if (!thread_pool_) throw std::runtime_error("ERROR: SwarmSearch, threads not initialized");
  thread_pool_->search(queries, thread_main_beam, results, latencies);
  return;
}


// main fn the threads continuously run
void* thread_main_beam(void* arg) {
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
  // std::atomic<uint>& completion_counter = pool.team_completion_counter_[team_id];

  // init search context
  const SwarmSearch& searcher = *ctx.searcher_;
  const size_t k = searcher.get_k();
  const std::vector<index_t>& start_nodes = *searcher.get_start_nodes(ctx.thread_id_);
  std::chrono::time_point<std::chrono::high_resolution_clock> tStart, tEnd;

  // initialize search
  if (thread_id == 0) {
    query_id.store(
        pool.query_counter_.fetch_add(1));  // increment the global counter, pass value to other threads on team
    team_list.reset();                      // initializes shared list for next iter
    // completion_counter.store(0);
  }

  // Batch search over the queries
  pthread_barrier_wait(barrier);
  tStart = std::chrono::high_resolution_clock::now();
  uint q = query_id.load(std::memory_order_relaxed);
  while (q < pool.num_queries_) {
    // perform the search over the graph
    auto candidates = searcher.beam_search_beam_((*pool.queries_)[q], start_nodes, visited_list, team_list);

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
      (*pool.latencies_)[q] = std::chrono::duration_cast<std::chrono::duration<double>>(tEnd - tStart).count();

      query_id.store(
          pool.query_counter_.fetch_add(1));  // increment the global counter, pass value to other threads on team
      team_list.reset();                      // initializes shared list for next iter
      // completion_counter.store(0);
    }

    // all threads wait until done
    pthread_barrier_wait(barrier);
    tStart = std::chrono::high_resolution_clock::now();
    q = query_id.load(std::memory_order_relaxed);
  }

  return nullptr;
}

// Swarm Search: normal beam search, no communication across threads
std::priority_queue<pair_t> SwarmSearch::beam_search_beam_(const data_t* query,
                                                                    const std::vector<index_t>& start_nodes,
                                                                    TagArray& visited_list,
                                                                    TagArrayShared& shared_list) const {
  visited_list.reset();
  std::priority_queue<pair_t> top_candidates;  // top b points found (largest first)
  std::priority_queue<pair_t> candidate_set;   // all other nodes (smallest first)

  // First examine the start nodes
  for (const index_t& start_node : start_nodes) {
    float dist = compute_distance_(query, start_node);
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

      // check that another node hasn't added it to the beam!
      if (shared_list.find(neighbor_node)) continue; // already was added to a different beam!

      // compute distance
      float neighbor_dist = compute_distance_(query, neighbor_node);

      // update beam
      if (top_candidates.size() < beam_width_ || neighbor_dist <= top_candidates.top().first) {
        candidate_set.emplace(-neighbor_dist, neighbor_node);
        shared_list.insert(neighbor_node); // mark as a member of a beam

        top_candidates.emplace(neighbor_dist, neighbor_node);
        if (top_candidates.size() > beam_width_) top_candidates.pop();
      }
    }
  }

  while (top_candidates.size() > k_) top_candidates.pop();
  return top_candidates;
}

};  // namespace swarm