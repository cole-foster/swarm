///@file swarm-search-independent.cpp
///@author Cole Foster (cole_foster@brown.edu)
///@brief 
///@version 0.1
///@date 2025-10-27
///
///@copyright Copyright (c) 2025
///
///

#include "swarm-search.hpp"
#include "utils.hpp"


namespace swarm {


// function for parallel searches, using the thread pool
void SwarmSearch::search_independent(const std::vector<const data_t*>& queries, std::vector<std::vector<pair_t>>& results) {
  if (!thread_pool_) throw std::runtime_error("ERROR: SwarmSearch, threads not initialized");
  thread_pool_->search(queries, thread_main_independent, results);
  return;
}

// TODO: modify to use teams

// main fn the threads continuously run
void* thread_main_independent(void* arg) {
  SwarmSearchContext& ctx = *reinterpret_cast<SwarmSearchContext*>(arg);
  SwarmSearchThreadPool& pool = *ctx.thread_pool_;
  const SwarmSearch& searcher = *ctx.searcher_;
  const size_t k = searcher.get_k();
  const std::vector<index_t>* start_nodes = searcher.get_start_nodes(ctx.thread_id_);

  // search over the queries
  uint q = ctx.query_id_->load(std::memory_order_seq_cst); // INITIALIZE QUERY ID BY TEAM ID
  while (q < pool.num_queries_) {

    // perform the search over the graph
    auto candidates = searcher.beam_search_independent_((*pool.queries_)[q], *start_nodes, *ctx.visited_list_);

    // merge the queues
    pthread_mutex_lock(ctx.mutex_); // lock
    merge_queues(*ctx.queue_, candidates, k);
    pthread_mutex_unlock(ctx.mutex_); // unlock

    // wait until queue is finished updating from all threads
    pthread_barrier_wait(ctx.barrier_);

    // team leader saves result and increments thread
    if (ctx.thread_id_ == 0) {
      queue_to_vec(*ctx.queue_, (*pool.results_)[q]);
      ctx.query_id_->store(pool.query_counter_.fetch_add(1)); // increment the global counter, pass value to other threads on team
      ctx.shared_list_->reset();                              // initializes shared list for next iter
    }

    // all threads wait until done
    pthread_barrier_wait(ctx.barrier_);
    q = ctx.query_id_->load(std::memory_order_seq_cst);
  }

  return nullptr;
}


// Swarm Search: normal beam search, no communication across threads
std::priority_queue<pair_t> SwarmSearch::beam_search_independent_(const data_t* query_ptr, const std::vector<index_t>& start_nodes, TagArray& visited_list) const {
  visited_list.reset();
  std::priority_queue<pair_t> top_candidates;  // top b points found (largest first)
  std::priority_queue<pair_t> candidate_set;   // all other nodes (smallest first)

  // First examine the start nodes
  for (const index_t& start_node : start_nodes) {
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



}; // namespace swarm