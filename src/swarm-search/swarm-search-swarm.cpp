///@file swarm-search-swarm.cpp
///@author Cole Foster (cole_foster@brown.edu)
///@brief
///@version 0.1
///@date 2025-11-19
///
///@copyright Copyright (c) 2025
///
///

#include <chrono>
#include <swarm/swarm-search.hpp>
#include <swarm/utils.hpp>

#include <random>

namespace swarm {

// function for parallel searches, using the thread pool
void SwarmSearch::search_swarm(const std::vector<const data_t*>& queries, std::vector<std::vector<pair_t>>& results,
                                   std::vector<double>& latencies) {
  if (!thread_pool_) throw std::runtime_error("ERROR: SwarmSearch, threads not initialized");
  thread_pool_->search(queries, thread_main_swarm, results, latencies);
  return;
}

// MARK: MAIN
// main fn the threads continuously run
void* thread_main_swarm(void* arg) {
  // init thread context
  SwarmSearchContext& ctx = *reinterpret_cast<SwarmSearchContext*>(arg);
  const size_t thread_id = ctx.thread_id_;
  const size_t team_id = ctx.team_id_;
  const size_t num_threads = ctx.num_threads_per_team_;
  TagArray& visited_list = *ctx.visited_list_;

  // init pool context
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
  const size_t k_top = searcher.get_k_top();
  const std::vector<index_t> start_nodes = *searcher.get_start_nodes(ctx.thread_id_);
  const bool search_top_ = searcher.search_top_;
  std::chrono::time_point<std::chrono::high_resolution_clock> tStart, tEnd;

  // initialize search
  if (thread_id == 0) {
    query_id.store(pool.query_counter_.fetch_add(
        1, std::memory_order_relaxed));  // increment the counter, pass value to other threads on team
    team_list.reset();                   // initializes shared list for next iter
    team_tally.store(0);
    team_beam.resize(k_top*num_threads);
  }

  // Batch search over the queries
  pthread_barrier_wait(barrier);
  tStart = std::chrono::high_resolution_clock::now();
  uint q = query_id.load(std::memory_order_relaxed);
  while (q < pool.num_queries_) {

    Beam top_candidates;

    /* no initial graph search, just start nodes */
    if (!searcher.search_top_) {
      top_candidates = searcher.swarm_init_beam_((*pool.queries_)[q], start_nodes, team_list);
    } 
    /* swarm search to get start nodes  */
    else {
      top_candidates = searcher.swarm_search_starts_((*pool.queries_)[q], start_nodes, team_list);

      // merge the potential start nodes
      pthread_mutex_lock(mutex);  // lock
      team_beam.insert(top_candidates);
      pthread_mutex_unlock(mutex);  // unlock

      // setup for bottom layer search
      if (thread_id == 0) {
        team_list.reset();
      }
      pthread_barrier_wait(barrier);

      /* distribute best start nodes across the workers */
      if (searcher.search_top_join_) {
        top_candidates.clear();
        for (size_t t = 0; t < k_top; t++) { 
          size_t node_id = (t*num_threads) + thread_id;
          if (node_id >= team_beam.size()) break;
          Candidate start_node = *team_beam.at(node_id);
          start_node.flag = false;
          top_candidates.insert(start_node);
        }
      }
    }

    /* swarm search on the bottom */
    
    Beam candidates;
    if (searcher.search_bottom_) {
      candidates = searcher.swarm_search_((*pool.queries_)[q], top_candidates, team_list, team_tally);
    } else {
      candidates = top_candidates; // to measure recall of the start nodes 
    }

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
      team_beam.clear();
    }

    // all threads wait until done
    pthread_barrier_wait(barrier);
    tStart = std::chrono::high_resolution_clock::now();
    q = query_id.load(std::memory_order_relaxed);
  }

  return nullptr;
}  // fn thread_main_hierarchy


// MARK: INIT BEAM
Beam SwarmSearch::swarm_init_beam_(const data_t* query, const std::vector<index_t>& start_nodes, TagArrayShared& shared_list) const {
  size_t max_beam_size = std::max(beam_width_top_, k_top_);
  Beam beam(max_beam_size);

#ifdef _RECORD_METRICS
  size_t local_distances = 0;
#endif

  /* Examine the start nodes */
  for (const index_t& start_node : start_nodes) {
    float dist = compute_distance_(query, start_node);
#ifdef _RECORD_METRICS
    local_distances++;
#endif
    shared_list.insert(start_node);  // shared visted list
    beam.insert(start_node, dist);
  }

#ifdef _RECORD_METRICS
  metrics_hops_top_.fetch_add(1);
  metrics_distance_computations_top_.fetch_add(local_distances);

  /* also add to the overall distances */
  metrics_hops_.fetch_add(1);
  metrics_distance_computations_.fetch_add(local_distances);
#endif

  beam.resize(k_top_);
  return beam;
}

// MARK: STARTS
///@brief Search to get start node from top layer. Shared visited list
///
///@param query
///@param start_nodes
///@param visited_list
///@param shared_list
///@return Beam
///
Beam SwarmSearch::swarm_search_starts_(const data_t* query, const std::vector<index_t>& start_nodes, TagArrayShared& shared_list) const {

  size_t max_beam_size = std::max(beam_width_top_, k_top_);
  Beam beam(max_beam_size);

#ifdef _RECORD_METRICS
  size_t local_distances = 0;
#endif

  /* Examine the start nodes */
  for (const index_t& start_node : start_nodes) {
    float dist = compute_distance_(query, start_node);
#ifdef _RECORD_METRICS
    local_distances++;
#endif
    shared_list.insert(start_node);  // shared visted list
    beam.insert(start_node, dist);
  }

  //> Perform the beam search loop
  bool flag_tallied = false;
  size_t num_steps = 1;
  while (++num_steps <= max_steps_top_) {

    // stopping criteria: if nothing in beam left to explore
    size_t next_beam_pos = beam.get_next_and_mark();
    if (next_beam_pos >= beam.size()) break;

    // stopping criteria: explored all nodes in the beam
    if (next_beam_pos >= beam_width_top_) break;

    // explore this node
    const Candidate& current_candidate = *beam.at(next_beam_pos);
    index_t current_node = current_candidate.id;
    float current_dist = current_candidate.dist;

    // get the neighbors from the same graph
    index_t num_neighbors;
    const index_t* neighbors = get_neighbors_(current_node, num_neighbors);

    // collect the neighbors of interest
    std::vector<index_t> neighbors_vec;
    if (search_top_type == 0) { // closest neighbors
      for (size_t i = 0; i < num_neighbors; i++) {
        if (max_neighbors_top_ > 0 && i >= max_neighbors_top_) break;
        index_t neighbor_node = neighbors[i];
        neighbors_vec.push_back(neighbor_node);
      }
    } else if (search_top_type == 1) { // furthest neighbors
      for (size_t i = 0; i < num_neighbors; i++) {
        if (max_neighbors_top_ > 0 && i >= max_neighbors_top_) break;
        int correct_index = (int) num_neighbors - i - 1; 
        index_t neighbor_node = neighbors[correct_index];
        neighbors_vec.push_back(neighbor_node);
      } 
    } else { // random neighbors 

      for (size_t i = 0; i < num_neighbors; i++) {
        index_t neighbor_node = neighbors[i];
        neighbors_vec.push_back(neighbor_node);
      }

      // randomly shuffle the neighbors 
      std::mt19937 gen(1);              // Mersenne Twister RNG
      std::shuffle(neighbors_vec.begin(), neighbors_vec.end(), gen);
      if (neighbors_vec.size() > max_neighbors_top_) neighbors_vec.resize(max_neighbors_top_);
    }

    /* iterate through the neighbors of interest */
    for (index_t neighbor_node : neighbors_vec) {

      // skip if already visited by a different search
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
  metrics_hops_top_.fetch_add(num_steps - 1);
  metrics_distance_computations_top_.fetch_add(local_distances);

  /* also add to the overall distances */
  metrics_hops_.fetch_add(num_steps - 1);
  metrics_distance_computations_.fetch_add(local_distances);
#endif

  beam.resize(k_top_);
  return beam;
}  // fn swarm_search_starts_


// MARK: SEARCH
// Swarm Search: normal beam search, no communication across threads
// the shared list acts as a shared visited list
Beam SwarmSearch::swarm_search_(const data_t* query, Beam& beam, TagArrayShared& shared_list, 
      std::atomic<uint>& tally) const {

#ifdef _RECORD_METRICS
  size_t local_distances = 0;
#endif

  /* re-init the beam list */
  size_t max_beam_size = std::max(beam_width_, k_);
  beam.resize(max_beam_size);
  beam.reset_marks();
  for (size_t i = 0; i < beam.size(); i++) {
    size_t next_beam_pos = beam.get_next_and_mark();
    const Candidate& start_node = *beam.at(next_beam_pos);
    shared_list.insert(start_node.id); // mark as visited already so no one takes
  }
  beam.reset_marks();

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
      beam.insert(neighbor_node, neighbor_dist);
    }
  }

#ifdef _RECORD_METRICS
  metrics_hops_.fetch_add(num_steps - 1);
  metrics_distance_computations_.fetch_add(local_distances);
#endif

  beam.resize(k_);
  return beam;
}  // fn swarm_search_

};  // namespace swarm