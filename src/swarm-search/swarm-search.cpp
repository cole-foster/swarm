///@file swarm-search.cpp
///@author Cole Foster (cole_foster@brown.edu)
///@brief 
///@version 0.1
///@date 2025-10-27
///
///@copyright Copyright (c) 2025
///
///

#include <swarm/swarm-search.hpp>
#include <swarm/utils.hpp>
#include <chrono>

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
  kill_threads();
}


// MARK: SEARCH
/* public swarm search function, normal search */
void SwarmSearch::search(const std::vector<const data_t*>& queries,
                                     std::vector<std::vector<pair_t>>& results, std::vector<double>& latencies) {
  if (!thread_pool_) throw std::runtime_error("ERROR: SwarmSearch, threads not initialized");
  thread_pool_->search(queries, thread_main, results, latencies);
  return;
}


// MARK: MAIN
/* main function run continuously by the threads */
void* thread_main(void* arg) {

  /* init search context */
  SwarmSearchContext& ctx = *reinterpret_cast<SwarmSearchContext*>(arg);
  const SwarmSearch& searcher = *ctx.searcher_;
  const SwarmSearchParams& SP = searcher.get_search_params();

  /* init thread context */
  const size_t thread_id = ctx.thread_id_;
  const size_t team_id = ctx.team_id_;
  const size_t num_threads = ctx.num_threads_per_team_;
  const std::vector<index_t>& start_nodes = *searcher.get_start_nodes(thread_id);
  TagArray& visited_list = *ctx.visited_list_;
  std::chrono::time_point<std::chrono::high_resolution_clock> tStart, tEnd;

  /* init pool context */
  SwarmSearchThreadPool& pool = *ctx.thread_pool_;
  std::atomic<uint>& query_id = pool.team_query_id_[team_id];
  pthread_mutex_t* mutex = &pool.team_mutex_[team_id];
  pthread_barrier_t* barrier = &pool.team_barrier_[team_id];
  TagArrayShared& team_list = *pool.team_list_[team_id];
  Beam& team_beam = pool.team_beam_[team_id];
  std::atomic<uint>& team_tally = pool.team_tally_[team_id];

  /* initialize the search */
  if (thread_id == 0) {
    query_id.store(pool.query_counter_.fetch_add(1, std::memory_order_relaxed));  // increment, pass to other threads
    team_list.reset();                   // initializes shared list for next iter
    team_beam.clear();
    team_beam.resize(SP.k*num_threads);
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

    /* initialize the beam */
    Beam candidates = searcher.swarm_init_beam_((*pool.queries_)[q], start_nodes);

    /* perform the search over the graph */
    // 0: visited list, 1: beam list, 2: explored list, 3: independent
    if (SP.type_list == 0) {
      candidates = searcher.swarm_search_visited_((*pool.queries_)[q], candidates, visited_list, team_list, team_tally);
    } else if (SP.type_list == 1) {
      candidates = searcher.swarm_search_beam_((*pool.queries_)[q], candidates, visited_list, team_list);
    } else if (SP.type_list == 2) {
      candidates = searcher.swarm_search_explored_((*pool.queries_)[q], candidates, visited_list, team_list);
    } else if (SP.type_list == 3) {
      candidates = searcher.swarm_search_independent_((*pool.queries_)[q], candidates, visited_list, team_list);
    } else {
      throw std::runtime_error("Error: bad option for type_list given (0-3 only)\n");
    }

    // merge the queues
    pthread_mutex_lock(mutex);  // lock
    team_beam.insert(candidates);
    pthread_mutex_unlock(mutex);  // unlock

    // wait until queue is finished updating from all threads
    pthread_barrier_wait(barrier);
    tEnd = std::chrono::high_resolution_clock::now();

    // team leader saves result and increments thread
    if (thread_id == 0) {
      (*pool.results_)[q] = team_beam.get_pair_vec();
      (*pool.latencies_)[q] = std::chrono::duration<double, std::milli>(tEnd - tStart).count();
      query_id.store(pool.query_counter_.fetch_add(1, std::memory_order_relaxed));  // increment, pass to other threads
      team_list.reset();                   // initializes shared list for next iter
      team_beam.clear();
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


// MARK: STARTS
/* init the beam from the start nodes */
Beam SwarmSearch::swarm_init_beam_(const data_t* query, const std::vector<index_t>& start_nodes) const {
  Beam beam(SP_.k_top);

#ifdef _RECORD_METRICS
  size_t local_distances = start_nodes.size();
#endif

  // Examine the start nodes
  for (const index_t& start_node : start_nodes) {
    float dist = compute_distance_(query, start_node);
    beam.insert(start_node, dist);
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
bool SwarmSearch::check_termination_(size_t beam_position, std::atomic<uint>& tally, bool& flag_tallied) const {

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
  if (tally.load(std::memory_order_relaxed) >= SP_.max_tally) {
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
 * @param visited_list 
 * @param shared_list 
 * @return Beam 
*/
Beam SwarmSearch::swarm_search_visited_(const data_t* query, Beam& beam, TagArray& visited_list, TagArrayShared& shared_list, std::atomic<uint>& tally) const {
#ifdef _RECORD_METRICS
  size_t local_distances = 0;
  size_t local_hops = 0;
#endif
#ifdef _RECORD_REDUNDANCY
  std::unordered_set<index_t> local_explored_list;
  std::unordered_set<index_t> local_visited_list;
#endif
  // visited_list.reset(); // not being used, shared list is the visited array

  /* re-init the beam list */
  beam.resize(std::max(SP_.k, std::max(SP_.max_beam_width, SP_.beam_width)));
  { // update the shared list
    auto init_beam = beam.get_beam_vec();
    for (auto v : init_beam) {
      shared_list.insert(v.id); 
    }
  }
  beam.reset_marks();

  /* perform the swarm search loop: shared visited list */
  bool flag_tallied = false;
  size_t num_steps = 0;
  while (++num_steps <= SP_.max_steps) {
    size_t beam_pos = beam.get_next_and_mark();
    if (beam_pos >= beam.size()) break; // nothing stored to explore

    /* stopping criteria */
    if (check_termination_(beam_pos, tally, flag_tallied)) break;
    
    /* exploring this node */
    const Candidate& current_candidate = *beam.at(beam_pos);
    index_t current_node = current_candidate.id;
#ifdef _RECORD_METRICS
    local_hops++;
#endif
#ifdef _RECORD_REDUNDANCY
    local_explored_list.insert(current_node);
#endif

    /* iterate through the neighbors */
    index_t num_neighbors;
    const index_t* neighbors = get_neighbors_(current_node, num_neighbors);
    for (index_t i = 0; i < num_neighbors; i++) {
      if (SP_.max_neighbors > 0 && i >= SP_.max_neighbors) break;
      index_t neighbor_node = neighbors[i];

      // skip if already visited (SHARED LIST)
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
#endif
#ifdef _RECORD_REDUNDANCY
  pthread_mutex_lock(&redundancy_mutex_);
  metrics_list_explored_.insert(local_explored_list.begin(), local_explored_list.end());
  metrics_list_visited_.insert(local_visited_list.begin(), local_visited_list.end());
  pthread_mutex_unlock(&redundancy_mutex_);
#endif

  beam.resize(SP_.k);
  return beam;
}

// MARK: VISITED (OLD)
/**
 * @brief swarm search: no communication across threads 
 * 
 * @param query 
 * @param beam 
 * @param visited_list 
 * @param shared_list 
 * @return Beam 
*/
Beam SwarmSearch::swarm_search_visited_(const data_t* query, Beam& beam, TagArray& visited_list, TagArrayShared& shared_list) const {
#ifdef _RECORD_METRICS
  size_t local_distances = 0;
  size_t local_hops = 0;
#endif
#ifdef _RECORD_REDUNDANCY
  std::unordered_set<index_t> local_explored_list;
  std::unordered_set<index_t> local_visited_list;
#endif
  visited_list.reset(); // not being used, shared list is the visited array

  /* re-init the beam list */
  beam.resize(std::max(SP_.k, SP_.beam_width));
  { // update the shared list
    auto init_beam = beam.get_beam_vec();
    for (auto v : init_beam) {
      shared_list.insert(v.id); 
    }
  }
  beam.reset_marks();

  /* perform the swarm search loop: shared visited list */
  size_t num_steps = 0;
  while (++num_steps <= SP_.max_steps) {
    size_t beam_pos = beam.get_next_and_mark();
    if (beam_pos >= beam.size()) break; // nothing stored to explore

    /* stopping criteria */
    if (check_termination_(beam_pos)) break;
    
    /* exploring this node */
    const Candidate& current_candidate = *beam.at(beam_pos);
    index_t current_node = current_candidate.id;
#ifdef _RECORD_METRICS
    local_hops++;
#endif
#ifdef _RECORD_REDUNDANCY
    local_explored_list.insert(current_node);
#endif

    /* iterate through the neighbors */
    index_t num_neighbors;
    const index_t* neighbors = get_neighbors_(current_node, num_neighbors);
    for (index_t i = 0; i < num_neighbors; i++) {
      if (SP_.max_neighbors > 0 && i >= SP_.max_neighbors) break;
      index_t neighbor_node = neighbors[i];

      // skip if already visited (SHARED LIST)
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
#endif
#ifdef _RECORD_REDUNDANCY
  pthread_mutex_lock(&redundancy_mutex_);
  metrics_list_explored_.insert(local_explored_list.begin(), local_explored_list.end());
  metrics_list_visited_.insert(local_visited_list.begin(), local_visited_list.end());
  pthread_mutex_unlock(&redundancy_mutex_);
#endif

  beam.resize(SP_.k);
  return beam;
}





// MARK: BEAM
/**
 * @brief swarm search: keeping list of the beam
 * 
 * @param query 
 * @param beam 
 * @param visited_list 
 * @param shared_list 
 * @return Beam 
*/
Beam SwarmSearch::swarm_search_beam_(const data_t* query, Beam& beam, TagArray& visited_list, TagArrayShared& shared_list) const {

#ifdef _RECORD_METRICS
  size_t local_distances = 0;
  size_t local_hops = 0;
#endif
#ifdef _RECORD_REDUNDANCY
  std::unordered_set<index_t> local_explored_list;
  std::unordered_set<index_t> local_visited_list;
#endif
  visited_list.reset();

  /* re-init the beam list */
  beam.resize(std::max(SP_.beam_width, SP_.k));
  { // update the shared list
    auto init_beam = beam.get_beam_vec();
    for (auto v : init_beam) {
      visited_list.insert(v.id); 
      shared_list.insert(v.id); 
    }
  }
  beam.reset_marks();

  /* perform the swarm search loop: shard beam list */
  size_t num_steps = 0;  // counting the start nodes as a step :)
  while (++num_steps <= SP_.max_steps) {
    size_t beam_pos = beam.get_next_and_mark();
    if (beam_pos >= beam.size()) break; // nothing stored to explore

    /* stopping criteria */
    if (check_termination_(beam_pos)) break;
    
    /* exploring this node */
    const Candidate& current_candidate = *beam.at(beam_pos);
    index_t current_node = current_candidate.id;
#ifdef _RECORD_METRICS
    local_hops++;
#endif
#ifdef _RECORD_REDUNDANCY
    local_explored_list.insert(current_node);
#endif

    // TODO: FUNC FOR DROPPING CERTAIN EDGES

    /* iterate through the neighbors */
    index_t num_neighbors;
    const index_t* neighbors = get_neighbors_(current_node, num_neighbors);
    for (index_t i = 0; i < num_neighbors; i++) {
      if (SP_.max_neighbors > 0 && i >= SP_.max_neighbors) break;
      index_t neighbor_node = neighbors[i];

      // skip if already visited by this worker
      if (!visited_list.insert(neighbor_node)) continue;

      // skip if already a member of a different beam
      if (shared_list.find(neighbor_node)) continue;

      // add to the beam (if applicable)
      float neighbor_dist = compute_distance_(query, neighbor_node);
#ifdef _RECORD_METRICS
      local_distances++;
#endif
#ifdef _RECORD_REDUNDANCY
      local_visited_list.insert(neighbor_node);
#endif
      if (beam.insert(neighbor_node, neighbor_dist)) {
        shared_list.insert(neighbor_node);  // mark as a member of a beam
      }
    }
  }

#ifdef _RECORD_METRICS
  metrics_hops_.fetch_add(local_hops);
  metrics_distance_computations_.fetch_add(local_distances);
#endif
#ifdef _RECORD_REDUNDANCY
  pthread_mutex_lock(&redundancy_mutex_);
  metrics_list_explored_.insert(local_explored_list.begin(), local_explored_list.end());
  metrics_list_visited_.insert(local_visited_list.begin(), local_visited_list.end());
  pthread_mutex_unlock(&redundancy_mutex_);
#endif

  beam.resize(SP_.k);
  return beam;
}

// MARK: EXPLORED
/**
 * @brief swarm search: keeping list of the beam
 * 
 * @param query 
 * @param beam 
 * @param visited_list 
 * @param shared_list 
 * @return Beam 
*/
Beam SwarmSearch::swarm_search_explored_(const data_t* query, Beam& beam, TagArray& visited_list, TagArrayShared& shared_list) const {

#ifdef _RECORD_METRICS
  size_t local_distances = 0;
  size_t local_hops = 0;
#endif
#ifdef _RECORD_REDUNDANCY
  std::unordered_set<index_t> local_explored_list;
  std::unordered_set<index_t> local_visited_list;
#endif
  visited_list.reset();

  /* re-init the beam list */
  beam.resize(std::max(SP_.beam_width, SP_.k));
  { // update the shared list
    auto init_beam = beam.get_beam_vec();
    for (auto v : init_beam) {
      visited_list.insert(v.id);
    }
  }
  beam.reset_marks();

  /* perform the swarm search loop: shard beam list */
  size_t num_steps = 0;  // counting the start nodes as a step :)
  while (++num_steps <= SP_.max_steps) {
    size_t beam_pos = beam.get_next_and_mark();
    if (beam_pos >= beam.size()) break; // nothing stored to explore

    /* stopping criteria */
    if (check_termination_(beam_pos)) break;
    
    /* check if another worker has already explored this node */
    const Candidate& current_candidate = *beam.at(beam_pos);
    index_t current_node = current_candidate.id;
    if (!shared_list.insert(current_node)) continue;  // explored!
#ifdef _RECORD_METRICS
    local_hops++;
#endif
#ifdef _RECORD_REDUNDANCY
    local_explored_list.insert(current_node);
#endif

    // TODO: FUNC FOR DROPPING CERTAIN EDGES

    /* iterate through the neighbors */
    index_t num_neighbors;
    const index_t* neighbors = get_neighbors_(current_node, num_neighbors);
    for (index_t i = 0; i < num_neighbors; i++) {
      if (SP_.max_neighbors > 0 && i >= SP_.max_neighbors) break;
      index_t neighbor_node = neighbors[i];

      // skip if already visited by this worker
      if (!visited_list.insert(neighbor_node)) continue;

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
#endif
#ifdef _RECORD_REDUNDANCY
  pthread_mutex_lock(&redundancy_mutex_);
  metrics_list_explored_.insert(local_explored_list.begin(), local_explored_list.end());
  metrics_list_visited_.insert(local_visited_list.begin(), local_visited_list.end());
  pthread_mutex_unlock(&redundancy_mutex_);
#endif

  beam.resize(SP_.k);
  return beam;
}


// MARK: INDEPENDENT
/**
 * @brief swarm search: no communication across threads 
 * 
 * @param query 
 * @param beam 
 * @param visited_list 
 * @param shared_list 
 * @return Beam 
*/
Beam SwarmSearch::swarm_search_independent_(const data_t* query, Beam& beam, TagArray& visited_list, TagArrayShared& shared_list) const {

#ifdef _RECORD_METRICS
  size_t local_distances = 0;
  size_t local_hops = 0;
#endif
#ifdef _RECORD_REDUNDANCY
  std::unordered_set<index_t> local_explored_list;
  std::unordered_set<index_t> local_visited_list;
#endif
  visited_list.reset();

  /* re-init the beam list */
  beam.resize(std::max(SP_.beam_width, SP_.k));
  { // update the visited list
    auto init_beam = beam.get_beam_vec();
    for (auto v : init_beam) {
      visited_list.insert(v.id); 
    }
  }
  beam.reset_marks();

  /* perform the swarm search loop: independent beam searches */
  size_t num_steps = 0;
  while (++num_steps <= SP_.max_steps) {
    size_t beam_pos = beam.get_next_and_mark();
    if (beam_pos >= beam.size()) break; // nothing stored to explore

    /* stopping criteria */
    if (check_termination_(beam_pos)) break;
    
    /* exploring this node */
    const Candidate& current_candidate = *beam.at(beam_pos);
    index_t current_node = current_candidate.id;
#ifdef _RECORD_METRICS
    local_hops++;
#endif
#ifdef _RECORD_REDUNDANCY
    local_explored_list.insert(current_node);
#endif

    // TODO: FUNC FOR DROPPING CERTAIN EDGES

    /* iterate through the neighbors */
    index_t num_neighbors;
    const index_t* neighbors = get_neighbors_(current_node, num_neighbors);
    for (index_t i = 0; i < num_neighbors; i++) {
      if (SP_.max_neighbors > 0 && i >= SP_.max_neighbors) break;
      index_t neighbor_node = neighbors[i];

      // skip if already visited
      if (!visited_list.insert(neighbor_node)) continue;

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
#endif
#ifdef _RECORD_REDUNDANCY
  pthread_mutex_lock(&redundancy_mutex_);
  metrics_list_explored_.insert(local_explored_list.begin(), local_explored_list.end());
  metrics_list_visited_.insert(local_visited_list.begin(), local_visited_list.end());
  pthread_mutex_unlock(&redundancy_mutex_);
#endif

  beam.resize(SP_.k);
  return beam;
}




}; // namespace swarm