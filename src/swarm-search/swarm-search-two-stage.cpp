/**
 * @file swarm-search-two-stage.cpp
 * @author Cole Foster (cole_foster@brown.edu)
 * @brief 
 * @date 2026-01-15
 * 
 * @copyright Copyright (c) 2026
 * 
*/


#include <swarm/swarm-search.hpp>
#include <swarm/utils.hpp>
#include <chrono>
#include <numeric>
#include <random>

namespace swarm {

// MARK: SEARCH
/* public swarm search function, normal search */
void SwarmSearch::search_two_stage(const std::vector<const data_t*>& queries,
                                     std::vector<std::vector<pair_t>>& results, std::vector<double>& latencies) {
  if (!thread_pool_) throw std::runtime_error("ERROR: SwarmSearch, threads not initialized");
  thread_pool_->search(queries, thread_main_two_stage, results, latencies);
  return;
}


// MARK: MAIN
/* main function run continuously by the threads */
void* thread_main_two_stage(void* arg) {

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

  /* initialize the search */
  if (thread_id == 0) {
    query_id.store(pool.query_counter_.fetch_add(1, std::memory_order_relaxed));  // increment, pass to other threads
    team_list.reset();                   // initializes shared list for next iter
    team_beam.clear();
    team_beam.resize(SP.k*num_threads);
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
    Beam candidates; 

    if (SP.search_top) {
    
      /* workers participating in first stage */
      if (SP.num_threads_top == 0 || thread_id < SP.num_threads_top) {

        /* exhaustive search on pivots */
        candidates = searcher.swarm_init_beam_((*pool.queries_)[q], start_nodes);
      
        /* OPTION: do I redistribute start nodes here? */
        // leave for now, not much different

        /* perform the first-stage search (on the sparse graph) */
        candidates = searcher.swarm_search_sparse_((*pool.queries_)[q], candidates, visited_list, team_list);
      }

      /* add option for redistribution */
      // 0: no redistribution, 1: redistribute all nodes evenly, 2: redistribute closest nodes
      if (SP.type_starts > 0) {

        /* merge the result of all initial searches */
        pthread_mutex_lock(mutex);  // lock
        team_beam.insert(candidates);
        pthread_mutex_unlock(mutex);  // unlock
        candidates.clear();
        pthread_barrier_wait(barrier);

        /* reset the shared beam list, can delete (b/c not used in this search func) */
        if (thread_id == 0) {
          team_list.reset();
        }
        pthread_barrier_wait(barrier);

        /* full redistribution of nodes */
        if (SP.type_starts == 1) { 
          for (size_t t = 0; t < SP.k; t++) { 
            size_t node_id = (t*num_threads) + thread_id;
            if (node_id >= team_beam.size()) break;
            Candidate start_node = *team_beam.at(node_id);
            start_node.flag = false;
            candidates.insert(start_node);
          }
        } 
        /* redistribution of only the closest m nodes */
        else if (SP.type_starts == 2) { 
          { 
            size_t node_id = thread_id;
            if (node_id >= team_beam.size()) break;
            Candidate start_node = *team_beam.at(node_id);
            start_node.flag = false;
            candidates.insert(start_node);
          }
        /* error */
        } else {
          throw std::runtime_error("Error: incorrect option for type_search given\n");
        }
      }
    } else {
      candidates = searcher.swarm_init_beam_((*pool.queries_)[q], start_nodes);
    }

    /* perform the search over the full graph */
    if (SP.search_bottom) {
      // 0: visited list, 1: beam list, 2: explored list, 3: independent
      if (SP.type_list == 0) {
        candidates = searcher.swarm_search_visited_((*pool.queries_)[q], candidates, visited_list, team_list);
      } else if (SP.type_list == 1) {
        candidates = searcher.swarm_search_beam_((*pool.queries_)[q], candidates, visited_list, team_list);
      } else if (SP.type_list == 2) {
        candidates = searcher.swarm_search_explored_((*pool.queries_)[q], candidates, visited_list, team_list);
      } else if (SP.type_list == 3) {
        candidates = searcher.swarm_search_independent_((*pool.queries_)[q], candidates, visited_list, team_list);
      } else {
        throw std::runtime_error("Error: bad option for type_list given (0-3 only)\n");
      }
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

// MARK: TERM
// TODO: add max_tally later
/* termination condition:  */
bool SwarmSearch::check_termination_sparse_(size_t beam_position) const {
  if (beam_position >= SP_.beam_width_top) {
    return true;
  }
  return false;
}

// MARK: SPARSE
/**
 * @brief swarm search: no communication across threads 
 * 
 * @param query 
 * @param beam 
 * @param visited_list 
 * @param shared_list 
 * @return Beam 
*/
Beam SwarmSearch::swarm_search_sparse_(const data_t* query, Beam& beam, TagArray& visited_list, TagArrayShared& shared_list) const {

#ifdef _RECORD_METRICS
  size_t local_distances = 0;
  size_t local_hops = 0;
#endif
#ifdef _RECORD_REDUNDANCY
  std::unordered_set<index_t> local_explored_list;
  std::unordered_set<index_t> local_visited_list;
#endif
  // visited_list.reset(); // not needed
  std::mt19937 gen(std::chrono::system_clock::now().time_since_epoch().count());

  /* re-init the beam list */
  beam.resize(std::max(SP_.beam_width_top, SP_.k_top));
  {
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
    if (check_termination_sparse_(beam_pos)) break;
    
    /* exploring this node */
    const Candidate& current_candidate = *beam.at(beam_pos);
    index_t current_node = current_candidate.id;
#ifdef _RECORD_METRICS
    local_hops++;
#endif

    /* iterate through a select group of the neighbors */
    index_t num_neighbors;
    const index_t* neighbors = get_neighbors_(current_node, num_neighbors);
    //  - copy to the vector
    std::vector<index_t> neighbors_vec(num_neighbors, 0);
    memcpy(neighbors_vec.data(), neighbors, num_neighbors*sizeof(index_t));
    if (SP_.type_edges == 1) { // reverse for furthest neighbors first
      std::reverse(neighbors_vec.begin(), neighbors_vec.end());
    } else if (SP_.type_edges == 2) { // random neighbors 
      std::shuffle(neighbors_vec.begin(), neighbors_vec.end(), gen);
    } 
    else { /* nothing, closest neighbors */ }
    
    /* iterate through the neighbors */
    for (index_t i = 0; i < num_neighbors; i++) {
      if (i >= SP_.max_neighbors_top) break;
      index_t neighbor_node = neighbors_vec[i];

      // skip if already visited (SHARED LIST)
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
  metrics_hops_top_.fetch_add(local_hops);
  metrics_distance_computations_top_.fetch_add(local_distances);
  metrics_hops_.fetch_add(local_hops);
  metrics_distance_computations_.fetch_add(local_distances);
#endif

  beam.resize(SP_.k_top);
  return beam;
}


}; // namespace swarm