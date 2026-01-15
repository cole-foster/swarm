///@file swarm-search-hierarchy.cpp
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

namespace swarm {

/* Collect num_nodes from beam, using RNG test then knn */
Beam SwarmSearch::reduce_rng(Beam& beam, size_t num_nodes) const {
  if (beam.size() <= num_nodes) return beam;

#ifdef _RECORD_METRICS
  size_t local_distances = 0;
#endif

  /* HSP Test */
//   const std::vector<Candidate> all_nodes = beam.get_beam_vector();
//   std::vector<Candidate> nodes = all_nodes;
//   beam.clear();
//   while (beam.size() < num_nodes) {

//     /* add the next neighbor */
//     Candidate cand1 = nodes[0];
//     beam.insert(cand1);
//     float distq1 = cand1.dist;

//     /* loop to find invalidate neighbors */
//     std::vector<Candidate> safe_nodes;
//     for (Candidate cand2 : nodes) {
//       if (cand2.id == cand1.id) continue;
//       float distq2 = cand2.dist;
      
//       /* cand2 is further from Q than cand1 */
//       /* cand2 is safe if it is closer to q than cand1 */
//       float dist12 = compute_distance_(cand1.id, cand2.id);
// #ifdef _RECORD_METRICS
//         local_distances++;
// #endif
//       if (dist12 >= distq2) {
//         safe_nodes.push_back(cand2);
//       }
//     }
//     if (safe_nodes.size() <= 0) break;

//     nodes = safe_nodes;
//     safe_nodes.clear();
//   }
  
//   /* RNG Test */
//   nodes = beam.get_beam_vector();
//   beam.clear();
//   for (Candidate cand2 : nodes) {
//     float distq2 = cand2.dist;
//     bool flag_neighbor = true;

//     // test for all other nodes as interfering
//     for (Candidate cand3 : all_nodes) {
//       if (cand2.id == cand3.id) continue;
//       float distq3 = cand3.dist;

//       /* test rng inequality */
//       if (distq3 < distq2) {
//         float dist23 = compute_distance_(cand2.id, cand3.id);
// #ifdef _RECORD_METRICS
//         local_distances++;
// #endif
//         if (dist23 < distq2) {
//           flag_neighbor = false;
//           break;
//         }
//       }
//     }

//     /* add as a neighbor */
//     if (flag_neighbor) {
//       beam.insert(cand2);
//     }
//   }

  const std::vector<Candidate> all_nodes = beam.get_beam_vector();
  beam.clear();
  for (Candidate cand2 : all_nodes) {
    float distq2 = cand2.dist;
    bool flag_neighbor = true;

    // test for all other nodes as interfering
    for (Candidate cand3 : all_nodes) {
      if (cand2.id == cand3.id) continue;
      float distq3 = cand3.dist;

      /* test rng inequality */
      if (distq3 < distq2) {
        float dist23 = compute_distance_(cand2.id, cand3.id);
#ifdef _RECORD_METRICS
        local_distances++;
#endif
        if (dist23 < distq2) {
          flag_neighbor = false;
          break;
        }
      }
    }

    /* add as a neighbor */
    if (flag_neighbor) {
      beam.insert(cand2);
    }
  }
  ave_deg_ += (double) beam.size();

  /* add the knn until the beam is the proper size */
  for (Candidate cand2 : all_nodes) {
    if (beam.size() >= num_nodes) break;
    beam.insert(cand2); // won't add if already in
  }

#ifdef _RECORD_METRICS
  metrics_distance_computations_.fetch_add(local_distances);
  metrics_distance_computations_top_.fetch_add(local_distances);
#endif
  return beam;
}


/* Collect num_nodes from beam, using RNG test then knn */
Beam SwarmSearch::reduce_hsp(Beam& beam, size_t num_nodes) const {
  // if (beam.size() <= num_nodes) return beam;

#ifdef _RECORD_METRICS
  size_t local_distances = 0;
#endif
  
  /* HSP Test */
  const std::vector<Candidate> all_nodes = beam.get_beam_vector();
  std::vector<Candidate> nodes = all_nodes;
  beam.clear();
  while (beam.size() < num_nodes) {

    /* add the next neighbor */
    Candidate cand1 = nodes[0];
    beam.insert(cand1);
    float distq1 = cand1.dist;

    /* loop to find invalidate neighbors */
    std::vector<Candidate> safe_nodes;
    for (Candidate cand2 : nodes) {
      if (cand2.id == cand1.id) continue;
      float distq2 = cand2.dist;
      
      /* cand2 is safe if it is closer to q than cand1 */
      float dist12 = compute_distance_(cand1.id, cand2.id);
#ifdef _RECORD_METRICS
        local_distances++;
#endif
      if (dist12 >= distq2) {
        safe_nodes.push_back(cand2);
      }
      // safe_nodes.push_back(cand2);
    }
    if (safe_nodes.size() <= 0) break;
    nodes = safe_nodes;
  }
  ave_deg_ += (double) beam.size();

  /* add the knn until the beam is the proper size */
  for (Candidate cand2 : all_nodes) {
    if (beam.size() >= num_nodes) break;
    beam.insert(cand2); // won't add if already in
  }

#ifdef _RECORD_METRICS
  metrics_distance_computations_.fetch_add(local_distances);
  metrics_distance_computations_top_.fetch_add(local_distances);
#endif
  
  beam.resize(num_nodes);
  return beam;
}

// function for parallel searches, using the thread pool
void SwarmSearch::search_hierarchy(const std::vector<const data_t*>& queries, std::vector<std::vector<pair_t>>& results,
                                   std::vector<double>& latencies) {
  if (!thread_pool_) throw std::runtime_error("ERROR: SwarmSearch, threads not initialized");
  if (!graph_top_) throw std::runtime_error("ERROR: SwarmSearch, no top layer graph given");
  thread_pool_->search(queries, thread_main_hierarchy, results, latencies);
  return;
}

// MARK: MAIN
// main fn the threads continuously run
void* thread_main_hierarchy(void* arg) {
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
  const std::vector<index_t> start_nodes = *searcher.get_start_nodes_top(ctx.thread_id_);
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

    //======================================================================
    //                SEARCH ON TOP
    auto candidates = searcher.beam_search_hierarchy_top_((*pool.queries_)[q], start_nodes, team_list);

    //======================================================================
    //                REDISTRIBUTION OF START NODES 
    // 0: none, 1: all nodes by closeness, 2: single closest, 3: RNG, 4: HSP
    if (searcher.type_starts <= 0 || searcher.type_starts >= 5) {
      // nothing: no redistribution
    } else {

      /* merge the start nodes */
      pthread_mutex_lock(mutex);
      team_beam.insert(candidates);
      pthread_mutex_unlock(mutex);
      candidates.clear();
      if (thread_id == 0) {
        team_list.reset();
      }
      pthread_barrier_wait(barrier);
      
      /* redistribute the start nodes */
      if (searcher.type_starts == 1) {
        /* redistribute all start nodes by closeness */
        for (size_t t = 0; t < k_top; t++) { 
          size_t node_id = (t*num_threads) + thread_id;
          if (node_id >= team_beam.size()) break;
          Candidate start_node = *team_beam.at(node_id);
          start_node.flag = false;
          candidates.insert(start_node);
        }
      } else if (searcher.type_starts == 2) {
        
        /* redistribute just the single closest starts */
        {
          size_t node_id = thread_id;
          if (node_id >= team_beam.size()) break;
          Candidate start_node = *team_beam.at(node_id);
          start_node.flag = false;
          candidates.insert(start_node);
        }
      } else if (searcher.type_starts == 3) {

        /* redistribute based on the rng */
        if (thread_id == 0) {
          team_beam = searcher.reduce_rng(team_beam, num_threads);
        }
        pthread_barrier_wait(barrier);
        {
          size_t node_id = thread_id;
          if (node_id >= team_beam.size()) break;
          Candidate start_node = *team_beam.at(node_id);
          start_node.flag = false;
          candidates.insert(start_node);
        }
      } else if (searcher.type_starts == 4) {

        /* redistribute based on the hsp */
        if (thread_id == 0) {
          team_beam = searcher.reduce_hsp(team_beam, num_threads);
        }
        pthread_barrier_wait(barrier);
        {
          size_t node_id = thread_id;
          if (node_id >= team_beam.size()) break;
          Candidate start_node = *team_beam.at(node_id);
          start_node.flag = false;
          candidates.insert(start_node);
        }
      }
    }
    //======================================================================

    if (searcher.search_bottom_) {
      candidates = searcher.beam_search_hierarchy_((*pool.queries_)[q], candidates, team_list, team_tally);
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


// MARK: TOP SEARCH
///@brief Search to get start node from top layer. Shared visited list
///
///@param query
///@param start_nodes
///@param visited_list
///@param shared_list
///@return Beam
///
Beam SwarmSearch::beam_search_hierarchy_top_(const data_t* query, const std::vector<index_t>& start_nodes, TagArrayShared& shared_list) const {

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

    // iterate through the neighbors
    index_t num_neighbors;
    const index_t* neighbors = get_neighbors_top_(current_node, num_neighbors);
    for (size_t i = 0; i < num_neighbors; i++) {
      if (max_neighbors_top_ > 0 && i >= max_neighbors_top_) break;
      index_t neighbor_node = neighbors[i];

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
}  // fn beam_search_hierarchy_top_


// MARK: SEARCH
// Swarm Search: normal beam search, no communication across threads
// the shared list acts as a shared visited list
Beam SwarmSearch::beam_search_hierarchy_(const data_t* query, Beam& beam, TagArrayShared& shared_list, 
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
}  // fn beam_search_hierarchy_

};  // namespace swarm