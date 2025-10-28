///@file swarm-search-pool.cpp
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

// MARK: CONTEXT

// Define BeamSearchContext constructor after BeamSearch is complete
SwarmSearchContext::SwarmSearchContext(const SwarmSearch* searcher, SwarmSearchThreadPool* thread_pool,
                                       size_t thread_id, size_t team_id)
    : searcher_(searcher), thread_pool_(thread_pool), thread_id_(thread_id), team_id_(team_id) {
  visited_list_ = new TagArray(searcher->get_dataset_size());
}

// Define BeamSearchContext constructor after BeamSearch is complete
// SwarmSearchContext::SwarmSearchContext(const SwarmSearch* searcher, SwarmSearchThreadPool* thread_pool,
//                                        size_t thread_id, size_t team_id, TagArrayShared* shared_list,
//                                        pthread_mutex_t* mutex, pthread_barrier_t* barrier, std::atomic<uint>*
//                                        query_id, std::priority_queue<pair_t>* queue)
//     : searcher_(searcher),
//       thread_pool_(thread_pool),
//       thread_id_(thread_id),
//       team_id_(team_id),
//       shared_list_(shared_list),
//       mutex_(mutex),
//       barrier_(barrier),
//       query_id_(query_id),
//       queue_(queue) {
//   visited_list_ = new TagArray(searcher->get_dataset_size());
// }

// MARK: POOL

SwarmSearchThreadPool::SwarmSearchThreadPool(const SwarmSearch* searcher, size_t num_threads_per_team, size_t num_teams)
    : searcher_(searcher), num_threads_per_team_(num_threads_per_team), num_teams_(num_teams) {
  num_threads_ = num_teams_ * num_threads_per_team_;
  if (num_threads_ > MAX_CORES) {
    throw std::runtime_error("Error: requested too many threads: MAX_CORES=" + std::to_string(MAX_CORES) +
                             ", requested=" + std::to_string(num_threads_));
  }
  size_t dataset_size = searcher_->get_dataset_size();

  // initialize the data for each team
  team_mutex_.resize(num_teams_);
  team_barrier_.resize(num_teams_);
  team_list_.resize(num_teams_);
  // team_query_id_ already an array
  team_queue_.resize(num_teams_);
  // team_completion_counter_ already an array
  for (size_t team_id = 0; team_id < num_teams_; team_id++) {
    pthread_mutex_init(&team_mutex_[team_id], NULL);
    pthread_barrier_init(&team_barrier_[team_id], NULL, num_threads_per_team);
    team_list_[team_id] = new TagArrayShared(dataset_size);
    team_query_id_[team_id].store(team_id);  // INITIALIZE QUERY ID BY TEAM ID
    while (!team_queue_[team_id].empty()) team_queue_[team_id].pop();
    team_completion_counter_[team_id].store(0);
  }

  // create the context for each worker
  thread_info_.clear();
  thread_info_.reserve(num_threads_);
  for (size_t team_id = 0; team_id < num_teams_; team_id++) {
    for (size_t thread_id = 0; thread_id < num_threads_per_team_; thread_id++) {
      thread_info_.emplace_back(searcher_, (this), thread_id, team_id);
    }
  }
  threads_.resize(num_threads_);
}

SwarmSearchThreadPool::~SwarmSearchThreadPool() {
  // delete the thread vars
  threads_.clear();
  thread_info_.clear();  // destructor destroys visited lists

  // delete per-team vars
  for (size_t team_id = 0; team_id < num_teams_; team_id++) {
    pthread_mutex_destroy(&team_mutex_[team_id]);
    pthread_barrier_destroy(&team_barrier_[team_id]);
    delete team_list_[team_id];
  }
  team_mutex_.clear();
  team_barrier_.clear();
  team_list_.clear();
  // team_query_id_
  searcher_ = nullptr;
  // team_completion_counter_
}

// renew the lists to ensure no reset during batch query
void SwarmSearchThreadPool::renew() {
  for (size_t team_id = 0; team_id < num_teams_; team_id++) {
    team_list_[team_id]->renew();
  }
  for (size_t thread_id = 0; thread_id < num_threads_; thread_id++) {
    thread_info_[thread_id].visited_list_->renew();
  }
}

void SwarmSearchThreadPool::search(const std::vector<const data_t*>& queries, worker_fn_t worker_fn,
                                   std::vector<std::vector<pair_t>>& results, std::vector<double>& latencies) {
  // prepare
  num_queries_ = queries.size();
  queries_ = &queries;
  query_counter_.store(0);
  results.resize(num_queries_);
  results_ = &results;
  latencies.resize(num_queries_);
  latencies_ = &latencies;

  // reset teams
  for (size_t team_id = 0; team_id < num_teams_; team_id++) {
    team_query_id_[team_id].store(team_id);
  }

  // launching the threads
  cpu_set_t cpu_set;
  CPU_ZERO(&cpu_set);
  CPU_SET(0, &cpu_set);
  threads_.resize(num_threads_);
  for (size_t tid = 0; tid < num_threads_; tid++) {
    if (pthread_create(&threads_[tid], NULL, worker_fn, &thread_info_[tid]) != 0)
      throw std::runtime_error("issue creating p_thread #" + std::to_string(tid));
    // size_t cid = tid;
    size_t cid = (tid % 2) * (MAX_CORES / 2) + (tid / 2);  // distribute threads among the numa nodes
    CPU_ZERO(&cpu_set);
    CPU_SET(cid, &cpu_set);
    if (pthread_setaffinity_np(threads_[tid], sizeof(cpu_set_t), &cpu_set) != 0)
      throw std::runtime_error("issue pinning p_thread #" + std::to_string(tid) + "to core #" + std::to_string(cid));
  }

  // done when the threads join
  for (size_t tid = 0; tid < num_threads_; tid++) {
    pthread_join(threads_[tid], NULL);
  }

  return;
}

// MARK: SEARCH

// spawn a set of threads, initializing for search
void SwarmSearch::spawn_threads(size_t num_threads_per_team, size_t num_teams) {
  if (num_threads_per_team_ == num_threads_per_team && num_teams_ == num_teams) return;  // already done
  kill_threads();
  num_threads_per_team_ = num_threads_per_team;
  num_teams_ = num_teams;
  num_threads_ = num_teams_ * num_threads_per_team_;
  thread_pool_ = new SwarmSearchThreadPool((this), num_threads_per_team_, num_teams_);
  return;
}

// destroy the threads
void SwarmSearch::kill_threads() {
  if (thread_pool_) delete thread_pool_;
  thread_pool_ = nullptr;
  num_threads_ = 0;
  num_threads_per_team_ = 0;
  num_teams_ = 0;
}

};  // namespace swarm