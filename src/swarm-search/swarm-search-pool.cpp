///@file swarm-search-pool.cpp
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

namespace swarm {

// MARK: CONTEXT

// Define BeamSearchContext constructor after BeamSearch is complete
ThreadContext::ThreadContext(const SwarmSearch* searcher, ThreadPool* thread_pool,
                                       size_t thread_id, size_t team_id)
    : searcher_(searcher), thread_pool_(thread_pool), thread_id_(thread_id), team_id_(team_id) {
  // visited_list_ = new TagArray(searcher->get_dataset_size());
}

// MARK: POOL

ThreadPool::ThreadPool(const SwarmSearch* searcher, size_t num_threads_per_team, size_t num_teams)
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
  team_beam_.resize(num_teams_);
  // team_tally_ already an array
  // team_tally_top_ already an array
  for (size_t team_id = 0; team_id < num_teams_; team_id++) {
    pthread_mutex_init(&team_mutex_[team_id], NULL);
    pthread_barrier_init(&team_barrier_[team_id], NULL, num_threads_per_team);
    team_list_[team_id] = new TagArrayShared(dataset_size);
    team_query_id_[team_id].store(team_id);  // INITIALIZE QUERY ID BY TEAM ID
    team_beam_[team_id].clear();
    team_tally_[team_id].store(0);
    team_tally_top_[team_id].store(0);
  }
  
  // create the context for each worker
  thread_info_.clear();
  thread_info_.reserve(num_threads_);
  for (size_t team_id = 0; team_id < num_teams_; team_id++) {
    for (size_t thread_id = 0; thread_id < num_threads_per_team_; thread_id++) {
      thread_info_.emplace_back(searcher_, (this), thread_id, team_id);
    }
  }
  /* tmp: adding threads per team */
  for (auto& v : thread_info_) {
    v.num_threads_per_team_ = num_threads_per_team_;
  }
  threads_.resize(num_threads_);
}

ThreadPool::~ThreadPool() {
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
  // team_tally_
  // team_tally_top_
}

// renew the lists to ensure no reset during batch query
void ThreadPool::renew() {
  for (size_t team_id = 0; team_id < num_teams_; team_id++) {
    team_list_[team_id]->renew();
  }
  for (size_t thread_id = 0; thread_id < num_threads_; thread_id++) {
    thread_info_[thread_id].visited_list_->renew();
  }
}

void ThreadPool::search(const std::vector<const data_t*>& queries, worker_fn_t worker_fn,
                                   std::vector<std::vector<pair_t>>& results, std::vector<double>& latencies) {
  // prepare
  num_queries_ = queries.size();
  queries_ = &queries;
  query_counter_.store(0);
  results.resize(num_queries_);
  results_ = &results;
  latencies.resize(num_queries_);
  latencies_ = &latencies;
  profile_records_.clear();
  if (searcher_->profiling_enabled()) {
    profile_records_.resize(num_queries_ * num_threads_per_team_);
  }

  // reset teams
  for (size_t team_id = 0; team_id < num_teams_; team_id++) {
    team_beam_[team_id].clear();
  }

  // launching the threads
  cpu_set_t cpu_set;
  CPU_ZERO(&cpu_set);
  CPU_SET(0, &cpu_set);
  threads_.resize(num_threads_);
  for (size_t tid = 0; tid < num_threads_; tid++) {
    if (pthread_create(&threads_[tid], NULL, worker_fn, &thread_info_[tid]) != 0)
      throw std::runtime_error("issue creating p_thread #" + std::to_string(tid));

#ifdef _PIN_THREADS
    size_t cid = tid;
    // only want 16 threads per numa core, for normalization between 32-core and 48-core
    if (cid >= 16) {
      cid = NUMA_CORES + (cid - 16);
    }

    CPU_ZERO(&cpu_set);
    CPU_SET(cid, &cpu_set);
    if (pthread_setaffinity_np(threads_[tid], sizeof(cpu_set_t), &cpu_set) != 0)
      throw std::runtime_error("issue pinning p_thread #" + std::to_string(tid) + "to core #" + std::to_string(cid));
#endif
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
  kill_threads();
  num_threads_per_team_ = num_threads_per_team;
  num_teams_ = num_teams;
  num_threads_ = num_teams_ * num_threads_per_team_;
  thread_pool_ = new ThreadPool((this), num_threads_per_team_, num_teams_);
  return;
}

// destroy the threads
void SwarmSearch::kill_threads() {
  num_threads_per_team_ = 0;
  num_teams_ = 0;
  num_threads_ = 0;
  if (thread_pool_) delete thread_pool_;
  thread_pool_ = nullptr;
}

const std::vector<ThreadProfile>& SwarmSearch::get_thread_profiles() const {
  if (!thread_pool_) throw std::runtime_error("ERROR: SwarmSearch, threads not initialized");
  return thread_pool_->profile_records_;
}

};  // namespace swarm
