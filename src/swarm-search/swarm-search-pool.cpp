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
  visited_list_ = new TagArray(searcher->get_dataset_size());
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
  team_list_top_.resize(num_teams_);
  // team_query_id_ already an array
  team_beam_.resize(num_teams_);
  // team_tally_ already an array
  // team_tally_top_ already an array
  for (size_t team_id = 0; team_id < num_teams_; team_id++) {
    pthread_mutex_init(&team_mutex_[team_id], NULL);
    pthread_barrier_init(&team_barrier_[team_id], NULL, num_threads_per_team);
    team_list_[team_id] = new TagArrayShared(dataset_size);
    team_list_top_[team_id] = new TagArrayShared(dataset_size);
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
    delete team_list_top_[team_id];
  }
  team_mutex_.clear();
  team_barrier_.clear();
  team_list_.clear();
  team_list_top_.clear();
  // team_query_id_
  searcher_ = nullptr;
  // team_tally_
  // team_tally_top_
}

// renew the lists to ensure no reset during batch query
void ThreadPool::renew() {
  for (size_t team_id = 0; team_id < num_teams_; team_id++) {
    team_list_[team_id]->renew();
    team_list_top_[team_id]->renew();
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

  // reset teams
  for (size_t team_id = 0; team_id < num_teams_; team_id++) {
    team_beam_[team_id].clear();
  }

  // set team stats
#ifdef _RECORD_THREAD_STATS
  for (size_t tid = 0; tid < num_threads_; tid++) {
    thread_info_[tid].thread_distances.clear();
    thread_info_[tid].thread_distances.resize(num_queries_,0);
    thread_info_[tid].thread_hops.clear();
    thread_info_[tid].thread_hops.resize(num_queries_,0);
    thread_info_[tid].thread_time_start.clear();
    thread_info_[tid].thread_time_start.resize(num_queries_);
    thread_info_[tid].thread_time_init.clear();
    thread_info_[tid].thread_time_init.resize(num_queries_);
    thread_info_[tid].thread_time_search.clear();
    thread_info_[tid].thread_time_search.resize(num_queries_);
    thread_info_[tid].thread_time_update.clear();
    thread_info_[tid].thread_time_update.resize(num_queries_);
    thread_info_[tid].thread_time_barrier.clear();
    thread_info_[tid].thread_time_barrier.resize(num_queries_);
    thread_info_[tid].thread_time_finish.clear();
    thread_info_[tid].thread_time_finish.resize(num_queries_);
  }
#endif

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
    // size_t cid = (tid % 2) * (MAX_CORES / 2) + (tid / 2);  // distribute threads among the numa nodes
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

// metrics: per-thread stats
void SwarmSearch::process_metrics(size_t print_queries) {
#ifdef _RECORD_THREAD_STATS
  auto& tp = *thread_pool_;

  /* distances */       
  {
    double ave_min_distances = 0;
    double ave_max_distances = 0;
    double ave_ave_distances = 0;
    printf("distances:\n");
    for (size_t q = 0; q < tp.num_queries_; q++) {

      /* print the distances of the workers */
      if (q < print_queries) {
        printf("Q-%u,",q);
        for (size_t tid = 0; tid < tp.num_threads_; tid++) {
          size_t val = tp.thread_info_[tid].thread_distances[q];
          printf("%lu,", val);
        }
        printf("\n");
      }

      /* print the stats */
      size_t min_distances = 100000;
      size_t max_distances = 0;
      double ave_distances = 0.0f;
      size_t active_count = 0;
      for (size_t tid = 0; tid < tp.num_threads_; tid++) {
        size_t val = tp.thread_info_[tid].thread_distances[q];
        if (val > 0) {
          active_count++;
          if (val < min_distances) min_distances = val;
          if (val > max_distances) max_distances = val;
          ave_distances += double(val);
        }
      }
      ave_min_distances += double(min_distances);
      ave_max_distances += double(max_distances);
      ave_ave_distances += (double(ave_distances) / double(active_count));
    }

    ave_min_distances /= double(tp.num_queries_);
    ave_max_distances /= double(tp.num_queries_);
    ave_ave_distances /= double(tp.num_queries_);
    printf(" * distances (min/max/ave): %.3f, %.3f, %.3f\n", ave_min_distances, ave_max_distances, ave_ave_distances);
  }

  /* hops */      
  {  
    double ave_min_hops = 0;
    double ave_max_hops = 0;
    double ave_ave_hops = 0;
    printf("hops:\n");
    for (size_t q = 0; q < tp.num_queries_; q++) {

      /* print the steps of the workers */
      if (q < print_queries) {
        printf("Q-%u,",q);
        for (size_t tid = 0; tid < tp.num_threads_; tid++) {
          size_t val = tp.thread_info_[tid].thread_hops[q];
          printf("%lu,", val);
        }
        printf("\n");
      }

      /* print the stats */
      size_t min_hops = 100000;
      size_t max_hops = 0;
      double ave_hops = 0.0f;
      size_t active_count = 0;
      for (size_t tid = 0; tid < tp.num_threads_; tid++) {
        size_t val = tp.thread_info_[tid].thread_hops[q];
        if (val > 0) {
          active_count++;
          if (val < min_hops) min_hops = val;
          if (val > max_hops) max_hops = val;
          ave_hops += double(val);
        }
      }
      ave_min_hops += double(min_hops);
      ave_max_hops += double(max_hops);
      ave_ave_hops += (double(ave_hops) / double(active_count));
    }
    ave_min_hops /= double(tp.num_queries_);
    ave_max_hops /= double(tp.num_queries_);
    ave_ave_hops /= double(tp.num_queries_);
    printf(" * hops (min/max/ave): %.3f, %.3f, %.3f\n", ave_min_hops, ave_max_hops, ave_ave_hops);
  }

  /* search latency */
  {  
    double ave_min_search = 0.0f;
    double ave_max_search = 0.0f;
    double ave_ave_search = 0.0f;
    printf("latencies:\n");
    for (size_t q = 0; q < tp.num_queries_; q++) {

      /* print the latencies of the workers */
      if (q < print_queries) {
        printf("Q-%u,",q);
        for (size_t tid = 0; tid < tp.num_threads_; tid++) {
          auto t1 = tp.thread_info_[tid].thread_time_start[q];
          auto t2 = tp.thread_info_[tid].thread_time_search[q];
          double val = 0.0f;
          if (t1 != std::chrono::steady_clock::time_point{} && t2 != std::chrono::steady_clock::time_point{}) {
            val = (double) std::chrono::duration<double, std::micro>(t2 - t1).count();
          }
          printf("%.5f,", val);
        }
        printf("\n");
      }

      /* print the stats */
      double min_search = 1000000.0f;
      double max_search = 0.0f;
      double ave_search = 0.0f;
      size_t active_count = 0;
      for (size_t tid = 0; tid < tp.num_threads_; tid++) {
        auto t1 = tp.thread_info_[tid].thread_time_start[q];
        auto t2 = tp.thread_info_[tid].thread_time_search[q];
        if (t1 != std::chrono::steady_clock::time_point{} && t2 != std::chrono::steady_clock::time_point{}) {
          active_count++;
          double val = (double) std::chrono::duration_cast<std::chrono::microseconds>(t2 - t1).count();
          if (val < min_search) min_search = val;
          if (val > max_search) max_search = val;
          ave_search += double(val);
        }
      }
      ave_min_search += double(min_search);
      ave_max_search += double(max_search);
      ave_ave_search += (double(ave_search) / double(active_count));
    }
    ave_min_search /= double(tp.num_queries_);
    ave_max_search /= double(tp.num_queries_);
    ave_ave_search /= double(tp.num_queries_);
    printf(" * search latency (min/max/ave): %.3f, %.3f, %.3f\n", ave_min_search, ave_max_search, ave_ave_search);
  }
#endif
}


};  // namespace swarm