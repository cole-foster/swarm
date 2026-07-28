///@file beam-search-pool.cpp
///@author Cole Foster (cole_foster@brown.edu)
///@brief
///@version 0.1
///@date 2025-10-27
///
///@copyright Copyright (c) 2025
///
///

#include <swarm/beam-search.hpp>
#include <swarm/utils.hpp>

#include <chrono>

namespace swarm {

// MARK: Context

// Define BeamSearchContext constructor after BeamSearch is complete
inline BeamSearchContext::BeamSearchContext(const BeamSearch* searcher, BeamSearchThreadPool* thread_pool)
    : searcher_(searcher), thread_pool_(thread_pool) {
  visited_list_ = new TagArray(searcher->get_dataset_size());
}



// MARK: Pool

BeamSearchThreadPool::BeamSearchThreadPool(const BeamSearch* searcher, size_t num_threads) : searcher_(searcher) {
  if (num_threads == 0) throw std::runtime_error("BeamSearch requires at least one thread");
  if (num_threads > MAX_CORES) {
    throw std::runtime_error("Error: requested too many threads: MAX_CORES=" +
                             std::to_string(MAX_CORES) +
                             ", requested=" + std::to_string(num_threads));
  }
  num_threads_ = num_threads;

  // creating the search context (BeamSearchContext) for each thread (visited list, etc.)
  thread_info_.clear();
  thread_info_.reserve(num_threads_);
  for (size_t tid = 0; tid < num_threads_; tid++) {
    thread_info_.emplace_back(searcher_, (this));
  }
  threads_.resize(num_threads_);
}

BeamSearchThreadPool::~BeamSearchThreadPool() {
  threads_.clear();
  thread_info_.clear();
  searcher_ = nullptr;
}

void BeamSearchThreadPool::renew() {
  for (size_t tid = 0; tid < thread_info_.size(); tid++) {
    thread_info_[tid].visited_list_->renew();
  }
}

void BeamSearchThreadPool::search(const std::vector<const data_t*>& queries, worker_fn_t worker_fn, std::vector<std::vector<pair_t>>& results, std::vector<double>& latencies) {
  
  // prepare
  num_queries_ = queries.size();
  queries_ = &queries;
  query_counter_.store(0);
  results.resize(num_queries_);
  results_ = &results;
  latencies.resize(num_queries_);
  latencies_ = &latencies;
  searcher_->reset_query_stats(num_queries_);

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



// MARK: Search

// spawn a set of threads, initializing for search
void BeamSearch::spawn_threads(size_t num_threads) {
  if (thread_pool_ && num_threads_ == num_threads) return;
  kill_threads();
  num_threads_ = num_threads;
  thread_pool_ = new BeamSearchThreadPool((this), num_threads_);
  return;
}

void BeamSearch::kill_threads() {
  if (thread_pool_) delete thread_pool_;
  thread_pool_ = nullptr;
  num_threads_ = 0;
}

// function for parallel searches, using the thread pool
void BeamSearch::search(const std::vector<const data_t*>& queries, std::vector<std::vector<pair_t>>& results, std::vector<double>& latencies) {
  if (!thread_pool_) {
    // printf("No threads initialized, running sequential searches\n");
    search_sequential(queries, results, latencies);
    return;
  }
  thread_pool_->search(queries, beam_thread_main, results, latencies);
  return;
}


// main fn the threads continuously run
void* beam_thread_main(void* arg) {
  BeamSearchContext& ctx = *reinterpret_cast<BeamSearchContext*>(arg);
  BeamSearchThreadPool& pool = *ctx.thread_pool_;
  const BeamSearch& searcher = *ctx.searcher_;
  std::chrono::time_point<std::chrono::high_resolution_clock> tStart, tEnd;

  // search over the queries
  uint q = pool.query_counter_.fetch_add(1, std::memory_order_relaxed);
  while (q < pool.num_queries_) {
    // Keep frequently updated counters private to this worker. Publishing them
    // only once avoids cache-line contention between adjacent query records.
    BeamSearchStats stats;
    tStart = std::chrono::high_resolution_clock::now();
    Beam candidates =
        searcher.beam_search_((*pool.queries_)[q], *ctx.visited_list_, &stats);
    tEnd = std::chrono::high_resolution_clock::now();
    (*pool.results_)[q] = candidates.get_pair_vec();
    (*pool.latencies_)[q] = std::chrono::duration<double, std::milli>(tEnd - tStart).count();
    if (searcher.profiling_enabled()) {
      stats.query_ns = static_cast<uint64_t>((*pool.latencies_)[q] * 1.0e6);
    }
    searcher.set_query_stats(q, stats);
    q = pool.query_counter_.fetch_add(1, std::memory_order_relaxed);
  }

  return nullptr;
}

};  // namespace swarm
