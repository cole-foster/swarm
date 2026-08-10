///@file swarm-bruteforce.cpp
///@brief Parallel brute-force search using the SwarmSearch thread pool.

#include <algorithm>
#include <chrono>
#include <swarm/swarm-search.hpp>

namespace swarm {

namespace {
using profile_clock_t = std::chrono::steady_clock;

inline uint64_t elapsed_ns(profile_clock_t::time_point begin, profile_clock_t::time_point end) {
  return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(end - begin).count());
}
}  // namespace

void SwarmSearch::search_bruteforce(const std::vector<const data_t*>& queries,
                                    std::vector<std::vector<pair_t>>& results, std::vector<double>& latencies) {
  if (!thread_pool_) {
    throw std::runtime_error("ERROR: SwarmSearch, threads not initialized");
  }
  thread_pool_->search(queries, thread_main_bruteforce, results, latencies);
}

void* thread_main_bruteforce(void* arg) {
  ThreadContext& ctx = *reinterpret_cast<ThreadContext*>(arg);
  const SwarmSearch& searcher = *ctx.searcher_;
  const SwarmSearchParams& params = searcher.get_search_params();

  const size_t thread_id = ctx.thread_id_;
  const size_t team_id = ctx.team_id_;
  const size_t num_threads = ctx.num_threads_per_team_;
  const size_t dataset_size = searcher.get_dataset_size();

  // Floor partitioning produces contiguous, balanced ranges and covers any
  // remainder when the dataset size is not divisible by the number of threads.
  const size_t start_id = dataset_size * thread_id / num_threads;
  const size_t end_id = dataset_size * (thread_id + 1) / num_threads;
  const size_t block_size = end_id - start_id;

  ThreadPool& pool = *ctx.thread_pool_;
  std::atomic<uint>& query_id = pool.team_query_id_[team_id];
  pthread_mutex_t* mutex = &pool.team_mutex_[team_id];
  pthread_barrier_t* barrier = &pool.team_barrier_[team_id];
  Beam& team_beam = pool.team_beam_[team_id];

  std::chrono::time_point<std::chrono::high_resolution_clock> query_start;
  std::chrono::time_point<std::chrono::high_resolution_clock> query_end;

  if (thread_id == 0) {
    query_id.store(pool.query_counter_.fetch_add(1), std::memory_order_relaxed);
    team_beam.clear();
    // Keep every worker's local top-k during the merge. Besides matching the
    // other SwarmSearch workers, this makes equal-distance ordering independent
    // of which thread acquires the merge mutex first.
    team_beam.resize(params.k * num_threads);
  }

  pthread_barrier_wait(barrier);
  query_start = std::chrono::high_resolution_clock::now();
  uint q = query_id.load(std::memory_order_relaxed);
  while (q < pool.num_queries_) {
    ThreadProfile profile;
    ThreadProfile* profile_ptr = nullptr;
    profile_clock_t::time_point profile_query_start;
    if (searcher.profiling_enabled()) {
      profile.valid = true;
      profile.query_id = q;
      profile.team_id = team_id;
      profile.thread_id = thread_id;
      profile.worker_id = team_id * num_threads + thread_id;
      profile_ptr = &profile;
      profile_query_start = profile_clock_t::now();
    }

    profile_clock_t::time_point search_start;
    if (profile_ptr) search_start = profile_clock_t::now();
    Beam candidates = searcher.swarm_search_bruteforce((*pool.queries_)[q], start_id, block_size, profile_ptr);
    if (profile_ptr) {
      profile.search_ns = elapsed_ns(search_start, profile_clock_t::now());
    }

    profile_clock_t::time_point merge_wait_start;
    if (profile_ptr) merge_wait_start = profile_clock_t::now();
    pthread_mutex_lock(mutex);
    profile_clock_t::time_point merge_start;
    if (profile_ptr) {
      merge_start = profile_clock_t::now();
      profile.merge_wait_ns = elapsed_ns(merge_wait_start, merge_start);
      profile.merge_candidates = candidates.size();
    }
    team_beam.insert(candidates);
    if (profile_ptr) {
      profile.merge_ns = elapsed_ns(merge_start, profile_clock_t::now());
    }
    pthread_mutex_unlock(mutex);

    profile_clock_t::time_point barrier_start;
    if (profile_ptr) barrier_start = profile_clock_t::now();
    pthread_barrier_wait(barrier);
    profile_clock_t::time_point barrier_end;
    if (profile_ptr) {
      barrier_end = profile_clock_t::now();
      profile.barrier_ns = elapsed_ns(barrier_start, barrier_end);
      profile.query_ns = elapsed_ns(profile_query_start, barrier_end);
      pool.profile_records_[q * num_threads + thread_id] = profile;
    }
    query_end = std::chrono::high_resolution_clock::now();

    if (thread_id == 0) {
      (*pool.results_)[q] = team_beam.get_pair_vec();
      if ((*pool.results_)[q].size() > params.k) {
        (*pool.results_)[q].resize(params.k);
      }
      (*pool.latencies_)[q] = std::chrono::duration<double, std::milli>(query_end - query_start).count();
      query_id.store(pool.query_counter_.fetch_add(1), std::memory_order_relaxed);
      team_beam.clear();
    }

    pthread_barrier_wait(barrier);
    query_start = std::chrono::high_resolution_clock::now();
    q = query_id.load(std::memory_order_relaxed);
  }

  return nullptr;
}

Beam SwarmSearch::swarm_search_bruteforce(const data_t* query, size_t start_id, size_t block_size,
                                          ThreadProfile* profile) const {
  if (start_id > dataset_size_) {
    throw std::runtime_error("Brute-force block starts beyond the dataset");
  }

  const size_t end_id = start_id + std::min(block_size, dataset_size_ - start_id);
  Beam candidates(SP_.k);

  for (size_t id = start_id; id < end_id; id++) {
    profile_clock_t::time_point distance_start;
    if (profile) distance_start = profile_clock_t::now();
    const float distance = compute_distance_(query, static_cast<index_t>(id));
    if (profile) {
      profile->distance_ns += elapsed_ns(distance_start, profile_clock_t::now());
      profile->distance_computations++;
      profile->explored_nodes++;
    }

    profile_clock_t::time_point beam_start;
    if (profile) beam_start = profile_clock_t::now();
    candidates.insert(static_cast<index_t>(id), distance);
    if (profile) {
      profile->beam_ns += elapsed_ns(beam_start, profile_clock_t::now());
    }
  }

#ifdef _RECORD_METRICS
  metrics_distance_computations_.fetch_add(end_id - start_id, std::memory_order_relaxed);
#endif

  return candidates;
}

}  // namespace swarm
