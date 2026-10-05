///@file swarm-search-pool.cpp
///@author Cole Foster (cole_foster@brown.edu)
///@brief NUMA-aware initialization and launch of Swarm search workers
///@version 0.2
///@date 2026-09-05

#include <sched.h>

#include <algorithm>
#include <atomic>
#include <cstring>
#include <exception>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include <swarm/swarm-search.hpp>

namespace swarm {
namespace {

size_t checked_scratch_size(size_t num_workers, size_t k) {
  if (k == 0) throw std::invalid_argument("Swarm thread pool requires k greater than zero");
  if (num_workers > std::numeric_limits<size_t>::max() / k) {
    throw std::length_error("Adaptive threshold scratch size overflow");
  }
  return num_workers * k;
}

void create_pinned_thread(pthread_t* thread, size_t cpu_id, void* (*entry_point)(void*), void* argument) {
#ifdef _PIN_THREADS
  if (cpu_id >= CPU_SETSIZE) {
    throw std::runtime_error("CPU ID exceeds CPU_SETSIZE: " + std::to_string(cpu_id));
  }

  pthread_attr_t attributes;
  int error = pthread_attr_init(&attributes);
  if (error != 0) {
    throw std::runtime_error("Unable to initialize pthread attributes: " + std::string(std::strerror(error)));
  }

  cpu_set_t cpu_set;
  CPU_ZERO(&cpu_set);
  CPU_SET(cpu_id, &cpu_set);
  error = pthread_attr_setaffinity_np(&attributes, sizeof(cpu_set), &cpu_set);
  if (error != 0) {
    pthread_attr_destroy(&attributes);
    throw std::runtime_error("Unable to configure affinity for CPU " + std::to_string(cpu_id) + ": " + std::strerror(error));
  }
  error = pthread_create(thread, &attributes, entry_point, argument);
  pthread_attr_destroy(&attributes);
  if (error != 0) {
    throw std::runtime_error("Unable to create pthread pinned to CPU " + std::to_string(cpu_id) + ": " + std::strerror(error));
  }
#else
  (void) cpu_id;
  const int error = pthread_create(thread, nullptr, entry_point, argument);
  if (error != 0) {
    throw std::runtime_error("Unable to create pthread: " + std::string(std::strerror(error)));
  }
#endif
}

struct InitializationState {
  std::mutex mutex;
  std::string error;

  void record(const std::string& message) {
    std::lock_guard<std::mutex> guard(mutex);
    if (error.empty()) error = message;
  }
};

struct WorkerInitializationTask {
  ThreadPool* pool;
  size_t global_thread_id;
  InitializationState* state;
  size_t global_cpu_id;
};

void* initialize_worker_context(void* raw_task) noexcept {
  auto& task = *static_cast<WorkerInitializationTask*>(raw_task);
  try {
    const size_t team_id = task.global_thread_id / task.pool->num_threads_per_team_;
    const size_t thread_id = task.global_thread_id % task.pool->num_threads_per_team_;
    task.pool->thread_info_[task.global_thread_id] = std::make_unique<ThreadContext> (
            task.pool->searcher_, task.pool, thread_id, team_id);
  } catch (const std::exception& error) {
    task.state->record(error.what());
  } catch (...) {
    task.state->record("Unknown exception initializing worker context");
  }
  return nullptr;
}

struct TeamInitializationTask {
  ThreadPool* pool;
  size_t team_id;
  size_t dataset_size;
  size_t result_capacity;
  InitializationState* state;
  size_t global_cpu_id;
};

void* initialize_team_context(void* raw_task) noexcept {
  auto& task = *static_cast<TeamInitializationTask*>(raw_task);
  try {
    auto team = std::make_unique<TeamContext>(task.dataset_size, task.pool->num_threads_per_team_, 
      static_cast<uint>(task.team_id), task.result_capacity);
    for (size_t thread_id = 0; thread_id < task.pool->num_threads_per_team_; ++thread_id) {
      const size_t global_thread_id = task.team_id * task.pool->num_threads_per_team_ + thread_id;
      if (!task.pool->thread_info_[global_thread_id]) {
        throw std::runtime_error("Worker context was not initialized");
      }
      ThreadContext& worker = *task.pool->thread_info_[global_thread_id];
      team->search_beams_.push_back(&worker.search_beam_);
      team->work_stealing_.add_beam(&worker.search_beam_, &worker.search_beam_mutex_,
                                    &worker.beam_owner_waiting_);
    }
    if (task.team_id == 0) {
      task.pool->query_counter_ = std::make_unique<std::atomic<uint>>(uint{0});
    }
    task.pool->team_info_[task.team_id] = std::move(team);
  } catch (const std::exception& error) {
    task.state->record(error.what());
  } catch (...) {
    task.state->record("Unknown exception initializing team context");
  }
  return nullptr;
}

template <typename Task>
void run_initialization_phase(std::vector<Task>& tasks, void* (*entry_point)(void*), const std::string& description) {
  std::vector<pthread_t> threads(tasks.size());
  size_t created = 0;
  try {
    for (; created < tasks.size(); ++created) {
      create_pinned_thread(&threads[created], tasks[created].global_cpu_id, entry_point, &tasks[created]);
    }
  } catch (...) {
    for (size_t thread = 0; thread < created; ++thread) {
      pthread_join(threads[thread], nullptr);
    }
    throw;
  }

  std::string join_error;
  for (size_t thread = 0; thread < created; ++thread) {
    const int error = pthread_join(threads[thread], nullptr);
    if (error != 0 && join_error.empty()) {
      join_error = std::strerror(error);
    }
  }
  if (!join_error.empty()) {
    throw std::runtime_error("Unable to join " + description + " thread: " + join_error);
  }

  if (!tasks.empty() && !tasks.front().state->error.empty()) {
    throw std::runtime_error("Unable to initialize " + description + ": " + tasks.front().state->error);
  }
}

enum class WorkerGateState { waiting, run, abort };

struct WorkerStartGate {
  std::atomic<WorkerGateState> state{WorkerGateState::waiting};
};

struct WorkerLaunchTask {
  WorkerStartGate* gate;
  ThreadPool::worker_fn_t worker;
  ThreadContext* context;
};

void* launch_worker(void* raw_task) {
  auto& task = *static_cast<WorkerLaunchTask*>(raw_task);
  WorkerGateState state = task.gate->state.load(std::memory_order_acquire);
  while (state == WorkerGateState::waiting) {
    sched_yield();
    state = task.gate->state.load(std::memory_order_acquire);
  }
  if (state == WorkerGateState::abort) return nullptr;
  return task.worker(task.context);
}

}  // namespace

// MARK: CONTEXT
WorkStealingState::WorkStealingState(size_t num_workers)
    : num_workers_(num_workers),
      done_flags_(std::make_unique<WorkStealingDoneFlag[]>(num_workers)) {
  if (num_workers_ == 0) {
    throw std::invalid_argument("Work stealing requires at least one worker");
  }
  beams_.reserve(num_workers_);
  reset();
}

void WorkStealingState::reset() {
  terminate_ = false;
  for (size_t worker = 0; worker < num_workers_; ++worker) {
    done_flags_[worker].value.store(false, std::memory_order_relaxed);
  }
}

void WorkStealingState::add_beam(SearchBeam* beam, std::mutex* mutex,
                                 std::atomic<bool>* owner_waiting) {
  if (!beam || !mutex || !owner_waiting) {
    throw std::invalid_argument("Work-stealing beam view contains a null pointer");
  }
  if (beams_.size() >= num_workers_) {
    throw std::logic_error("Too many work-stealing beam views");
  }
  beams_.push_back({beam, mutex, owner_waiting});
}

ThreadContext::ThreadContext(const SwarmSearch* searcher, ThreadPool* thread_pool, size_t thread_id,
                             size_t team_id)
    : searcher_(searcher),
      thread_pool_(thread_pool),
      thread_id_(thread_id),
      team_id_(team_id),
      threshold_scratch_(
          checked_scratch_size(thread_pool->num_threads_per_team_, searcher->get_search_params().k)) {}

TeamContext::TeamContext(size_t dataset_size, size_t num_threads, uint initial_query_id, size_t result_capacity)
    : visited_(dataset_size),
      leaderboard_(num_threads, result_capacity),
      work_stealing_(num_threads),
      query_id_(initial_query_id) {
  const int error = pthread_barrier_init(&barrier_, nullptr, static_cast<unsigned>(num_threads));
  if (error != 0) {
    throw std::runtime_error("Unable to initialize team barrier: " + std::string(std::strerror(error)));
  }
  try {
    search_beams_.reserve(num_threads);
    merge_workspace_.heap.reserve(num_threads);
    merge_workspace_.seen.reserve(result_capacity);
  } catch (...) {
    pthread_barrier_destroy(&barrier_);
    throw;
  }
}

TeamContext::~TeamContext() { pthread_barrier_destroy(&barrier_); }

// MARK: POOL

ThreadPool::ThreadPool(const SwarmSearch* searcher, size_t num_threads_per_team, size_t num_teams)
    : searcher_(searcher), num_threads_per_team_(num_threads_per_team), num_teams_(num_teams) {

  if (!searcher_) throw std::invalid_argument("ThreadPool searcher is null");
  if (num_threads_per_team_ == 0 || num_teams_ == 0) {
    throw std::invalid_argument("ThreadPool requires at least one thread and one team");
  }
  if (num_threads_per_team_ > MAX_CORES / num_teams_) {
    throw std::invalid_argument("Requested thread count exceeds MAX_CORES=" + std::to_string(MAX_CORES));
  }
  num_threads_ = num_teams_ * num_threads_per_team_;

  threads_.resize(num_threads_);
  thread_info_.resize(num_threads_);
  team_info_.resize(num_teams_);

  const SwarmSearchParams& params = searcher_->get_search_params();

  InitializationState worker_state;
  std::vector<WorkerInitializationTask> worker_tasks;
  worker_tasks.reserve(num_threads_);
  for (size_t global_thread_id = 0; global_thread_id < num_threads_; ++global_thread_id) {
    worker_tasks.push_back({this, global_thread_id, &worker_state, global_thread_id});
  }
  run_initialization_phase(worker_tasks, initialize_worker_context, "worker contexts");

  InitializationState team_state;
  std::vector<TeamInitializationTask> team_tasks;
  team_tasks.reserve(num_teams_);
  for (size_t team_id = 0; team_id < num_teams_; ++team_id) {
    const size_t leader_cpu = team_id * num_threads_per_team_;
    team_tasks.push_back({this, team_id, searcher_->get_dataset_size(), params.k, &team_state, leader_cpu});
  }
  run_initialization_phase(team_tasks, initialize_team_context, "team contexts");

  if (!query_counter_) {
    throw std::runtime_error("Global query counter was not initialized");
  }
}

ThreadPool::~ThreadPool() = default;

void ThreadPool::search(const std::vector<const data_t*>& queries, worker_fn_t worker_fn,
                        std::vector<std::vector<pair_t>>& results, std::vector<double>& latencies) {
  if (!worker_fn) throw std::invalid_argument("Search worker is null");
  if (queries.size() > std::numeric_limits<uint>::max()) {
    throw std::invalid_argument("Query count exceeds uint32_t range");
  }
  num_queries_ = static_cast<uint>(queries.size());
  queries_ = &queries;
  query_counter_->store(0, std::memory_order_relaxed);
  results.resize(num_queries_);
  results_ = &results;
  latencies.resize(num_queries_);
  latencies_ = &latencies;
#ifdef RECORD_WORKER_METRICS
  if (num_queries_ > std::numeric_limits<size_t>::max() / num_threads_) {
    throw std::length_error("Per-worker metrics size exceeds size_t range");
  }
  per_worker_query_stats_.assign(static_cast<size_t>(num_queries_) * num_threads_, {});
#endif

  WorkerStartGate gate;
  std::vector<WorkerLaunchTask> launch_tasks;
  launch_tasks.reserve(num_threads_);
  for (size_t thread = 0; thread < num_threads_; ++thread) {
    launch_tasks.push_back({&gate, worker_fn, thread_info_[thread].get()});
  }

  size_t created = 0;
  try {
    for (; created < num_threads_; ++created) {
      create_pinned_thread(&threads_[created], created, launch_worker,
                           &launch_tasks[created]);
    }
  } catch (...) {
    gate.state.store(WorkerGateState::abort, std::memory_order_release);
    for (size_t thread = 0; thread < created; ++thread) {
      pthread_join(threads_[thread], nullptr);
    }
    throw;
  }

  gate.state.store(WorkerGateState::run, std::memory_order_release);
  std::string join_error;
  for (size_t thread = 0; thread < created; ++thread) {
    const int error = pthread_join(threads_[thread], nullptr);
    if (error != 0 && join_error.empty()) {
      join_error = std::strerror(error);
    }
  }
  if (!join_error.empty()) {
    throw std::runtime_error("Unable to join search worker: " + join_error);
  }
}

void SwarmSearch::spawn_threads(size_t num_threads_per_team,
                                size_t num_teams) {
  kill_threads();
  thread_pool_ = new ThreadPool(this, num_threads_per_team, num_teams);
}
void SwarmSearch::kill_threads() {
  if (thread_pool_) delete thread_pool_;
  thread_pool_ = nullptr;
}

#ifdef RECORD_WORKER_METRICS
const std::vector<PerWorkerQueryStats>& SwarmSearch::get_per_worker_query_stats() const {
  if (!thread_pool_) {
    throw std::runtime_error("ERROR: SwarmSearch, threads not initialized");
  }
  return thread_pool_->per_worker_query_stats_;
}
#endif

}  // namespace swarm
