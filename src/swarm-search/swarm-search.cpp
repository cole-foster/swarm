///@file swarm-search.cpp
///@author Cole Foster (cole_foster@brown.edu)
///@brief
///@version 0.1
///@date 2025-10-27
///
///@copyright Copyright (c) 2025
///
///

#include <chrono>
#include <cmath>
#include <sched.h>
#include <thread>
#include <swarm/swarm-search.hpp>
#include <swarm/utils.hpp>

namespace swarm {
namespace {

// Owners announce their intent before blocking. Thieves only use try_lock and
// recheck this flag after locking, so an owner waits for at most one claim that
// was already in progress.
class OwnerBeamLock {
 public:
  explicit OwnerBeamLock(ThreadContext& ctx)
      : mutex_(ctx.search_beam_mutex_), owner_waiting_(ctx.beam_owner_waiting_) {
    owner_waiting_.store(true, std::memory_order_release);
    mutex_.lock();
  }

  ~OwnerBeamLock() {
    mutex_.unlock();
    owner_waiting_.store(false, std::memory_order_release);
  }

  OwnerBeamLock(const OwnerBeamLock&) = delete;
  OwnerBeamLock& operator=(const OwnerBeamLock&) = delete;

 private:
  std::mutex& mutex_;
  std::atomic<bool>& owner_waiting_;
};

}  // namespace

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
  kill_beam_threads();
  kill_threads();
}

// MARK: API
/* public swarm search function, normal search */
void SwarmSearch::search(const std::vector<const data_t*>& queries, std::vector<std::vector<pair_t>>& results,
                         std::vector<double>& latencies) {
  if (!thread_pool_) throw std::runtime_error("ERROR: SwarmSearch, threads not initialized");
  if (SP_.k == 0) throw std::invalid_argument("Search k must be greater than zero");
  if (thread_pool_->team_info_.empty() ||
      SP_.k != thread_pool_->team_info_.front()->result_capacity_) {
    throw std::invalid_argument(
        "Search k changed after spawning the swarm thread pool; respawn threads after changing k");
  }
  if (SP_.gamma != MAX_FLOAT && (!std::isfinite(SP_.gamma) || SP_.gamma < 0.0f)) {
    throw std::invalid_argument("Adaptive search gamma must be finite and nonnegative");
  }
  switch (dataset_->get_distance_type()) {
    case DistanceType::L2:
      return search_swarm_impl_<DistanceType::L2>(queries, results, latencies);
    case DistanceType::IP:
      return search_swarm_impl_<DistanceType::IP>(queries, results, latencies);
    default:
      throw std::runtime_error("ERROR: Swarm search has an invalid distance type");
  }
}

template <DistanceType Metric>
void SwarmSearch::search_swarm_impl_(const std::vector<const data_t*>& queries,
                                     std::vector<std::vector<pair_t>>& results, std::vector<double>& latencies) {
  if (SP_.work_stealing) {
    return thread_pool_->search(queries, &thread_main<Metric, true>, results, latencies);
  }
  return thread_pool_->search(queries, &thread_main<Metric, false>, results, latencies);
}

// MARK: MAIN
/* main function run continuously by the threads */
template <DistanceType Metric, bool WorkStealing>
void* thread_main(void* arg) {
  /* init search context */
  ThreadContext& ctx = *reinterpret_cast<ThreadContext*>(arg);
  const SwarmSearch& searcher = *ctx.searcher_;
  const SwarmSearchParams& SP = searcher.get_search_params();

  /* init thread context */
  const size_t thread_id = ctx.thread_id_;
  const size_t team_id = ctx.team_id_;
  const std::vector<index_t>& start_nodes = *searcher.get_start_nodes(thread_id);
  std::chrono::time_point<std::chrono::high_resolution_clock> tStart, tEnd;

  /* init pool context */
  ThreadPool& pool = *ctx.thread_pool_;
  TeamContext& team = *pool.team_info_[team_id];
  std::atomic<uint>& query_id = team.query_id_;
  pthread_barrier_t* barrier = &team.barrier_;
  AtomicVisitedBitset& team_list = team.visited_;
  TeamThreshold& threshold = team.threshold_;
  const SearchBeamViews& team_search_beams = team.search_beams_;
  BeamMergeWorkspace& merge_workspace = team.merge_workspace_;

  /* initialize the search */
  if (thread_id == 0) {
    // Include per-query list reset and team setup in reported latency.
    tStart = std::chrono::high_resolution_clock::now();
    query_id.store(pool.query_counter_->fetch_add(1));  // increment, pass to other threads
    team_list.reset();                                  // initializes shared list for next iter
    threshold.reset();                                  // clears the prior query's bound
    team.work_stealing_.reset();                        // clears work-stealing state
  }

  // Batch search over the queries
  pthread_barrier_wait(barrier);
  uint q = query_id.load(std::memory_order_relaxed);
  while (q < pool.num_queries_) {
    const data_t* query = (*pool.queries_)[q];
    const size_t init_distances =
        searcher.swarm_init_beam_<Metric>(query, start_nodes, ctx.search_beam_, team_list);
    (void)init_distances;

    // Publish the initial local kth distance before traversal. The barrier also
    // prevents a fast worker from stealing another worker's uninitialized start.
    if (SP.gamma != MAX_FLOAT) {
      threshold.publish(ctx.search_beam_.get_distance_at(SP.k - 1));
    }
    pthread_barrier_wait(barrier);

    const size_t internal_distances =
        searcher.internal_swarm_search_<Metric, WorkStealing>(query, ctx.search_beam_, ctx);
    (void)internal_distances;
    pthread_barrier_wait(barrier);

    // team leader saves result and increments thread
    if (thread_id == 0) {
      merge_search_beams(team_search_beams, SP.k, merge_workspace, (*pool.results_)[q]);
      tEnd = std::chrono::high_resolution_clock::now();
      (*pool.latencies_)[q] = std::chrono::duration<double, std::milli>(tEnd - tStart).count();
      tStart = std::chrono::high_resolution_clock::now();
      const uint next_query = pool.query_counter_->fetch_add(1);
      query_id.store(next_query);  // increment, pass to other threads
      if (next_query < pool.num_queries_) {
        team_list.reset();            // initializes the shared list for next iter
        threshold.reset();            // initializes the next query's bound
        team.work_stealing_.reset();  // initializes stealing state for next iter
      }
    }

    // all threads wait until done
    pthread_barrier_wait(barrier);
    q = query_id.load(std::memory_order_relaxed);
  }

  return nullptr;
}

// MARK: START
/* initialize beam: explore all given nodes */
template <DistanceType Metric>
size_t SwarmSearch::swarm_init_beam_(const data_t* query, const std::vector<index_t>& start_nodes, SearchBeam& beam,
                                     AtomicVisitedBitset& visited) const {
  beam.clear();
  const bool adaptive = SP_.gamma != MAX_FLOAT;
  size_t local_distances = 0;

  for (const index_t start_node : start_nodes) {
    if (!visited.insert(start_node)) continue;
    const float distance = compute_distance_<Metric>(query, start_node);
    ++local_distances;
    if (adaptive) {
      beam.insert(start_node, distance);
    } else {
      beam.insert_bounded(start_node, distance, SP_.k);
    }
  }
#ifdef _RECORD_METRICS
  metrics_distance_computations_.fetch_add(local_distances);
  metrics_hops_.fetch_add(1);
#endif
  return local_distances;
}

// MARK: WORK STEALING
Candidate WorkStealingState::wait_for_work(size_t worker,
                                           size_t protected_prefix,
                                           const TeamThreshold* threshold,
                                           float gamma) {
  if (worker >= num_workers_) {
    throw std::out_of_range("Work-stealing worker index is out of range");
  }
  if (beams_.size() != num_workers_) {
    throw std::logic_error("Work-stealing beam views are incomplete");
  }
  // Join the idle set once, then either become the sole polling thief or park.
  {
    std::unique_lock<std::mutex> coordination_lock(coordination_mutex_);
    const bool was_done =
        done_flags_[worker].value.exchange(true, std::memory_order_acq_rel);
    if (!was_done) ++done_count_;

    while (thief_active_ && !terminate_) {
      idle_cv_.wait(coordination_lock, [this]() {
        return terminate_ || !thief_active_;
      });
    }
    if (terminate_) return Candidate{};
    thief_active_ = true;
  }

  size_t empty_rounds = 0;
  while (true) {
    for (size_t offset = 1; offset < num_workers_; ++offset) {
      const size_t victim = (worker + offset) % num_workers_;
      if (done_flags_[victim].value.load(std::memory_order_acquire)) continue;

      WorkStealingBeamView& view = beams_[victim];
      if (view.owner_waiting->load(std::memory_order_acquire)) continue;

      std::unique_lock<std::mutex> beam_lock(*view.mutex, std::try_to_lock);
      if (!beam_lock.owns_lock()) continue;
      if (view.owner_waiting->load(std::memory_order_acquire)) continue;

      // Beam -> coordinator is the only nested lock order. Owners release
      // their beam before entering the coordinator, so this cannot deadlock.
      // Holding both locks closes the claim/idle race: the victim cannot mark
      // itself done after this recheck and before the thief becomes active.
      std::unique_lock<std::mutex> coordination_lock(coordination_mutex_);
      if (terminate_ ||
          done_flags_[victim].value.load(std::memory_order_acquire)) {
        continue;
      }

      const float maximum_distance =
          threshold ? adaptive_distance_limit(gamma, threshold->load())
                    : MAX_FLOAT;
      Candidate candidate =
          view.beam->claim_for_steal(protected_prefix, maximum_distance);
      if (!candidate.valid()) continue;

      done_flags_[worker].value.store(false, std::memory_order_release);
      assert(done_count_ > 0);
      --done_count_;
      thief_active_ = false;
      coordination_lock.unlock();
      idle_cv_.notify_one();
      return candidate;
    }

    {
      std::lock_guard<std::mutex> coordination_lock(coordination_mutex_);
      if (done_count_ == num_workers_) {
        terminate_ = true;
        thief_active_ = false;
        idle_cv_.notify_all();
        return Candidate{};
      }
    }

    ++empty_rounds;
    if (empty_rounds <= 4) {
      sched_yield();
    } else {
      const size_t shift = std::min<size_t>(empty_rounds - 5, 5);
      std::this_thread::sleep_for(
          std::chrono::microseconds(size_t{1} << shift));
    }
  }
}

// MARK: SEARCH
template <DistanceType Metric, bool WorkStealing>
size_t SwarmSearch::internal_swarm_search_(const data_t* query, SearchBeam& beam, ThreadContext& ctx) const {
  const size_t team_id = ctx.team_id_;
  TeamContext& team = *ctx.thread_pool_->team_info_[team_id];
  AtomicVisitedBitset& team_list = team.visited_;
  TeamThreshold& team_threshold = team.threshold_;

  size_t local_distances = 0;
  size_t local_hops = 0;
  const bool adaptive = SP_.gamma != MAX_FLOAT;
  const size_t fixed_beam_size = std::max(SP_.k, SP_.beam_width);

  const auto adaptive_threshold = [&]() {
    return adaptive_distance_limit(SP_.gamma, team_threshold.load());
  };
  const auto publish_local_kth = [&]() {
    team_threshold.publish(beam.get_distance_at(SP_.k - 1));
  };

  if constexpr (!WorkStealing) {
    // Preserve the synchronization-free search path when stealing is disabled.
    while (true) {
      const size_t beam_pos = beam.get_next_and_mark();
      if (beam_pos >= beam.size()) break;

      const float current_distance = beam.get_distance_at(beam_pos);
      float threshold = MAX_FLOAT;
      if (adaptive) {
        threshold = adaptive_threshold();
        if (current_distance > threshold) break;
        beam.prune(threshold, SP_.k);
      } else if (beam_pos >= SP_.beam_width) {
        break;
      }

      const index_t current_node = beam.at(beam_pos)->id;
      local_hops++;

      index_t num_neighbors;
      const index_t* neighbors = get_neighbors_(current_node, num_neighbors);
      bool beam_changed = false;
      for (index_t i = 0; i < num_neighbors; i++) {
        if (SP_.max_neighbors > 0 && i >= SP_.max_neighbors) break;

        const index_t neighbor_node = neighbors[i];
        if (!team_list.insert(neighbor_node)) continue;

        const float neighbor_dist = compute_distance_<Metric>(query, neighbor_node);
        local_distances++;
        if (adaptive) {
          if (neighbor_dist > threshold) continue;
          beam_changed |= beam.insert(neighbor_node, neighbor_dist);
        } else {
          beam.insert_bounded(neighbor_node, neighbor_dist, fixed_beam_size);
        }
      }

      if (adaptive && beam_changed) {
        publish_local_kth();
      }
    }
  } else {
    std::vector<Candidate>& pending = ctx.pending_candidates_;
    while (true) {
      Candidate current;
      float threshold = MAX_FLOAT;
      bool needs_work = false;

      {
        OwnerBeamLock beam_lock(ctx);
        const size_t beam_pos = beam.get_next_and_mark();
        if (beam_pos >= beam.size()) {
          needs_work = true;
        } else {
          current = *beam.at(beam_pos);
          if (adaptive) {
            threshold = adaptive_threshold();
            if (current.dist > threshold) {
              needs_work = true;
            } else {
              beam.prune(threshold, SP_.k);
            }
          } else if (beam_pos >= SP_.beam_width) {
            needs_work = true;
          }
        }
      }

      if (needs_work) {
        // Adaptive eligibility is checked inside the victim lock immediately
        // before marking the candidate. Fixed-width stealing has no distance
        // threshold.
        current = team.work_stealing_.wait_for_work(
            ctx.thread_id_, SP_.k, adaptive ? &team_threshold : nullptr,
            SP_.gamma);
        if (!current.valid()) break;

        current.flag = true;
        {
          OwnerBeamLock beam_lock(ctx);
          const bool beam_changed = adaptive ? beam.insert(current)
                                             : beam.insert_bounded(current, fixed_beam_size);
          if (adaptive && beam_changed) {
            publish_local_kth();
          }
        }

        if (adaptive) {
          // Insertion may lower the team MIN_K. Reload it before expansion;
          // rejected stolen work stays marked in both beams but its neighbors
          // are never visited.
          const float team_kth_distance = team_threshold.load();
          threshold = adaptive_distance_limit(SP_.gamma, team_kth_distance);
          if (!is_adaptive_candidate_eligible(
                  current.dist, SP_.gamma, team_kth_distance)) {
            continue;
          }
        }
      }

      local_hops++;
      pending.clear();
      index_t num_neighbors;
      const index_t* neighbors = get_neighbors_(current.id, num_neighbors);
      for (index_t i = 0; i < num_neighbors; ++i) {
        if (SP_.max_neighbors > 0 && i >= SP_.max_neighbors) break;

        const index_t neighbor_node = neighbors[i];
        if (!team_list.insert(neighbor_node)) continue;

        const float neighbor_dist = compute_distance_<Metric>(query, neighbor_node);
        ++local_distances;
        if (adaptive && neighbor_dist > threshold) continue;
        pending.emplace_back(neighbor_node, neighbor_dist);
      }

      if (!pending.empty()) {
        OwnerBeamLock beam_lock(ctx);
        bool beam_changed = false;
        for (const Candidate& candidate : pending) {
          if (adaptive) {
            beam_changed |= beam.insert(candidate);
          } else {
            beam.insert_bounded(candidate, fixed_beam_size);
          }
        }
        if (adaptive && beam_changed) {
          publish_local_kth();
        }
      }
    }
  }

#ifdef _RECORD_METRICS
  metrics_hops_.fetch_add(local_hops);
  metrics_distance_computations_.fetch_add(local_distances);
#endif

  if constexpr (WorkStealing) {
    OwnerBeamLock beam_lock(ctx);
    beam.truncate(SP_.k);
  } else {
    beam.truncate(SP_.k);
  }
  return local_distances;
}

};  // namespace swarm
