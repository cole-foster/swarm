///@file swarm-search.hpp
///@author Cole Foster (cole_foster@brown.edu)
///@brief
///@version 0.1
///@date 2025-10-27
///
///@copyright Copyright (c) 2025
///
///

#include <pthread.h>

#include <atomic>
#include <memory>
#include <swarm/common.hpp>
#include <swarm/dataset.hpp>
#include <swarm/graph.hpp>
#include <swarm/list.hpp>
#include <swarm/merge.hpp>
#include <swarm/queue.hpp>
#include <swarm/start-nodes.hpp>

namespace swarm {

// declare the three classes for references
struct ThreadContext;
struct TeamContext;
struct ThreadPool;
class SwarmSearch;

// MARK: CONTEXT
// Per-thread struct to hold data, persistent across searches
struct ThreadContext {
  const SwarmSearch* searcher_{nullptr};         // non-owning
  ThreadPool* thread_pool_{nullptr};  // non-owning
  // per-thread variables
  size_t thread_id_{0};
  size_t team_id_{0};
  SearchBeam search_beam_{};

  ThreadContext(const SwarmSearch* searcher, ThreadPool* thread_pool,
                size_t thread_id, size_t team_id,
                size_t initial_beam_capacity);

  // Contexts are non-copyable, but movable so the context vector can reserve storage.
  ThreadContext(const ThreadContext&) = delete;
  ThreadContext& operator=(const ThreadContext&) = delete;
  ThreadContext(ThreadContext&&) noexcept = default;
  ThreadContext& operator=(ThreadContext&&) noexcept = default;

};  // struct ThreadContext

// Shared state for one team, allocated and initialized by its pinned leader.
struct TeamContext {
  pthread_barrier_t barrier_{};
  AtomicVisitedBitset visited_;
  std::atomic<uint> query_id_{0};
  std::atomic<int> tally_{0};
  SearchBeamViews search_beams_{};
  BeamMergeWorkspace merge_workspace_{};

  TeamContext(size_t dataset_size, size_t num_threads,
              uint initial_query_id, size_t result_capacity);
  ~TeamContext();

  TeamContext(const TeamContext&) = delete;
  TeamContext& operator=(const TeamContext&) = delete;
  TeamContext(TeamContext&&) = delete;
  TeamContext& operator=(TeamContext&&) = delete;
};

// MARK: POOL
// Thread pool, each thread can handle a beam search for a query (in parallel)
struct ThreadPool {
  const SwarmSearch* searcher_{nullptr};  // non-owning, cannot be changed

  ThreadPool() = delete;
  ThreadPool(const SwarmSearch* searcher, size_t num_threads_per_team, size_t num_teams);
  ~ThreadPool();

  // worker function signature for pthread entry points
  using worker_fn_t = void* (*)(void*);
  void search(const std::vector<const data_t*>& queries, worker_fn_t worker_fn,
              std::vector<std::vector<pair_t>>& results, std::vector<double>& latencies);

  // the threads, and their context
  size_t num_threads_{0};
  size_t num_threads_per_team_{0};
  size_t num_teams_{0};
  std::vector<pthread_t> threads_{};
  std::vector<std::unique_ptr<ThreadContext>> thread_info_{};

  // Each entry is allocated and first-touched by that team's pinned leader.
  std::vector<std::unique_ptr<TeamContext>> team_info_{};

  // query data
  uint num_queries_{0};
  std::unique_ptr<std::atomic<uint>> query_counter_{};
  const std::vector<const data_t*>* queries_{};
  std::vector<std::vector<pair_t>>* results_{};
  std::vector<double>* latencies_{};

};  // struct ThreadPool


// MARK: PARAMS
/**
 * @brief Set search-time parameters for swarm search
 * 
*/
struct SwarmSearchParams {

  /* full graph params */
  size_t k {1};
  size_t beam_width {4};
  size_t max_beam_width {4};
  size_t max_steps {10000};
  size_t max_neighbors {0};
  size_t max_tally {0}; 

  /* initial beam params */
  size_t k_top {1};

}; // struct SwarmSearchParams



// MARK: SWARM SEARCH
/// SwarmSearch
class SwarmSearch {
 public:
  SwarmSearch() = delete;  // needs to have a dataset/graph defined
  SwarmSearch(const Dataset* dataset, const Graph* graph);
  ~SwarmSearch();

  // multithreading
  void spawn_threads(size_t num_workers_per_team, size_t num_teams);
  void kill_threads();
  void spawn_beam_threads(size_t num_teams);
  void kill_beam_threads();

  // search functions
  void search_beam(const std::vector<const data_t*>& queries, std::vector<std::vector<pair_t>>& results,
              std::vector<double>& latencies);
  void search(const std::vector<const data_t*>& queries, std::vector<std::vector<pair_t>>& results,
              std::vector<double>& latencies);

  // PRIVATE --> INTERNAL SEARCH FUNCS

  /* init the beam with the given start nodes */
  template <DistanceType Metric>
  void beam_init_beam_(const data_t* query, const std::vector<index_t>& start_nodes,
                       SearchBeam& beam, TagArray& visited_list,
                       size_t& local_distances, size_t& local_hops) const;
  template <DistanceType Metric>
  void swarm_init_beam_(const data_t* query, const std::vector<index_t>& start_nodes,
                        SearchBeam& beam) const;
  bool check_termination_(size_t beam_position) const;
  bool check_termination_(size_t beam_position, std::atomic<int>& tally, bool& flag_tallied) const;

  /* graph traversal */
  template <DistanceType Metric>
  void internal_beam_search(const data_t* query, SearchBeam& beam, TagArray& visited_list,
                            size_t& local_distances, size_t& local_hops) const;
  template <DistanceType Metric>
  void swarm_search_visited_(const data_t* query, SearchBeam& beam, ThreadContext& ctx) const;


  SwarmSearchParams SP_;
  inline void set_search_params(SwarmSearchParams& params) { 
    SP_ = params; 
  }
  inline const SwarmSearchParams& get_search_params() const { 
    return SP_;
  }

  // getters
  inline size_t get_dataset_size() const { return dataset_size_; }
  inline void set_start_nodes(size_t id, const std::vector<index_t>& nodes) {
    if (id >= MAX_CORES) throw std::runtime_error("invalid id for setting start nodes");
    start_nodes_[id] = nodes;
    return;
  }
  inline const std::vector<index_t>* get_start_nodes(size_t id) const { return &start_nodes_[id]; }

  // metrics
  mutable std::atomic<size_t> metrics_hops_{0};
  mutable std::atomic<size_t> metrics_distance_computations_{0};

 private:
  // dataset
  const Dataset* dataset_{nullptr};  // non-owning view, cannot change dataset
  const size_t dataset_size_{0};

  template <DistanceType Metric>
  inline float compute_distance_(const data_t* query, index_t index) const {
    return dataset_->compute_distance<Metric>(query, index);
  }

  template <DistanceType Metric>
  void search_beam_impl_(const std::vector<const data_t*>& queries,
                         std::vector<std::vector<pair_t>>& results,
                         std::vector<double>& latencies);

  /* graph */
  const Graph* graph_{nullptr};               // non-owning view, cannot change graph
  StartNodes* start_node_selector_{nullptr};  // owning view
  std::vector<std::vector<index_t>> start_nodes_{};
  inline const index_t* get_neighbors_(index_t index, index_t& num_neighbors) const {
    assert(index < dataset_size_);
    return graph_->get_neighbors(index, num_neighbors);
  }

  // threads
  ThreadPool* thread_pool_{nullptr};

  // OpenMP beam search state, independent of the swarm pthread pool.
  size_t num_beam_teams_{0};
  std::vector<std::unique_ptr<TagArray>> beam_visited_lists_{};
  std::vector<std::unique_ptr<SearchBeam>> beam_search_queues_{};

};  // class SwarmSearch


/* declaring the main thread functions for pthread */
template <DistanceType Metric>
void* thread_main(void* arg);

};  // namespace swarm
