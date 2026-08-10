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
#include <queue>
#include <swarm/common.hpp>
#include <swarm/dataset.hpp>
#include <swarm/graph.hpp>
#include <swarm/list.hpp>
#include <swarm/queue.hpp>
#include <swarm/start-nodes.hpp>

namespace swarm {

// declare the three classes for references
struct ThreadContext;
struct ThreadPool;
class SwarmSearch;

// MARK: PROFILING
// One record is produced for every participating worker and query when detailed
// profiling is enabled. Time fields are wall-clock nanoseconds measured by that
// worker. Phase fields (init/search) overlap the mutually exclusive cost fields.
struct ThreadProfile {
  bool valid{false};
  size_t query_id{0};
  size_t team_id{0};
  size_t thread_id{0};
  size_t worker_id{0};

  size_t distance_computations{0};
  size_t explored_nodes{0};
  size_t visited_attempts{0};
  size_t visited_nodes{0};
  size_t merge_candidates{0};

  uint64_t query_ns{0};
  uint64_t init_ns{0};
  uint64_t search_ns{0};
  uint64_t distance_ns{0};
  uint64_t visited_list_ns{0};
  uint64_t beam_ns{0};
  uint64_t atomic_ns{0};
  uint64_t merge_wait_ns{0};
  uint64_t merge_ns{0};
  uint64_t barrier_ns{0};
};

// MARK: CONTEXT
// Per-thread struct to hold data, persistent across searches
struct ThreadContext {
  const SwarmSearch* searcher_{nullptr};         // non-owning
  ThreadPool* thread_pool_{nullptr};  // non-owning
  // per-thread variables
  size_t thread_id_{0};
  size_t team_id_{0};
  size_t num_threads_per_team_{1};
  TagArray* visited_list_{nullptr};  // owning

  ThreadContext(const SwarmSearch* searcher, ThreadPool* thread_pool, size_t thread_id, size_t team_id);

  // Delete to prevent copying the visited list, but the constructors need to be moveable, for vector reserve()
  ThreadContext(const ThreadContext&) = delete;
  ThreadContext& operator=(const ThreadContext&) = delete;
  ThreadContext(ThreadContext&& other) noexcept
      : searcher_(other.searcher_),
        thread_pool_(other.thread_pool_),
        thread_id_(other.thread_id_),
        team_id_(other.team_id_),
        visited_list_(other.visited_list_) {
    other.searcher_ = nullptr;
    other.thread_pool_ = nullptr;
    other.thread_id_ = 0;
    other.team_id_ = 0;
    other.visited_list_ = nullptr;
  }
  ThreadContext& operator=(ThreadContext&& other) noexcept {
    if (this != &other) {
      if (visited_list_) delete visited_list_;
      searcher_ = other.searcher_;
      thread_pool_ = other.thread_pool_;
      thread_id_ = other.thread_id_;
      team_id_ = other.team_id_;
      visited_list_ = other.visited_list_;
      other.searcher_ = nullptr;
      other.thread_pool_ = nullptr;
      other.thread_id_ = 0;
      other.team_id_ = 0;
      other.visited_list_ = nullptr;
    }
    return *this;
  }
  ~ThreadContext() {
    if (visited_list_) delete visited_list_;
  }

  // some stats
#ifdef _RECORD_THREAD_STATS
  std::vector<size_t> thread_hops;
  std::vector<size_t> thread_distances;
  std::vector<std::chrono::time_point<std::chrono::steady_clock>> thread_time_start;
  std::vector<std::chrono::time_point<std::chrono::steady_clock>> thread_time_init;
  std::vector<std::chrono::time_point<std::chrono::steady_clock>> thread_time_search;
  std::vector<std::chrono::time_point<std::chrono::steady_clock>> thread_time_update;
  std::vector<std::chrono::time_point<std::chrono::steady_clock>> thread_time_barrier;
  std::vector<std::chrono::time_point<std::chrono::steady_clock>> thread_time_finish;
#endif

};  // struct ThreadContext

// MARK: POOL
// Thread pool, each thread can handle a beam search for a query (in parallel)
struct ThreadPool {
  const SwarmSearch* searcher_{nullptr};  // non-owning, cannot be changed

  ThreadPool() = delete;
  ThreadPool(const SwarmSearch* searcher, size_t num_threads_per_team, size_t num_teams);
  ~ThreadPool();
  void renew();

  // worker function signature for pthread entry points
  using worker_fn_t = void* (*)(void*);
  void search(const std::vector<const data_t*>& queries, worker_fn_t worker_fn,
              std::vector<std::vector<pair_t>>& results, std::vector<double>& latencies);

  // the threads, and their context
  size_t num_threads_{0};
  size_t num_threads_per_team_{0};
  size_t num_teams_{0};
  std::vector<pthread_t> threads_{};
  std::vector<ThreadContext> thread_info_{};

  // the team variables
  std::vector<pthread_mutex_t> team_mutex_{};
  std::vector<pthread_barrier_t> team_barrier_{};
  std::vector<TagArrayShared*> team_list_{};
  std::atomic<uint> team_query_id_[MAX_CORES];
  std::vector<Beam> team_beam_{};
  std::atomic<int> team_tally_[MAX_CORES];
  std::atomic<int> team_tally_top_[MAX_CORES];

  // query data
  uint num_queries_{0};
  std::atomic<uint> query_counter_{0};
  const std::vector<const data_t*>* queries_{};
  std::vector<std::vector<pair_t>>* results_{};
  std::vector<double>* latencies_{};

  // Dense layout while profiling: [query_id][thread_id within assigned team].
  std::vector<ThreadProfile> profile_records_{};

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

  /* top graph params */
  size_t num_threads_top {0};
  size_t k_top {1};
  size_t beam_width_top {1};
  size_t max_steps_top {10000};
  size_t max_neighbors_top {0};
  size_t max_tally_top {0}; 

  /* search variations */
  int type_starts {1};    // 0: no redistribution, 1: redistribute all nodes evenly, 2: dynamic redistribution
  int type_list {0};    // 0: visited list, 1: explored list, 2: independent
  int type_edges {0};     // 0: closest, 1: furthest, 2: random

  /* testing */
  bool search_bottom = true;     // if false, skip the search over graph (to test quality of start nodes )
  bool search_top = true;        // if false, skip the initial top search (to test search quality without it)

}; // struct SwarmSearchParams



// MARK: SWARM SEARCH
/// SwarmSearch
/// NOTE: Only one instance may exist at a time (bad setup, .cpp static variables)
class SwarmSearch {
 public:
  SwarmSearch() = delete;  // needs to have a dataset/graph defined
  SwarmSearch(const Dataset* dataset, const Graph* graph);
  ~SwarmSearch();

  // multithreading
  void spawn_threads();
  void spawn_threads(size_t num_workers_per_team, size_t num_teams);
  void kill_threads();

  inline void set_top_layer_graph(const Graph* graph_top) { 
    graph_top_ = graph_top; 
  }

  // external search functions
  void search(const std::vector<const data_t*>& queries, std::vector<std::vector<pair_t>>& results,
              std::vector<double>& latencies);
  void search_bruteforce(const std::vector<const data_t*>& queries,
                         std::vector<std::vector<pair_t>>& results,
                         std::vector<double>& latencies);
  void search_two_graphs(const std::vector<const data_t*>& queries, std::vector<std::vector<pair_t>>& results,
                         std::vector<double>& latencies);
  void search_two_stage(const std::vector<const data_t*>& queries, std::vector<std::vector<pair_t>>& results,
                        std::vector<double>& latencies);

  // Detailed profiling is opt-in because fine-grained clock reads perturb latency.
  inline void enable_profiling(bool enabled = true) { profiling_enabled_ = enabled; }
  inline bool profiling_enabled() const { return profiling_enabled_; }
  const std::vector<ThreadProfile>& get_thread_profiles() const;

  // PRIVATE --> INTERNAL SEARCH FUNCS

  /* init the beam with the given start nodes */
  Beam swarm_init_beam_(const data_t* query, const std::vector<index_t>& start_nodes,
                        ThreadProfile* profile = nullptr) const;
  bool check_termination_(size_t beam_position) const;
  bool check_termination_(size_t beam_position, std::atomic<int>& tally, bool& flag_tallied) const;
  bool check_termination_sparse_(size_t beam_position) const;
  bool check_termination_sparse_(size_t beam_position, std::atomic<int>& tally, bool& flag_tallied) const;
  bool check_termination_top_(size_t beam_position) const;

  /* bottom layer search functions, 0: visited, 1: beam, 2: explored, 3: independent */
  Beam swarm_search_visited_(const data_t* query, Beam& beam, ThreadContext& ctx,
                             ThreadProfile* profile = nullptr) const;
  // Beam swarm_search_visited_(const data_t* query, Beam& beam, TagArray& visited_list, TagArrayShared& shared_list, std::atomic<int>& tally) const;
  Beam swarm_search_visited_(const data_t* query, Beam& beam, TagArray& visited_list, TagArrayShared& shared_list) const;
  Beam swarm_search_explored_(const data_t* query, Beam& beam, TagArray& visited_list, TagArrayShared& shared_list) const;
  Beam swarm_search_independent_(const data_t* query, Beam& beam, TagArray& visited_list, TagArrayShared& shared_list) const;

  /* brute-force search over a contiguous range of the dataset */
  Beam swarm_search_bruteforce(const data_t* query, size_t start_id, size_t block_size,
                               ThreadProfile* profile = nullptr) const;

  /* swarm search over a sampled version of the graph */
  // Beam swarm_search_top_(const data_t* query, Beam& beam, TagArray& visited_list, TagArrayShared& shared_list,
  //                        std::atomic<int>& tally) const;
  Beam swarm_search_sparse_(const data_t* query, Beam& beam, ThreadContext& ctx) const;
  Beam swarm_search_sparse_(const data_t* query, Beam& beam, TagArray& visited_list, TagArrayShared& shared_list) const;
  Beam swarm_search_top_(const data_t* query, Beam& beam, TagArray& visited_list, TagArrayShared& shared_list) const;


  SwarmSearchParams SP_;
  inline void set_search_params(SwarmSearchParams& params) { 
    SP_ = params; 
  }
  inline const SwarmSearchParams& get_search_params() const { 
    return SP_;
  }


  // CHANGE TO AN OBJECT THAT YOU FILL OUT ALL THE PARAMS OF. LIKE CAGRA
  // void set_params(size_t k, size_t beam_width, size_t max_steps = 10000, size_t max_tally = 0);
  // void set_params_top(size_t k, size_t beam_width, size_t max_neighbors = 0, size_t max_steps = 10000);

  // search functions
  // void search_independent(const std::vector<const data_t*>& queries, std::vector<std::vector<pair_t>>& results,
  //                         std::vector<double>& latencies);
  // void search_explored(const std::vector<const data_t*>& queries, std::vector<std::vector<pair_t>>& results,
  //                      std::vector<double>& latencies);
  // void search_beam(const std::vector<const data_t*>& queries, std::vector<std::vector<pair_t>>& results,
  //                  std::vector<double>& latencies);
  // void search_visited(const std::vector<const data_t*>& queries, std::vector<std::vector<pair_t>>& results,
  //                     std::vector<double>& latencies);
  // void search_swarm(const std::vector<const data_t*>& queries, std::vector<std::vector<pair_t>>& results,
  //                   std::vector<double>& latencies);

  // hierarchical search
  // void search_oracle(const std::vector<const data_t*>& queries, std::vector<std::vector<pair_t>>& results,
  //                    std::vector<double>& latencies);
  // void search_hierarchy(const std::vector<const data_t*>& queries, std::vector<std::vector<pair_t>>& results,
  //                       std::vector<double>& latencies);
  // void search_hierarchy_multi(const std::vector<const data_t*>& queries, std::vector<std::vector<pair_t>>& results,
  //                             std::vector<double>& latencies);

  // beam search function (done per worker)
  // Beam beam_search_independent_(const data_t* query, const std::vector<index_t>& start_nodes, TagArray& visited_list,
  //                               std::atomic<uint>& tally) const;
  // Beam beam_search_explored_(const data_t* query, const std::vector<index_t>& start_nodes, TagArray& visited_list,
  //                            TagArrayShared& shared_list, std::atomic<uint>& tally) const;
  // Beam beam_search_beam_(const data_t* query, const std::vector<index_t>& start_nodes, TagArray& visited_list,
  //                        TagArrayShared& shared_list, std::atomic<uint>& tally) const;
  // Beam beam_search_visited_(const data_t* query, const std::vector<index_t>& start_nodes, TagArray& visited_list,
  //                           TagArrayShared& shared_list, std::atomic<uint>& tally, size_t query_id,
  //                           size_t worker_id) const;

  // Beam swarm_init_beam_(const data_t* query, const std::vector<index_t>& start_nodes,
  //                       TagArrayShared& shared_list) const;
  // Beam swarm_search_starts_(const data_t* query, const std::vector<index_t>& start_nodes,
  //                           TagArrayShared& shared_list) const;
  // Beam swarm_search_(const data_t* query, Beam& beam, TagArrayShared& shared_list, std::atomic<uint>& tally) const;

  /* oracle starts: given closest start node within a subset of the dataset */
  // Beam swarm_search_starts_exhaustive_(const data_t* query, const std::vector<index_t>& start_nodes) const;
  // Beam swarm_search_oracle_(const data_t* query, Beam& beam, TagArrayShared& shared_list,
  //                           std::atomic<uint>& tally) const;

  /* graph subset search: start nodes by searching over an initial graph over the dataset */
  // Beam beam_search_hierarchy_(const data_t* query, Beam& beam, TagArrayShared& shared_list,
  //                             std::atomic<uint>& tally) const;
  // Beam beam_search_hierarchy_top_(const data_t* query, const std::vector<index_t>& start_nodes,
  //                                 TagArrayShared& shared_list) const;

  // Beam beam_search_hierarchy_multi_(const data_t* query, Beam& start_beam, TagArrayShared& shared_list,
  //                                   std::atomic<uint>& tally) const;
  // Beam beam_search_hierarchy_multi_top_(const data_t* query, const std::vector<index_t>& start_nodes,
  //                                       TagArray& visited_list) const;

  // bool search_bottom_ = true;
  // bool search_top_ = true;
  // bool search_top_join_ = true;
  // int search_top_type = 0;  // 0: closest, 1: furthest, 2: random

  // size_t beam_width_top_{1};
  // size_t k_top_{1};
  // size_t max_steps_top_{1000};
  // size_t max_neighbors_top_{32};

  // search time params
  // size_t k_{1};
  // size_t beam_width_{1};
  // size_t max_beam_width_{100};
  // size_t max_steps_{1000};
  // size_t max_tally_{1};  // tied to the number of threads
  // size_t max_neighbors_{0};
  // inline size_t get_k() const { return k_; }
  // inline size_t get_k_top() const { return k_top_; }
  // inline bool has_top_layer_graph() const {
  //   if (graph_top_)
  //     return true;
  //   else
  //     return false;
  // }

  // getters
  inline size_t get_dataset_size() const { return dataset_size_; }
  inline void set_start_nodes(size_t id, const std::vector<index_t>& nodes) {
    if (id >= MAX_CORES) throw std::runtime_error("invalid id for setting start nodes");
    start_nodes_[id] = nodes;
    return;
  }
  // inline void set_start_nodes_top(size_t id, const std::vector<index_t>& nodes) {
  //   if (id >= MAX_CORES) throw std::runtime_error("invalid id for setting start nodes");
  //   start_nodes_top_[id] = nodes;
  //   return;
  // }
  inline std::vector<std::vector<index_t>> get_start_nodes() const { return start_nodes_; }
  inline const std::vector<index_t>* get_start_nodes(size_t id) const { return &start_nodes_[id]; }
  // inline std::vector<std::vector<index_t>> get_start_nodes_top() const { return start_nodes_top_; }
  // inline const std::vector<index_t>* get_start_nodes_top(size_t id) const { return &start_nodes_top_[id]; }

  // metrics
  mutable std::atomic<size_t> metrics_hops_{0};
  mutable std::atomic<size_t> metrics_distance_computations_{0};
  mutable std::atomic<size_t> metrics_hops_top_{0};
  mutable std::atomic<size_t> metrics_distance_computations_top_{0};
  mutable std::vector<std::vector<size_t>> metrics_per_query_hops_{};
  mutable std::vector<std::vector<size_t>> metrics_per_query_distances_{};
  bool metrics_per_query{false};
  inline void setup_per_query_dist(size_t num_queries, size_t num_workers) {
    metrics_per_query = true;
    metrics_per_query_hops_.clear();
    metrics_per_query_hops_.resize(num_queries, std::vector<size_t>(num_workers, 0));
    metrics_per_query_distances_.clear();
    metrics_per_query_distances_.resize(num_queries, std::vector<size_t>(num_workers, 0));
  }
  void remove_no_query() { metrics_per_query = false; }

  // metrics: per-thread stats
  void process_metrics(size_t print_queries = 0);

  // #ifdef _RECORD_REDUNDANCY
  mutable std::unordered_set<index_t> metrics_list_explored_{};
  mutable std::unordered_set<index_t> metrics_list_visited_{};
  mutable std::atomic<size_t> metrics_explored_unique_{0};
  mutable std::atomic<size_t> metrics_visited_unique_{0};
  inline void metrics_reset_rundandancy() const {
    metrics_list_explored_.clear();
    metrics_list_visited_.clear();
  }
  inline void metrics_update_rundundancy() const {
    metrics_explored_unique_ += metrics_list_explored_.size();
    metrics_visited_unique_ += metrics_list_visited_.size();
  }

 private:
  // dataset
  const Dataset* dataset_{nullptr};  // non-owning view, cannot change dataset
  const size_t dataset_size_{0};

  inline float compute_distance_(index_t index1, index_t index2) const {
    return dataset_->compute_distance(index1, index2);
  }
  inline float compute_distance_(index_t index1, const data_t* index2_ptr) const {
    return dataset_->compute_distance(index1, index2_ptr);
  }
  inline float compute_distance_(const data_t* index1_ptr, index_t index2) const {
    return dataset_->compute_distance(index1_ptr, index2);
  }
  inline float compute_distance_(const data_t* index1_ptr, const data_t* index2_ptr) const {
    return dataset_->compute_distance(index1_ptr, index2_ptr);
  }

  /* graph */
  const Graph* graph_{nullptr};               // non-owning view, cannot change graph
  StartNodes* start_node_selector_{nullptr};  // owning view
  std::vector<std::vector<index_t>> start_nodes_{};
  inline const index_t* get_neighbors_(index_t index, index_t& num_neighbors) const {
    assert(index < dataset_size_);
    return graph_->get_neighbors(index, num_neighbors);
  }

  /* top layer graph */
  const Graph* graph_top_{nullptr};  // non-owning view, cannot change graph
  inline const index_t* get_neighbors_top_(index_t index, index_t& num_neighbors) const {
    assert(graph_top_);
    assert(index < dataset_size_);
    const index_t* neighbors = graph_top_->get_neighbors(index, num_neighbors);
    return neighbors;
  }

  // threads
  size_t num_threads_per_team_{0};
  size_t num_teams_{0};
  size_t num_threads_ = 1;
  ThreadPool* thread_pool_{nullptr};
  bool profiling_enabled_{false};

};  // class SwarmSearch


/* declaring the main thread functions for pthread */
void* thread_main(void* arg);
void* thread_main_bruteforce(void* arg);
void* thread_main_two_stage(void* arg);
void* thread_main_two_graphs(void* arg);
// void* thread_main_explored(void* arg);
// void* thread_main_beam(void* arg);

// void* thread_main_independent(void* arg);
// void* thread_main_explored(void* arg);
// void* thread_main_beam(void* arg);
// void* thread_main_visited(void* arg);
// void* thread_main_oracle(void* arg);
// void* thread_main_hierarchy(void* arg);
// void* thread_main_hierarchy_multi(void* arg);
// void* thread_main_swarm(void* arg);

};  // namespace swarm
