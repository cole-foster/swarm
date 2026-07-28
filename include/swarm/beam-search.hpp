///@file beam-search.hpp
///@author Cole Foster (cole_foster@brown.edu)
///@brief
///@version 0.1
///@date 2025-10-24
///
///@copyright Copyright (c) 2025
///
///

#include <swarm/common.hpp>
#include <swarm/dataset.hpp>
#include <swarm/graph.hpp>
#include <swarm/list.hpp>
#include <swarm/queue.hpp>
#include <swarm/start-nodes.hpp>

#include <atomic>
#include <pthread.h>
#include <queue>

namespace swarm {

// declare the three classes for references
struct BeamSearchContext;
struct BeamSearchThreadPool;
class BeamSearch;

struct BeamSearchStats {
  size_t distance_computations{0};
  size_t explored_nodes{0};
  size_t visited_attempts{0};
  size_t visited_nodes{0};
  uint64_t query_ns{0};
  uint64_t distance_ns{0};
  uint64_t visited_list_ns{0};
  uint64_t beam_ns{0};
};

// MARK: Context
// Per-thread struct to hold data, persistent across searches
struct BeamSearchContext {
  const BeamSearch* searcher_{nullptr};
  BeamSearchThreadPool* thread_pool_{nullptr};
  TagArray* visited_list_{nullptr};

  BeamSearchContext() = delete;
  BeamSearchContext(const BeamSearch* searcher, BeamSearchThreadPool* thread_pool);

  // Delete to prevent copying the list, but the constructors need to be moveable (for vector .reserve())
  BeamSearchContext(const BeamSearchContext&) = delete;
  BeamSearchContext& operator=(const BeamSearchContext&) = delete;
  BeamSearchContext(BeamSearchContext&& other) noexcept
      : searcher_(other.searcher_), thread_pool_(other.thread_pool_), visited_list_(other.visited_list_) {
    other.searcher_ = nullptr;
    other.thread_pool_ = nullptr;
    other.visited_list_ = nullptr;
  }
  BeamSearchContext& operator=(BeamSearchContext&& other) noexcept {
    if (this != &other) {
      if (visited_list_) delete visited_list_;
      searcher_ = other.searcher_;
      thread_pool_ = other.thread_pool_;
      visited_list_ = other.visited_list_;
      other.searcher_ = nullptr;
      other.thread_pool_ = nullptr;
      other.visited_list_ = nullptr;
    }
    return *this;
  }
  ~BeamSearchContext() {
    if (visited_list_) delete visited_list_;
  }
};


// MARK: Pool
// Thread pool, each thread can handle a beam search for a query (in parallel)
struct BeamSearchThreadPool {
  const BeamSearch* searcher_{nullptr};  // non-owning, cannot be changed

  BeamSearchThreadPool() = delete;
  BeamSearchThreadPool(const BeamSearch* searcher, size_t num_threads);
  ~BeamSearchThreadPool();
  void renew();

  // worker function signature for pthread entry points
  using worker_fn_t = void* (*)(void*);
  void search(const std::vector<const data_t*>& queries, worker_fn_t worker_fn,
              std::vector<std::vector<pair_t>>& results, std::vector<double>& latencies);

  // the threads, and their context
  size_t num_threads_{0};
  std::vector<pthread_t> threads_{};
  std::vector<BeamSearchContext> thread_info_{};

  // data, to be accessed by threads
  uint num_queries_{0};
  std::atomic<uint> query_counter_{0};
  const std::vector<const data_t*>* queries_{};
  std::vector<std::vector<pair_t>>* results_{};
  std::vector<double>* latencies_{};
};  // struct BeamSearchThreadPool


// MARK: Beam Search
/// BeamSearch
class BeamSearch {
 public:
  BeamSearch() = delete;  // needs to have a dataset/graph defined
  BeamSearch(const Dataset* dataset, const Graph* graph);
  ~BeamSearch();

  // set search-time parameters
  void set_params(size_t k, size_t beam_width, size_t max_steps = 10000,
                  size_t max_neighbors = 0, size_t max_beam_width = 0);

  // search functions
  void search(const data_t* query, std::vector<pair_t>& results, double& latency);
  void search_sequential(const std::vector<const data_t*>& queries, std::vector<std::vector<pair_t>>& results, std::vector<double>& latencies);
  void search(const std::vector<const data_t*>& queries, std::vector<std::vector<pair_t>>& results, std::vector<double>& latencies);

  // multithreading
  void spawn_threads(size_t num_threads);
  void kill_threads();

  void enable_profiling(bool enabled = true) { profiling_enabled_ = enabled; }
  bool profiling_enabled() const { return profiling_enabled_; }

  // beam search function
  Beam beam_search_(const data_t* query, TagArray& visited_list,
                    BeamSearchStats* stats = nullptr) const;

  // access
  size_t get_dataset_size() const { return dataset_size_; }
  size_t get_k() const { return k_; }
  const std::vector<BeamSearchStats>& get_query_stats() const { return query_stats_; }
  void set_query_stats(size_t query_id, const BeamSearchStats& stats) const {
    query_stats_.at(query_id) = stats;
  }
  void reset_query_stats(size_t num_queries) const {
    query_stats_.clear();
    query_stats_.resize(num_queries);
  }

 private:
  // compute distances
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

  inline const index_t* get_neighbors_(index_t index, index_t& num_neighbors) const {
    return graph_->get_neighbors(index, num_neighbors);
  }

  // dataset
  const Dataset* dataset_{nullptr};  // non-owning view, cannot change dataset
  const size_t dataset_size_{0};

  // graph
  const Graph* graph_{nullptr};  // non-owning view, cannot change graph
  StartNodes* start_node_selector_{nullptr};  // owning view
  std::vector<index_t> start_nodes_{};

  // search time params
  size_t k_{1};
  size_t beam_width_{1};
  size_t max_beam_width_{1};
  size_t max_steps_{1000};
  size_t max_neighbors_{0};
  TagArray* visited_list_{nullptr};
  mutable std::vector<BeamSearchStats> query_stats_{};
  bool profiling_enabled_{false};

  // threads
  size_t num_threads_ = 1;
  BeamSearchThreadPool* thread_pool_{nullptr};

};  // class BeamSearch


// declaring the thread function
void* beam_thread_main(void* arg);

};  // namespace swarm
