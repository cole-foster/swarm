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

#include "common.hpp"
#include "dataset.hpp"
#include "graph.hpp"
#include "list.hpp"

namespace swarm {

// declare the three classes for references
struct SwarmSearchContext;
struct SwarmSearchThreadPool;
class SwarmSearch;

// MARK: CONTEXT
// Per-thread struct to hold data, persistent across searches
struct SwarmSearchContext {
  const SwarmSearch* searcher_{nullptr};         // non-owning
  SwarmSearchThreadPool* thread_pool_{nullptr};  // non-owning

  // per-thread variables
  size_t thread_id_{0};
  size_t team_id_{0};
  TagArray* visited_list_{nullptr};  // owning

  // shared team variables
  TagArrayShared* shared_list_{nullptr};  // non-owning
  pthread_mutex_t* mutex_{nullptr};
  pthread_barrier_t* barrier_{nullptr};
  std::atomic<uint>* query_id_{nullptr};
  std::priority_queue<pair_t>* queue_{nullptr};

  SwarmSearchContext(const SwarmSearch* searcher, SwarmSearchThreadPool* thread_pool, size_t thread_id, size_t team_id,
                     TagArrayShared* shared_list, pthread_mutex_t* mutex, pthread_barrier_t* barrier,
                     std::atomic<uint>* query_id, std::priority_queue<pair_t>* queue);

  // Delete to prevent copying the visited list, but the constructors need to be moveable, for vector reserve()
  SwarmSearchContext(const SwarmSearchContext&) = delete;
  SwarmSearchContext& operator=(const SwarmSearchContext&) = delete;
  SwarmSearchContext(SwarmSearchContext&& other) noexcept
      : searcher_(other.searcher_),
        thread_pool_(other.thread_pool_),
        thread_id_(other.thread_id_),
        team_id_(other.team_id_),
        visited_list_(other.visited_list_),
        shared_list_(other.shared_list_),
        mutex_(other.mutex_),
        barrier_(other.barrier_) {
    other.searcher_ = nullptr;
    other.thread_pool_ = nullptr;
    other.thread_id_ = 0;
    other.team_id_ = 0;
    other.visited_list_ = nullptr;
    other.shared_list_ = nullptr;
    other.mutex_ = nullptr;
    other.barrier_ = nullptr;
  }
  SwarmSearchContext& operator=(SwarmSearchContext&& other) noexcept {
    if (this != &other) {
      if (visited_list_) delete visited_list_;
      searcher_ = other.searcher_;
      thread_pool_ = other.thread_pool_;
      thread_id_ = other.thread_id_;
      team_id_ = other.team_id_;
      visited_list_ = other.visited_list_;
      shared_list_ = other.shared_list_;
      mutex_ = other.mutex_;
      barrier_ = other.barrier_;
      other.searcher_ = nullptr;
      other.thread_pool_ = nullptr;
      other.thread_id_ = 0;
      other.team_id_ = 0;
      other.visited_list_ = nullptr;
      other.shared_list_ = nullptr;
      other.mutex_ = nullptr;
      other.barrier_ = nullptr;
    }
    return *this;
  }
  ~SwarmSearchContext() {
    if (visited_list_) delete visited_list_;
  }
};  // struct SwarmSearchContext

// MARK: POOL
// Thread pool, each thread can handle a beam search for a query (in parallel)
struct SwarmSearchThreadPool {
  const SwarmSearch* searcher_{nullptr};  // non-owning, cannot be changed

  SwarmSearchThreadPool() = delete;
  SwarmSearchThreadPool(const SwarmSearch* searcher, size_t num_threads_per_team, size_t num_teams);
  ~SwarmSearchThreadPool();
  void renew();

  // worker function signature for pthread entry points
  using worker_fn_t = void* (*)(void*);
  void search(const std::vector<const data_t*>& queries, worker_fn_t worker_fn,
              std::vector<std::vector<pair_t>>& results);

  // the threads, and their context
  size_t num_threads_{0};
  size_t num_threads_per_team_{0};
  size_t num_teams_{0};
  std::vector<pthread_t> threads_{};
  std::vector<SwarmSearchContext> thread_info_{};

  // the team variables
  std::vector<pthread_mutex_t> team_mutex_{};
  std::vector<pthread_barrier_t> team_barrier_{};
  std::vector<TagArrayShared*> team_list_{};
  std::atomic<uint> team_query_id_[MAX_CORES]; 
  std::vector<std::priority_queue<pair_t>> team_queue_{};

  // query data
  uint num_queries_{0};
  std::atomic<uint> query_counter_{0};
  const std::vector<const data_t*>* queries_{};
  std::vector<std::vector<pair_t>>* results_{};
  std::vector<float>* latencies_{};

};  // struct SwarmSearchThreadPool

// MARK: SWARM SEARCH
/// SwarmSearch
/// NOTE: Only one instance may exist at a time (bad setup, .cpp static variables)
class SwarmSearch {
 public:
  SwarmSearch() = delete;  // needs to have a dataset/graph defined
  SwarmSearch(const Dataset* dataset, const Graph* graph);
  ~SwarmSearch();

  // set search-time parameters
  void set_params(size_t k, size_t beam_width, size_t max_steps = 10000);

  // search functions
  void search_independent(const std::vector<const data_t*>& queries,
                          std::vector<std::vector<pair_t>>& results);  // latencies
  // void search_explored(const std::vector<const data_t*>& queries, std::vector<std::vector<pair_t>>& results);
  // void search_beam(const std::vector<const data_t*>& queries, std::vector<std::vector<pair_t>>& results);
  // void search_visited(const std::vector<const data_t*>& queries, std::vector<std::vector<pair_t>>& results);

  // multithreading
  void spawn_threads(size_t num_workers_per_team, size_t num_teams);
  void kill_threads();

  // beam search function (done per worker)
  std::priority_queue<pair_t> beam_search_independent_(const data_t* query, const std::vector<index_t>& start_nodes, TagArray& visited_list) const;
  // std::priority_queue<pair_t> beam_search_list_explored_(const data_t* query, TagArray& visited_list,
  //                                                        TagArrayShared& list_shared) const;
  // std::priority_queue<pair_t> beam_search_list_beam_(const data_t* query, TagArray& visited_list,
  //                                                    TagArrayShared& list_shared) const;
  // std::priority_queue<pair_t> beam_search_list_visited_(const data_t* query, TagArrayShared& list_shared) const;

  // getters
  size_t get_dataset_size() const { return dataset_size_; }
  size_t get_k() const { return k_; }
  const std::vector<index_t>* get_start_nodes(size_t id) const { return &start_nodes_[id]; }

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

  // graph
  const Graph* graph_{nullptr};  // non-owning view, cannot change graph

  inline index_t* get_neighbors_(index_t index, index_t& num_neighbors) const {
    return graph_->get_neighbors(index, num_neighbors);
  }

  // search time params
  size_t k_{1};
  size_t beam_width_{1};
  size_t max_steps_{1000};
  std::vector<std::vector<index_t>> start_nodes_{};

  // threads
  size_t num_threads_per_team_{0};
  size_t num_teams_{0};
  size_t num_threads_ = 1;
  SwarmSearchThreadPool* thread_pool_{nullptr};

};  // class SwarmSearch

// declaring the thread function
void* thread_main_independent(void* arg);
// void* thread_main_explored(void* arg);
// void* thread_main_beam(void* arg);
// void* thread_main_visited(void* arg);

};  // namespace swarm