///@file beam-search.cpp
///@author Cole Foster (cole_foster@brown.edu)
///@brief
///@version 0.1
///@date 2025-10-24
///
///@copyright Copyright (c) 2025
///
///
#include "beam-search.hpp"

#include <pthread.h>

#include <atomic>
#include <cerrno>
#include <cstdio>
#include <ctime>

namespace swarm {

BeamSearch::BeamSearch(const Dataset* dataset, const Graph* graph)
    : dataset_(dataset), dataset_size_(dataset->get_dataset_size()), graph_(graph) {
  // set several random start nodes equal to the degree
  srand(4);
  size_t graph_degree = graph_->get_degree();
  start_nodes_.resize(graph_degree);
  for (size_t i = 0; i < graph_degree; i++) {
    start_nodes_[i] = rand() % dataset_size_;
  }

  // initialize the visited list
  visited_list_ = new TagArray(dataset_size_);
}

BeamSearch::~BeamSearch() {
  if (visited_list_) delete visited_list_;
  kill_threads();
}

void BeamSearch::set_params(size_t k, size_t beam_width, size_t max_steps = 10000) {
  k_ = k;
  beam_width_ = beam_width;
  if (beam_width_ < k_) beam_width_ = k;
  max_steps_ = max_steps;

  // renew the visited list to avoid reset during query-time
  if (visited_list_) 
    visited_list_->renew();
  for (size_t i = 0; i < thread_info_.size(); i++) {
    thread_info_[i].visited_list->renew();
  }
}

// convert queue to vec, reversing order
void queue_to_vec(std::priority_queue<pair_t>& queue, std::vector<pair_t>& vec) {
  int sz = (int)queue.size();
  vec.resize(sz);
  int it = sz - 1;
  while (!queue.empty()) {
    vec[it] = queue.top();
    queue.pop();
    it--;
  }
}

// MARK: SEARCH
// process a single query
void BeamSearch::search(const data_t* query, std::vector<pair_t>& results) {
  std::priority_queue<pair_t> candidates = beam_search_(query, *visited_list_);
  queue_to_vec(candidates, results);
  return;
}

// process a batch of queries
void BeamSearch::search_sequential(const std::vector<const data_t*>& queries,
                                   std::vector<std::vector<pair_t>>& results) {
  size_t num_queries = queries.size();
  results.resize(num_queries);
  for (size_t q = 0; q < num_queries; q++) {
    BeamSearch::search(queries[q], results[q]);
  }
}

// beam search
std::priority_queue<pair_t> BeamSearch::beam_search_(const data_t* query_ptr, TagArray& visited_list) {
  visited_list.reset();
  std::priority_queue<pair_t> top_candidates;  // top b points found (largest first)
  std::priority_queue<pair_t> candidate_set;   // all other nodes (smallest first)

  // First examine the start nodes
  for (const index_t& start_node : start_nodes_) {
    float dist = compute_distance_(query_ptr, start_node);
    visited_list.insert(start_node);

    if (top_candidates.size() < beam_width_ || dist <= top_candidates.top().first) {
      candidate_set.emplace(-dist, start_node);
      top_candidates.emplace(dist, start_node);
      if (top_candidates.size() > beam_width_) top_candidates.pop();
    }
  }

  //> Perform the beam search loop
  size_t num_steps = 1;  // counting the start nodes as a step :)
  while (!candidate_set.empty()) {
    index_t current_node = candidate_set.top().second;
    float current_dist = -candidate_set.top().first;
    candidate_set.pop();

    // stop if we have explored all points in our beam
    if ((current_dist > top_candidates.top().first) && (top_candidates.size() >= beam_width_)) break;

    // stop if we exceed the max number of steps
    if (num_steps++ > max_steps_) break;

    // iterate through the neighbors
    index_t num_neighbors;
    index_t* neighbors = get_neighbors_(current_node, num_neighbors);
    for (size_t i = 0; i < num_neighbors; i++) {
      index_t neighbor_node = neighbors[i];

      // skip if already visited
      if (!visited_list.insert(neighbor_node)) continue;

      // compute distance
      float neighbor_dist = compute_distance_(query_ptr, neighbor_node);

      // update beam
      if (top_candidates.size() < beam_width_ || neighbor_dist <= top_candidates.top().first) {
        candidate_set.emplace(-neighbor_dist, neighbor_node);
        top_candidates.emplace(neighbor_dist, neighbor_node);
        if (top_candidates.size() > beam_width_) top_candidates.pop();
      }
    }
  }

  while (top_candidates.size() > k_) top_candidates.pop();
  return top_candidates;
}

// MARK: THREADS

// holds the data/info for each thread, consistent across searches
struct BeamSearchContext {
  TagArray* visited_list{nullptr};
  BeamSearchContext() {};
  BeamSearchContext(size_t dataset_size) { visited_list = new TagArray(dataset_size); }

  // Delete to prevent copying the list, but the constructors need to be moveable (for reserve)
  // Shoutout GPT-5
  BeamSearchContext(const BeamSearchContext&) = delete;
  BeamSearchContext& operator=(const BeamSearchContext&) = delete;
  BeamSearchContext(BeamSearchContext&& other) noexcept : visited_list(other.visited_list) {
    other.visited_list = nullptr;
  }
  BeamSearchContext& operator=(BeamSearchContext&& other) noexcept {
    if (this != &other) {
      if (visited_list) delete visited_list;
      visited_list = other.visited_list;
      other.visited_list = nullptr;
    }
    return *this;
  }
  ~BeamSearchContext() {
    if (visited_list) delete visited_list;
  }
};

// unnamed namespace -> global variables but restricted to this cpp file, for access by threads
// using underscores to differentiate, maybe not good practice
namespace {
std::vector<pthread_t> threads_{};
std::vector<BeamSearchContext> thread_info_{};

// consistent across the batches
BeamSearch* searcher_{nullptr};
uint num_queries_{0};
std::atomic<uint> query_counter_{0};
const std::vector<const data_t*>* queries_{};
std::vector<std::vector<pair_t>>* results_{};
}  // namespace

// main fn the threads continuously run
void* thread_main(void* arg) {
  BeamSearchContext& ctx = *reinterpret_cast<BeamSearchContext*>(arg);

  // search over the queries
  uint q = query_counter_.fetch_add(1);
  while (q < num_queries_) {
    auto candidates = searcher_->beam_search_((*queries_)[q], *ctx.visited_list);
    queue_to_vec(candidates, (*results_)[q]);
    q = query_counter_.fetch_add(1);
  }

  return nullptr;
}

void BeamSearch::search(const std::vector<const data_t*>& queries, std::vector<std::vector<pair_t>>& results) {
  if (thread_info_.empty()) {
    printf("No threads initialized, running sequential searches\n");
    search_sequential(queries, results);
    return;
  }

  // initialize structures
  num_queries_ = queries.size();
  queries_ = &queries;
  query_counter_.store(0);
  results.resize(num_queries_);
  results_ = &results;

  // launching the threads
  cpu_set_t cpu_set;
  CPU_ZERO(&cpu_set);
  CPU_SET(0, &cpu_set);
  threads_.resize(num_threads_);
  for (size_t tid = 0; tid < num_threads_; tid++) {
    if (pthread_create(&threads_[tid], NULL, &thread_main, &thread_info_[tid]) != 0)
      throw std::runtime_error("issue creating p_thread #" + std::to_string(tid));
    // size_t cid = tid;
    size_t cid = (tid % 2) * (MAX_CORES / 2) + (tid / 2);  // distribute threads among the numa nodes
    CPU_ZERO(&cpu_set);
    CPU_SET(cid, &cpu_set);
    if (pthread_setaffinity_np(threads_[tid], sizeof(cpu_set_t), &cpu_set) != 0)
      throw std::runtime_error("issue pinning p_thread #" + std::to_string(tid) + "to core #" + std::to_string(cid));
  }

  // done: when the threads join
  for (size_t tid = 0; tid < num_threads_; tid++) {
    pthread_join(threads_[tid], NULL);
  }

  return;
}

// spawn a set of threads, initializing for search
void BeamSearch::spawn_threads(size_t num_threads) {
  if (num_threads > MAX_CORES) {
    printf("Only running up to %u threads, sorry\n", MAX_CORES);
    num_threads = MAX_CORES;
  }
  num_threads_ = num_threads;

  // setting the static vars for threads to access
  searcher_ = (this);

  // creating the search context for each thread (visited list, etc.)
  thread_info_.clear();
  thread_info_.reserve(num_threads_);
  for (size_t tid = 0; tid < num_threads_; tid++) {
    thread_info_.emplace_back(dataset_size_);
  }
  threads_.resize(num_threads_);

  return;
}

// kill the threads and all objects
void BeamSearch::kill_threads() {
  if (threads_.empty() && thread_info_.empty()) return;
  threads_.clear();
  thread_info_.clear();
  searcher_ = nullptr;
}

};  // namespace swarm