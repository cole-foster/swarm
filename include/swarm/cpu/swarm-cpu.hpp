#pragma once
/**
 * @file swarm-cpu.hpp
 * @author Cole Foster (cole_foster@brown.edu)
 * @brief
 * @version 0.1
 * @date 2025-09-23
 *
 *
 *
 * @copyright Copyright (c) 2025
 *
 */
// #define _RECORD_METRICS

#include <omp.h>
#include <fstream>
#include <memory>
#include <queue>
#include <random>
#include <vector>

#include "distances.h"
#include "unique-priority-queue.h"
#include "visited-list-pool.h"
#include "visited-list-shared-pool.h"
typedef uint32_t uint;

namespace swarm {

class SwarmCPU {
 public:
  //================================ MARK: VARIABLES

  /* storage of the dataset and representations together */
  char* data_{nullptr};           // Storing data and graph together
  size_t dataset_size_{0};        // max size of dataset
  size_t max_neighbors_{64};      // total number of neighbors
  size_t size_element_links_{0};  // memory for the links in graph: (uint + max_neighbors_*uint)
  size_t size_element_data_{0};   // memory for each data vector: dimension * sizeof(DATA_T)
  size_t size_per_element_{0};    // total memory for each node: sizeElementLinks_ + sizePerElement_

  /* the distance metric */
  distances::SpaceInterface<float>* space_;
  DISTFUNC<float> dist_func_;
  void* dist_func_param_{nullptr};

  /* randomness */
  int random_seed_{0};
  std::default_random_engine level_generator_;

  /* the search parameters */
  size_t k_{1};
  size_t beam_width_{1};
  size_t max_iterations_{10000};
  std::vector<std::vector<uint>> starts_nodes_{};  // multiple sets of start nodes

  /* visited lists */
  std::unique_ptr<VisitedListPool> visited_list_pool_{nullptr};               // normal visited list
  std::unique_ptr<VisitedListSharedPool> visited_list_shared_pool_{nullptr};  // visited list, shared across threads

  /* metrics to keep track of */
  std::atomic<size_t> metrics_hops_{0};
  std::atomic<size_t> metrics_distance_computations_{0};
  std::atomic<size_t> metrics_unique_distances_{};
  std::atomic<size_t> metrics_unique_hops_{};

  //================================ MARK: CONSTRUCTOR
  SwarmCPU(distances::SpaceInterface<float>* space, size_t dataset_size, size_t max_neighbors) {
    space_ = space;
    dataset_size_ = dataset_size;
    max_neighbors_ = max_neighbors;

    // distance function [adopted from hnswlib]
    dist_func_ = space_->get_dist_func();
    dist_func_param_ = space_->get_dist_func_param();
    size_element_data_ = space_->get_data_size();

    // initialize data, storing graph + dataset together (from hnswlib)
    size_element_links_ = sizeof(uint) + max_neighbors_ * sizeof(uint);
    size_per_element_ = size_element_links_ + size_element_data_;
    data_ = (char*)malloc(dataset_size_ * size_per_element_);
    if (data_ == nullptr) throw std::runtime_error("Not enough memory");

    // visited list initialization for beam search
    visited_list_pool_ = std::unique_ptr<VisitedListPool>(new VisitedListPool(32, dataset_size_));
    visited_list_shared_pool_ = std::unique_ptr<VisitedListSharedPool>(new VisitedListSharedPool(32, dataset_size_));

    // define random start nodes
    srand(random_seed_);
    set_start_nodes(1024);
  }
  ~SwarmCPU() {
    if (data_ != nullptr) free(data_);
    data_ = nullptr;
  }

  //================================ MARK: DATA

  // pointer to the vector of the element
  char* get_data_by_index(uint index) const {
    return (data_ + index * size_per_element_ + size_element_links_);  // data is offset by the graph links
  }

  /* add each data point and initialize the bottom layer graph. Adding internal id, not a label */
  void add_point(const void* element_ptr, uint element) {
    if (element >= dataset_size_) throw std::runtime_error("Element ID exceeded dataset_size");
    memset(data_ + element * size_per_element_, 0, size_per_element_);
    memcpy(data_ + element * size_per_element_ + size_element_links_, element_ptr,
           size_element_data_);  // set the data
    return;
  }

  //--------------- MARK: DISTANCES

  float compute_distance(char* index1_ptr, char* index2_ptr) const {
    return dist_func_(index1_ptr, index2_ptr, dist_func_param_);
  }
  float compute_distance(char* index1_ptr, uint index2) const {
    return dist_func_(index1_ptr, get_data_by_index(index2), dist_func_param_);
  }
  float compute_distance(uint index1, char* index2_ptr) const {
    return dist_func_(get_data_by_index(index1), index2_ptr, dist_func_param_);
  }
  float compute_distance(uint index1, uint index2) const {
    return dist_func_(get_data_by_index(index1), get_data_by_index(index2), dist_func_param_);
  }

  //================================ MARK: NEIGHBORS

  // get the linked list of index for the top/bottom graph
  uint* get_linked_list(uint index) const { return (uint*)(data_ + index * size_per_element_); }

  // get number of neighbors in the linked list
  uint get_linked_list_count(uint* ptr) const { return *(ptr); }
  void set_linked_list_count(uint* ptr, uint count) const { *(ptr) = count; }

  /* set the neighbors of a node */
  void set_neighbors(uint index, const std::vector<uint>& neighbors) const {
    uint num_neighbors = (uint)neighbors.size();
    if (num_neighbors > max_neighbors_) num_neighbors = max_neighbors_;

    uint* index_data = get_linked_list(index);
    set_linked_list_count(index_data, num_neighbors);
    uint* index_neighbors = (uint*)(index_data + 1);
    for (uint i = 0; i < num_neighbors; i++) {
      index_neighbors[i] = neighbors[i];
    }
  }

  /* get the neighbors ptr */
  uint* get_neighbors(uint index, uint& num_neighbors) const {
    uint* index_data = get_linked_list(index);
    num_neighbors = get_linked_list_count(index_data);
    return (uint*)(index_data + 1);
  }

  /* get the number of neighbors */
  uint get_num_neighbors(uint index) const {
    uint* index_data = get_linked_list(index);
    return get_linked_list_count(index_data);
  }


  //================================ MARK: GRAPH I/O

  /**
   * @brief Save the index (graph only) to file
   *
   * @param filename
   */
  void save_graph(std::string filename) {
    printf("Saving index (graph only) to: %s\n", filename.c_str());
    std::ofstream outputFileStream(filename, std::ios::binary);
    if (!outputFileStream.is_open()) {
      printf("Open File Error\n");
      exit(0);
    }

    // output the dataset_size, max_neighbors, size_element_links
    outputFileStream.write((char*)&dataset_size_, sizeof(dataset_size_));
    outputFileStream.write((char*)&max_neighbors_, sizeof(max_neighbors_));
    outputFileStream.write((char*)&size_element_links_, sizeof(size_element_links_));

    // write the linked lists for each element to memory
    for (uint index = 0; index < dataset_size_; index++) {
      outputFileStream.write((char*)data_ + index * size_per_element_, size_element_links_);
    }
    outputFileStream.close();
    return;
  }

  /**
   * @brief Load the index (graph only) from file
   *
   * @param filename
   */
  void load_graph(std::string filename) {
    printf("Loading graph from: %s\n", filename.c_str());
    printf("Please make sure all elements were added before loading graph...\n");
    std::ifstream inputFileStream(filename, std::ios::binary);
    if (!inputFileStream.is_open()) {
      printf("Open File Error\n");
      exit(0);
    }

    // ensure match of attributes
    {
      size_t dataset_size;
      inputFileStream.read((char*)&dataset_size, sizeof(dataset_size));
      if (dataset_size != dataset_size_) throw std::runtime_error("dataset_size mismatch");

      size_t max_neighbors;
      inputFileStream.read((char*)&max_neighbors, sizeof(max_neighbors));
      if (max_neighbors != max_neighbors_) throw std::runtime_error("max_neighbors mismatch");

      size_t size_element_links;
      inputFileStream.read((char*)&size_element_links, sizeof(size_element_links));
      if (size_element_links != size_element_links_) throw std::runtime_error("size_element_links mismatch");
    }

    // read the linked lists for each element
    for (uint index = 0; index < dataset_size_; index++) {
      inputFileStream.read((char*)data_ + index * size_per_element_, size_element_links_);
    }

    inputFileStream.close();
    return;
  }

  /**
   * @brief Load the index (graph only) from a vector<vector>>
   *
   * @param filename
   */
  void load_graph(const std::vector<std::vector<uint>>& graph) {
    if (graph.size() != dataset_size_) throw std::runtime_error("graph size mismatch");
    for (uint index = 0; index < dataset_size_; index++) {
      set_neighbors(index, graph[index]);
    }
  }

  /**
   * @brief Print degree statistics on the graph
   *
   */
  void print_graph_stats() {
    printf("Graph Statistics:\n");
    printf(" * number of nodes: %u\n", dataset_size_);

    // bottom layer graph
    {
      uint min_degree = 1000000;
      uint max_degree = 0;
      uint num_edges = 0.0f;
      for (uint node = 0; node < (uint)dataset_size_; node++) {
        uint node_edges = get_num_neighbors(node);
        num_edges += node_edges;
        if (node_edges < min_degree) min_degree = node_edges;
        if (node_edges > max_degree) max_degree = node_edges;
      }
      double ave_degree = (double)num_edges / (double)dataset_size_;
      printf(" * degree stats [min/max/ave]: %u, %u, %.2f\n", min_degree, max_degree, ave_degree);
    }

    fflush(stdout);
    return;
  }

  //================================ MARK: START NODES

  /**
   * @brief Set the start nodes for the graph, many starts
   *
   * @param max_searches
   * @param num_starts
   */
  void set_start_nodes(uint max_searches = 1024, uint num_starts = 0) {
    if (num_starts == 0) num_starts = (uint)max_neighbors_ / 2;
    starts_nodes_.clear();
    starts_nodes_.resize(max_searches);
    for (uint p = 0; p < max_searches; p++) {
      starts_nodes_[p].resize(num_starts);
      for (uint n = 0; n < num_starts; n++) {
        starts_nodes_[p][n] = (uint)(rand() % dataset_size_);
      }
    }
  }

  //================================ MARK: SEARCH FUNC

  /**
   * @brief Set the parameters for the search
   *
   * @param k
   * @param beam_size
   * @param max_iterations
   */
  void set_search_params(uint k, uint beam_size, uint max_iterations = 10000) {
    k_ = k;
    beam_width_ = beam_size;
    max_iterations_ = max_iterations;
  }

  /**
   * @brief Beam search, given a set of start nodes
   *
   * @param query_ptr_v
   * @param startNodes
   * @return std::priority_queue<std::pair<float, uint>>
   */
  std::priority_queue<std::pair<float, uint>> internal_beam_search(const void* query_ptr_v,
                                                                   const std::vector<uint>& start_nodes) {
    char* query_ptr = (char*)(query_ptr_v);

#ifdef _RECORD_METRICS
    size_t temp_hops = 0;
    size_t temp_distances = 0;
#endif

    // initialize the visited list
    VisitedList* vl = visited_list_pool_->getFreeVisitedList();
    vl_type* visited_array = vl->mass;
    vl_type visited_array_tag = vl->curV;

    // initialize the candidates and the beam
    // beam: priority queue of the beam_width closest nodes found
    // candidate_set: members of the beam that have not yet been explored
    std::priority_queue<std::pair<float, uint>> beam;           // positive: pop furthest first
    std::priority_queue<std::pair<float, uint>> candidate_set;  // negative: pop closest first

    // explore the start nodes
    for (size_t i = 0; i < start_nodes.size(); i++) {
      uint start_node = start_nodes[i];
      float dist = compute_distance(query_ptr, start_node);
#ifdef _RECORD_METRICS

      temp_distances++;
#endif
      beam.emplace(dist, start_node);
      candidate_set.emplace(-dist, start_node);
      visited_array[start_node] = visited_array_tag;
    }
    while (beam.size() > beam_width_) beam.pop();
#ifdef _RECORD_METRICS
    temp_hops++;  // counting the start nodes as a hop
#endif

    // lower bound: distance to furthest node in beam
    float beam_lower_bound = beam.top().first;

    // perform the beam search loop
    uint num_iterations = 0;
    while (!candidate_set.empty()) {
      uint candidate_node = candidate_set.top().second;
      float candidate_distance = -candidate_set.top().first;

      // if we have explored all points in our beam, stop
      // if ((candidate_distance > lower_bound) &&
      // (top_candidates.size() >= beam_width_)) break;
      if (candidate_distance > beam_lower_bound) break;
      candidate_set.pop();

      // end if surpassing the max iterations
      if (num_iterations++ > max_iterations_) break;
#ifdef _RECORD_METRICS
      temp_hops++;
#endif

      // visit the neighbors of this candidate node
      uint num_neighbors;
      uint* neighbors = get_neighbors(candidate_node, num_neighbors);
      for (int i = 0; i < num_neighbors; i++) {
        uint neighbor_node = neighbors[i];

        // skip if already visisted
        if (visited_array[neighbor_node] == visited_array_tag) continue;
        visited_array[neighbor_node] = visited_array_tag;

        // compute distance
        float dist = compute_distance(query_ptr, neighbor_node);
#ifdef _RECORD_METRICS
        temp_distances++;
#endif

        // add to beam if closer than some point
        // in the beam, or beam not yet full
        if (beam.size() < beam_width_ || dist <= beam_lower_bound) {
          candidate_set.emplace(-dist, neighbor_node);

          // update the beam
          beam.emplace(dist, neighbor_node);
          if (beam.size() > beam_width_) beam.pop();
          beam_lower_bound = beam.top().first;
        }
      }
    }

#ifdef _RECORD_METRICS
    metrics_hops_ += temp_hops;
    metrics_distance_computations_ += temp_distances;
#endif

    visited_list_pool_->releaseVisitedList(vl);
    return beam;
  }

  /// @brief A single beam search given a shared visited list, for coordination across multiple
  /// searches
  /// @param query_ptr_v
  /// @param start_nodes
  /// @param vl_visited
  /// @return
  std::priority_queue<std::pair<float, uint>> internal_beam_search_shared_visted_list(
      const void* query_ptr_v, const std::vector<uint>& start_nodes, VisitedListShared* vl_visited) {
    char* query_ptr = (char*)(query_ptr_v);

#ifdef _RECORD_METRICS
    size_t temp_hops = 0;
    size_t temp_distances = 0;
#endif

    // the visited list shared across all searches (atomic operations)
    std::atomic<vl_type>* visited_array = vl_visited->mass;
    vl_type visited_array_tag = vl_visited->curV;

    // initialize the candidates and the beam
    // beam: priority queue of the beam_width closest nodes found
    // candidate_set: members of the beam that have not yet been explored
    std::priority_queue<std::pair<float, uint>> beam;           // positive: pop furthest first
    std::priority_queue<std::pair<float, uint>> candidate_set;  // negative: pop closest first

    // explore the start nodes
    for (size_t i = 0; i < start_nodes.size(); i++) {
      uint start_node = start_nodes[i];
      float dist = compute_distance(query_ptr, start_node);
#ifdef _RECORD_METRICS
      temp_distances++;
#endif
      beam.emplace(dist, start_node);
      candidate_set.emplace(-dist, start_node);

      // mark as visited (atomic operations)
      visited_array[start_node].store(visited_array_tag);
    }
    while (beam.size() > beam_width_) beam.pop();
#ifdef _RECORD_METRICS
    temp_hops++;  // counting the start nodes as a hop
#endif

    // lower bound: distance to furthest node in beam
    float beam_lower_bound = beam.top().first;

    // perform the beam search loop
    uint num_iterations = 0;
    while (!candidate_set.empty()) {
      uint candidate_node = candidate_set.top().second;
      float candidate_distance = -candidate_set.top().first;

      // if we have explored all points in our beam, stop
      // if ((candidate_distance > lower_bound) &&
      // (top_candidates.size() >= beam_width_)) break;
      if (candidate_distance > beam_lower_bound) break;
      candidate_set.pop();

      // end if surpassing the max iterations
      if (num_iterations++ > max_iterations_) break;
#ifdef _RECORD_METRICS
      temp_hops++;
#endif

      // visit the neighbors of this candidate node
      uint num_neighbors;
      uint* neighbors = get_neighbors(candidate_node, num_neighbors);
      for (int i = 0; i < num_neighbors; i++) {
        uint neighbor_node = neighbors[i];

        // skip if already visisted (atomic
        // operations)
        if (visited_array[neighbor_node].load() == visited_array_tag) continue;
        visited_array[neighbor_node].store(visited_array_tag);

        // compute distance
        float dist = compute_distance(query_ptr, neighbor_node);
#ifdef _RECORD_METRICS
        temp_distances++;
#endif

        // add to beam if closer than some point
        // in the beam, or beam not yet full
        if (beam.size() < beam_width_ || dist <= beam_lower_bound) {
          candidate_set.emplace(-dist, neighbor_node);

          // update the beam
          beam.emplace(dist, neighbor_node);
          if (beam.size() > beam_width_) beam.pop();
          beam_lower_bound = beam.top().first;
        }
      }
    }

#ifdef _RECORD_METRICS
    metrics_hops_ += temp_hops;
    metrics_distance_computations_ += temp_distances;
#endif
    return beam;
  }

  /// @brief A single beam search given a shared explored list, for coordination across multiple
  /// searches. Explored list ensures that the same nodes are not explored by the same searches
  /// @param query_ptr_v
  /// @param start_nodes
  /// @param vl_explored
  /// @return
  std::priority_queue<std::pair<float, uint>> internal_beam_search_shared_explored_list(
      const void* query_ptr_v, std::vector<uint> const& start_nodes, VisitedListShared* vl_explored) {
    char* query_ptr = (char*)(query_ptr_v);

#ifdef _RECORD_METRICS
    size_t temp_hops = 0;
    size_t temp_distances = 0;
#endif

    // exploration list, shared across all searches (atomic operations)
    std::atomic<vl_type>* explored_array = vl_explored->mass;
    vl_type explored_array_tag = vl_explored->curV;

    // initialize the visited list, for this search only
    VisitedList* vl_visited = visited_list_pool_->getFreeVisitedList();
    vl_type* visited_array = vl_visited->mass;
    vl_type visited_array_tag = vl_visited->curV;

    // initialize the candidates and the beam
    // beam: priority queue of the beam_width closest nodes found
    // candidate_set: members of the beam that have not yet been explored
    std::priority_queue<std::pair<float, uint>> beam;           // positive: pop furthest first
    std::priority_queue<std::pair<float, uint>> candidate_set;  // negative: pop closest first

    // explore the start nodes
    for (size_t i = 0; i < start_nodes.size(); i++) {
      uint start_node = start_nodes[i];
      float dist = compute_distance(query_ptr, start_node);
#ifdef _RECORD_METRICS
      temp_distances++;
#endif
      beam.emplace(dist, start_node);
      candidate_set.emplace(-dist, start_node);
      visited_array[start_node] = visited_array_tag;
    }
    while (beam.size() > beam_width_) beam.pop();
#ifdef _RECORD_METRICS
    temp_hops++;  // counting the start nodes as a hop
#endif

    // lower bound: distance to furthest node in beam
    float beam_lower_bound = beam.top().first;

    // perform the beam search loop
    uint num_iterations = 0;
    while (!candidate_set.empty()) {
      uint candidate_node = candidate_set.top().second;
      float candidate_distance = -candidate_set.top().first;

      // if we have explored all points in our beam, stop
      // if ((candidate_distance > lower_bound) &&
      // (top_candidates.size() >= beam_width_)) break;
      if (candidate_distance > beam_lower_bound) break;
      candidate_set.pop();

      // end if surpassing the max iterations
      if (num_iterations++ > max_iterations_) break;

      // check that this wasn't explored by a different search
      // explored list: enables early termination since beam members don't have to be explored
      if (explored_array[candidate_node].load() == explored_array_tag) continue;
      explored_array[candidate_node].store(explored_array_tag);
#ifdef _RECORD_METRICS
      temp_hops++;
#endif

      // visit the neighbors of this candidate node
      uint num_neighbors;
      uint* neighbors = get_neighbors(candidate_node, num_neighbors);
      for (int i = 0; i < num_neighbors; i++) {
        uint neighbor_node = neighbors[i];

        // skip if already visisted (by this
        // search)
        if (visited_array[neighbor_node] == visited_array_tag) continue;
        visited_array[neighbor_node] = visited_array_tag;

        // skip if explored by another search... do we want this??
        // if (explored_array[neighbor_node].load() == explored_array_tag) continue;

        // compute distance
        float dist = compute_distance(query_ptr, neighbor_node);
#ifdef _RECORD_METRICS
        temp_distances++;
#endif

        // add to beam if closer than some point
        // in the beam, or beam not yet full
        if (beam.size() < beam_width_ || dist <= beam_lower_bound) {
          candidate_set.emplace(-dist, neighbor_node);

          // update the beam
          beam.emplace(dist, neighbor_node);
          if (beam.size() > beam_width_) beam.pop();
          beam_lower_bound = beam.top().first;
        }
      }
    }

#ifdef _RECORD_METRICS
    metrics_hops_ += temp_hops;
    metrics_distance_computations_ += temp_distances;
#endif

    visited_list_pool_->releaseVisitedList(vl_visited);
    return beam;
  }

  //================================ MARK: SINGLE QUERY

  ///@brief Single query, a normal beam search
  ///@param query_ptr_v
  ///@param top_candidates
  void query_single_beam(const void* query_ptr_v, UniquePriorityQueue& top_candidates) {
    const char* query_ptr = (char*)query_ptr_v;
    auto res = internal_beam_search(query_ptr, starts_nodes_[0]);
    while (res.size() > k_) res.pop();
    top_candidates = res;
    return;
  }

/*

  /// @brief Single query, Multiple independent beam searches, results joined at the end
  /// @param query_ptr_v
  /// @param num_searches
  /// @param top_candidates
  void query_multi_beam_independent(const void* query_ptr_v, size_t num_searches, UniquePriorityQueue& top_candidates) {
    char* query_ptr = (char*)query_ptr_v;

#pragma omp single
    {
      while (top_candidates.size() > 0) top_candidates.pop();
    }

// perform the loop in parallel --> schedule(dynamic,1)
#pragma omp for schedule(dynamic, 1)
    for (size_t i = 0; i < num_searches; i++) {
      auto res = internal_beam_search(query_ptr, starts_nodes_[i]);
      while (res.size() > k_) res.pop();

// update the shared list
#pragma omp critical
      {
        while (res.size() > 0) {
          if (top_candidates.size() < k_ || res.top().first < top_candidates.top().first) {
            top_candidates.push(res.top());
            if (top_candidates.size() > k_) top_candidates.pop();
          }
          res.pop();
        }
      }
    }
    return;
  }

  /// @brief Single query, Multiple beam searches with shared visited list, results joined at the end
  /// @param query_ptr_v
  /// @param top_candidates
  /// @param num_searches
  void query_multi_beam_visited(const void* query_ptr_v, size_t num_searches, VisitedListShared* shared_list,
                                UniquePriorityQueue& top_candidates) {
    char* query_ptr = (char*)query_ptr_v;

#pragma omp single
    {
      while (top_candidates.size() > 0) top_candidates.pop();
    }

// perform the loop in parallel
#pragma omp for schedule(dynamic, 1)
    for (size_t i = 0; i < num_searches; i++) {
      auto res = internal_beam_search_shared_visted_list(query_ptr, starts_nodes_[i], shared_list);
      while (res.size() > k_) res.pop();

// update the shared list
#pragma omp critical
      {
        while (res.size() > 0) {
          if (top_candidates.size() < k_ || res.top().first < top_candidates.top().first) {
            top_candidates.push(res.top());
            if (top_candidates.size() > k_) top_candidates.pop();
          }
          res.pop();
        }
      }
    }
    return;
  }

  /// @brief Single query, multiple beam searches with shared visited list, results joined at the end
  /// @param query_ptr_v
  /// @param top_candidates
  /// @param num_searches
  void query_multi_beam_explored(const void* query_ptr_v, size_t num_searches, VisitedListShared* shared_list,
                                 UniquePriorityQueue& top_candidates) {
    char* query_ptr = (char*)query_ptr_v;

#pragma omp single
    {
      while (top_candidates.size() > 0) top_candidates.pop();
    }

// perform the loop in parallel
#pragma omp for schedule(dynamic, 1)
    for (size_t i = 0; i < num_searches; i++) {
      auto res = internal_beam_search_shared_explored_list(query_ptr, starts_nodes_[i], shared_list);
      while (res.size() > k_) res.pop();

// update the shared list
#pragma omp critical
      {
        while (res.size() > 0) {
          if (top_candidates.size() < k_ || res.top().first < top_candidates.top().first) {
            top_candidates.push(res.top());
            if (top_candidates.size() > k_) top_candidates.pop();
          }
          res.pop();
        }
      }
    }
    return;
  }
*/

//================================ MARK: EXTERN

  void search(std::vector<float*> query_batch, std::vector<std::vector<std::pair<float,uint>>>& query_neighbors) {
    size_t num_queries = query_batch.size();
    query_neighbors.resize(num_queries);

    // find the neighbors of each query
    for (uint q = 0; q < num_queries; q++) {
      UniquePriorityQueue neighbors;
      query_single_beam(query_batch[q], neighbors);
      
      // convert to vector, closest first
      uint num_neighbors = neighbors.size();
      query_neighbors[q].resize(num_neighbors);
      for (uint i = 0; i < num_neighbors; i++) {
        uint last_id = num_neighbors - i - 1;
        query_neighbors[q][last_id] = neighbors.top();
        neighbors.pop();
      }
    }
    return;
  }
};


  


}  // namespace swarm