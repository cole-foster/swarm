///@file start-nodes.cpp
///@author Cole Foster (cole_foster@brown.edu)
///@brief 
///@version 0.1
///@date 2025-11-05
///
///@copyright Copyright (c) 2025
///

#include <swarm/start-nodes.hpp>

#include <algorithm>
#include <stdlib.h>
#include <unordered_set>
#include <omp.h>

namespace swarm {

// select random nodes
std::vector<index_t> StartNodes::select_random(size_t num_starts, size_t seed) {
  // printf("selecting...\n");

  /* only selecting valid nodes (degree > 0) as start nodes */
  std::vector<index_t> valid_nodes;
  for (size_t i = 0; i < dataset_size_; i++) {
    index_t node = index_t(i);
    if (graph_->get_num_neighbors(node) > 0) {
      valid_nodes.push_back(node);
    }
  }
  size_t num_valid_nodes = valid_nodes.size();

  /* select unique start nodes */
  srand(seed);
  std::vector<index_t> nodes;
  while (nodes.size() < num_starts && nodes.size() < dataset_size_) {
    size_t node_id = rand() % num_valid_nodes;
    index_t node = valid_nodes[node_id];
    if (std::find(nodes.begin(), nodes.end(), node) == nodes.end()) {
      nodes.push_back(node);
    }
  }
  return nodes;
}

/* find the nodes with the highest in-degree */
std::vector<index_t> StartNodes::select_hubs(size_t num_starts) {
  
  std::vector<std::pair<size_t,index_t>> vec_in_degree(dataset_size_);
  for (index_t i = 0; i < (index_t) dataset_size_; i++) {
    vec_in_degree[i].first = 0;
    vec_in_degree[i].second = i;
  }

  /* count the in-degree */
  for (index_t i = 0; i < (index_t) dataset_size_; i++) {
    index_t num_neighbors;
    const index_t* neighbors = graph_->get_neighbors(i, num_neighbors);
    for (size_t j = 0; j < num_neighbors; j++) {
      index_t neighbor = neighbors[j];
      vec_in_degree[neighbor].first++;
    }
  }

  /* sort to get hubs */
  std::nth_element(vec_in_degree.begin(), vec_in_degree.begin() + num_starts, vec_in_degree.end(), std::greater{});
  vec_in_degree.resize(num_starts);
  std::sort(vec_in_degree.begin(), vec_in_degree.end(), std::greater{});

  /* select the hubs */
  printf("Hubs: maximum in-degree: ");
  std::vector<index_t> start_nodes;
  for (size_t i = 0; i < num_starts; i++) {
    start_nodes.push_back(vec_in_degree[i].first);
    printf("%lu,", vec_in_degree[i].first);
  }
  printf("\n");
  return start_nodes;
}

/* select nodes with highest two-hop reachability */
std::vector<index_t> StartNodes::select_reachability(size_t num_starts) {

  std::vector<std::pair<size_t,index_t>> vec_reachability(dataset_size_);
  for (index_t i = 0; i < (index_t) dataset_size_; i++) {
    vec_reachability[i].first = 0;
    vec_reachability[i].second = i;
  }

  /* measure two-hop reachability for each node... with uniqueness accounted for */
  #pragma omp parallel for
  for (index_t i = 0; i < (index_t) dataset_size_; i++) {
    std::unordered_set<index_t> reachable_nodes;

    /* iterate through first neighbors */
    index_t num_neighbors1;
    const index_t* neighbors1 = graph_->get_neighbors(i, num_neighbors1);
    for (size_t j = 0; j < num_neighbors1; j++) {
      index_t neighbor = neighbors1[j];
      reachable_nodes.insert(neighbor);

      /* iterate through second neighbors */
      index_t num_neighbors2;
      const index_t* neighbors2 = graph_->get_neighbors(neighbor, num_neighbors2);
      for (size_t k = 0; k < num_neighbors2; k++) {
        index_t second_neighbor = neighbors2[k];
        reachable_nodes.insert(second_neighbor);
      }
    }

    vec_reachability[i].first = reachable_nodes.size();
  }

  /* sort to get nodes with highest reachability */
  std::nth_element(vec_reachability.begin(), vec_reachability.begin() + num_starts, vec_reachability.end(), std::greater{});
  vec_reachability.resize(num_starts);
  std::sort(vec_reachability.begin(), vec_reachability.end(), std::greater{});

  /* select the hubs */
  printf("Maximizing reachability: ");
  std::vector<index_t> start_nodes;
  for (size_t i = 0; i < num_starts; i++) {
    start_nodes.push_back(vec_reachability[i].first);
    printf("%lu,", vec_reachability[i].first);
  }
  printf("\n");
  return start_nodes;


}



} // namespace swarm
