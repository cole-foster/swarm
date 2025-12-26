#pragma once
///@file start-nodes.hpp
///@author Cole Foster (cole_foster@brown.edu)
///@brief 
///@version 0.1
///@date 2025-11-05
///
///@copyright Copyright (c) 2025
///

#include <swarm/common.hpp>
#include <swarm/graph.hpp>

#include <vector>

namespace swarm {


// MARK: StartNodes
class StartNodes {
 public:
  StartNodes() {};
  StartNodes(const Graph* graph) : graph_(graph), dataset_size_(graph->get_dataset_size()) {};

  std::vector<index_t> select_random(size_t num_starts, size_t seed = DEFAULT_START_NODE_SEED);
  std::vector<index_t> select_hubs(size_t num_starts);
  std::vector<index_t> select_reachability(size_t num_starts);
  // std::vector<index_t> select_medians(size_t num_starts);

 private:
  const Graph* graph_{nullptr};
  size_t dataset_size_{0};
}; // class StartNodes

}; // namespace swarm