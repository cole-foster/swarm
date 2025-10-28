#pragma once
///@file util.hpp
///@author Cole Foster (cole_foster@brown.edu)
///@brief 
///@version 0.1
///@date 2025-10-22
///
///@copyright Copyright (c) 2025
///

#include "common.hpp"
#include <cstddef>
#include <string>
#include <queue>
#include <vector>


namespace swarm {

// helper functions
template <typename T>
inline void queue_to_vec(std::priority_queue<T>& queue, std::vector<T>& vec) {
  int sz = (int)queue.size();
  vec.resize(sz);
  int it = sz - 1;
  while (!queue.empty()) {
    vec[it] = queue.top();
    queue.pop();
    it--;
  }
  return;
}

// merge two queues (child into parent)
inline void merge_queues(std::priority_queue<pair_t>& parent, std::priority_queue<pair_t>& child, size_t max_size) {
  while (child.size() > 0){
    if (parent.size() < max_size || child.top().first < parent.top().first) {
      parent.push(child.top());
      if (parent.size() > max_size) parent.pop();
    }
    child.pop();
  }
  return;
}

// functions for loading datasets
void load_dataset_i8bin(std::string path, data_t*& data, size_t& dataset_size, size_t& dimension);

// functions for loading graphs
void load_graph_fixed_degree(std::string path, index_t*& graph, size_t& dataset_size, size_t& degree);
void save_graph_fixed_degree(std::string path, index_t*& graph, size_t dataset_size, size_t degree);







}; // namespace swarm