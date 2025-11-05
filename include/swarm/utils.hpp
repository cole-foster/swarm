#pragma once
///@file util.hpp
///@author Cole Foster (cole_foster@brown.edu)
///@brief 
///@version 0.1
///@date 2025-10-22
///
///@copyright Copyright (c) 2025
///

#include <swarm/common.hpp>
#include <swarm/queue.hpp>

#include <cstddef>
#include <filesystem>
#include <string>
#include <queue>
#include <vector>


namespace swarm {

namespace utils {

// check if a file exists
inline bool file_exists(const std::string& str) {
    return std::filesystem::exists(str);
}

inline std::string get_filename(const std::string& str) {
  std::filesystem::path p(str);
  return p.filename().string();
}

// helper functions
inline void queue_to_vec(std::priority_queue<pair_t>& queue, std::vector<pair_t>& vec) {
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
inline void queue_to_vec(UniquePriorityQueue& queue, std::vector<pair_t>& vec) {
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

// merge two queues (child into parent)
inline void merge_queues(UniquePriorityQueue& parent, std::priority_queue<pair_t>& child, size_t max_size) {
  while (child.size() > 0){
    if (parent.size() < max_size || child.top().first < parent.top().first) {
      parent.push(child.top());
      if (parent.size() > max_size) parent.pop();
    }
    child.pop();
  }
  return;
}

inline void merge_queues(UniquePriorityQueue& parent, const Beam& child, size_t max_size) {
  for (size_t i = 0; i < child.size(); i++) {
    const Candidate& cand = *child.at(i);

    // insert
    if (parent.size() < max_size || cand.dist < parent.top().first) {
      parent.emplace(cand.dist, cand.id);
      if (parent.size() > max_size) parent.pop();
    }
  }
  return;
}

// functions for loading datasets/queries
void load_dataset_i8bin(std::string path, data_t*& data, size_t& dataset_size, size_t& dimension);

// functions for loading graphs
void load_graph_fixed_degree(std::string path, index_t*& graph, size_t& num_rows, size_t& num_cols);
void save_graph_fixed_degree(std::string path, index_t*& graph, size_t num_rows, size_t num_cols);

// functions for loading custom graphs
void load_graph_hnsw(std::string path, index_t*& graph, size_t& num_rows, size_t& num_cols);

// functions for loading the ground truth
void load_groundtruth(const std::string& filename, size_t& k, std::vector<std::vector<uint32_t>>& neighbors,
                      std::vector<std::vector<float>>& distances);


}

}; // namespace swarm