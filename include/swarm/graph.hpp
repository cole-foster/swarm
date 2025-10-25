#pragma once
///@file graph.hpp
///@author Cole Foster (cole_foster@brown.edu)
///@brief 
///@version 0.1
///@date 2025-10-23
///
///@copyright Copyright (c) 2025
///

#include "common.hpp"

#include <vector>

namespace swarm {

class Graph {
 public:
  Graph() {};
  Graph(size_t dataset_size, size_t max_degree);
  Graph(std::string graph_name, std::string path);
  ~Graph() { clear(); };

  // clear all data
  inline void clear() {
    if (graph_) {
      delete[] graph_;
      graph_ = nullptr;
    }
    dataset_size_ = 0;
    max_degree_ = 0;
    graph_stride_ = 0;
    graph_name_ = "";
  }

  // load a specific type of graph from file
  void load(std::string graph_name, std::string path);
  void save(std::string path);

  // initialize a graph, may be modified
  void init_graph(size_t dataset_size, size_t degree);
  void set_neighbors(index_t index, const std::vector<index_t>& neighbors);
  std::vector<index_t> get_neighbors(index_t index) const;
  index_t* get_neighbors(index_t index, index_t& num_neighbors) const;

  // get/set
  size_t get_dataset_size() const { return dataset_size_; }
  size_t get_degree() const { return max_degree_; }

 private:
  index_t* graph_{nullptr}; // owning view of the graph
  size_t dataset_size_{0}; 
  size_t max_degree_{0};
  size_t graph_stride_{0};
  std::string graph_name_{""};
}; // class Graph

}; // namespace swarm