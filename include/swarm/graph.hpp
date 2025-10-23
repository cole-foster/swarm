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
#include "dataset.hpp"



namespace swarm {

// Graph is tied to the dataset
class Graph {
 public:
  Graph(const Dataset* dataset);
  Graph(const Dataset* dataset, size_t degree);
  Graph(const Dataset* dataset, std::string graph_name, std::string path);
  ~Graph() { clear(); };

  // clear all data
  inline void clear() {
    if (graph_) {
      delete[] graph_;
      graph_ = nullptr;
    }
    degree_ = 0;
    graph_name_ = "";
  }

  // load a specific type of graph from file
  void load(std::string graph_name, std::string path);
  void save(std::string path);

  // initialize a graph, may be modified
  void init_graph(size_t degree);
  void set_neighbors(index_t index, const std::vector<index_t>& neighbors);
  std::vector<index_t> get_neighbors(index_t index) const;

 private:
  const Dataset* dataset_{nullptr}; // non-owning view, cannot change dataset
  const size_t dataset_size_{0}; 

  index_t* graph_{nullptr}; // owning view of the graph
  size_t degree_{0};
  std::string graph_name_{""};
}; // class Graph

}; // namespace swarm