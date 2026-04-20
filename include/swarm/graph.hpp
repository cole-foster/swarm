#pragma once
///@file graph.hpp
///@author Cole Foster (cole_foster@brown.edu)
///@brief 
///@version 0.1
///@date 2025-10-23
///
///@copyright Copyright (c) 2025
///

#include <swarm/common.hpp>

#include <vector>

namespace swarm {

class Graph {
 public:
  Graph() {};
  // Graph(size_t dataset_size, size_t max_degree);
  Graph(const index_t* graph, size_t dataset_size, size_t max_degree);
  ~Graph() { clear(); };

  // clear all data
  inline void clear() {
    // if (graph_) {
    //   delete[] graph_;
    //   graph_ = nullptr;
    // }
    dataset_size_ = 0;
    max_degree_ = 0;
    graph_stride_ = 0;
  }

  // load a specific type of graph from file
  // void save(std::string path);

  // initialize a graph, may be modified
  void init_graph(size_t dataset_size, size_t degree);
  // void set_neighbors(index_t index, const std::vector<index_t>& neighbors);
  std::vector<index_t> get_neighbors(index_t index) const;
  const index_t* get_neighbors(index_t index, index_t& num_neighbors) const;
  index_t get_num_neighbors(index_t index) const;

  void validate() const;

  // inline void fix() {
  //   for (index_t i = 0; i < (index_t) dataset_size_; i++) {
  //     if (graph_[i*graph_stride_ + 1] >= dataset_size_) { // invalid
  //       graph_[i*graph_stride_] = 0;
  //     }
  //   }
  // }

  // get/set
  size_t get_dataset_size() const { return dataset_size_; }
  size_t get_degree() const { return max_degree_; }

  // print information on the dataset
  inline void print_info() const {
    printf("Graph Information\n");
    printf(" * dataset_size: %lu\n", dataset_size_);
    printf(" * max_degree: %lu\n", max_degree_);
  }

 private:
  const index_t* graph_{nullptr}; // non-owning view of the graph
  size_t dataset_size_{0}; 
  size_t max_degree_{0};
  size_t graph_stride_{0};
}; // class Graph

}; // namespace swarm