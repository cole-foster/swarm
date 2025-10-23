///@file graph.cpp
///@author Cole Foster (cole_foster@brown.edu)
///@brief
///@version 0.1
///@date 2025-10-23
///
///@copyright Copyright (c) 2025
///

#include "graph.hpp"

#include "utils.hpp"

namespace swarm {

Graph::Graph(const Dataset* dataset) : dataset_(dataset), dataset_size_(dataset->get_dataset_size()) {};

Graph::Graph(const Dataset* dataset, std::string graph_name, std::string path)
    : dataset_(dataset), dataset_size_(dataset->get_dataset_size()) {
  load(graph_name, path);
};

// load a specific type of graph from file
void Graph::load(std::string graph_name, std::string path) {
  clear();

  graph_name_ = graph_name;
  if (graph_name_ == "") {
    size_t dataset_size = dataset_size_;
    read_graph_u32bin(path, graph_, dataset_size, degree_);
  } else {
    throw std::runtime_error("Unknown graph_name specified: " + graph_name_);
  }
}


void Graph::init_graph(size_t degree) {
  clear();
  degree_ = degree;
  graph_name_ = "init";

  // initialize the graph in memory
  try {
    graph_ = new index_t[dataset_size_ * degree_];
  } catch (const std::bad_alloc& e) {
    throw std::runtime_error("Allocation failed, num_bytes = " +
                             std::to_string(dataset_size_ * degree_ * sizeof(index_t)));
  }

  // set all values to INVALID_INDEX
  memset(graph_, INVALID_INDEX, dataset_size_ * degree_ * sizeof(index_t));
}






}  // namespace swarm