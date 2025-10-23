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


Graph::Graph(const Dataset* dataset, size_t degree) : dataset_(dataset), dataset_size_(dataset->get_dataset_size()) {
  init_graph(degree);
};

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
    load_graph(path, graph_, dataset_size, degree_);
  } else {
    throw std::runtime_error("Unknown graph_name specified: " + graph_name_);
  }
}

// save the graph to file
void Graph::save(std::string path) {
  save_graph(path, graph_, dataset_size_, degree_);
}

// Initialize the graph 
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

// set the neighbors in the graph
void Graph::set_neighbors(index_t index, const std::vector<index_t>& neighbors) {
  if (!graph_) throw std::runtime_error("No graph defined!\n");
  if (index >= dataset_size_) throw std::runtime_error("Element is out of bounds!\n");

  // clear the neighbors first
  index_t* index_ptr = graph_ + index * degree_;
  memset(index_ptr, INVALID_INDEX, degree_ * sizeof(index_t));

  // add each neighbor, checking
  for (size_t i = 0; i < neighbors.size(); i++) {
    if (i >= degree_) break;
    index_t neighbor = neighbors[i];
    if (neighbor >= dataset_size_) throw std::runtime_error("Neighbor is out of bounds!\n");
    index_ptr[i] = neighbor;
  }
  return;
}

// get the neighbors from the graph
std::vector<index_t> Graph::get_neighbors(index_t index) const {
  if (!graph_) throw std::runtime_error("No graph defined!\n");
  if (index >= dataset_size_) throw std::runtime_error("Element is out of bounds!\n");

  // copy the neighbors from graph to vector
  std::vector<index_t> neighbors;
  index_t* index_ptr = graph_ + index * degree_;
  for (size_t i = 0; i < degree_; i++) {
    index_t neighbor = index_ptr[i];
    if (neighbor == INVALID_INDEX) break;
    neighbors.push_back(neighbor);
  }
  return neighbors;
}

}  // namespace swarm