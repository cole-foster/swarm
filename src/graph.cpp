///@file graph.cpp
///@author Cole Foster (cole_foster@brown.edu)
///@brief
///@version 0.1
///@date 2025-10-23
///
///@copyright Copyright (c) 2025
///

#include <swarm/graph.hpp>
#include <swarm/utils.hpp>

#include <cstring>

namespace swarm {

Graph::Graph(size_t dataset_size, size_t max_degree) {
  init_graph(dataset_size, max_degree);
};

Graph::Graph(std::string path) {
  load(path);
};

// load a specific type of graph from file
void Graph::load(std::string path) {
  clear();

  graph_name_ = to_GraphName(utils::get_filename(path));
  printf("Loading graph type: %s\n", to_string(graph_name_).c_str());
  if (graph_name_ == GraphName::custom) {
    utils::load_graph_fixed_degree(path, graph_, dataset_size_, graph_stride_);
    max_degree_ = graph_stride_ - 1;
  } else if (graph_name_ == GraphName::hnsw) {
    utils::load_graph_hnsw(path, graph_, dataset_size_, graph_stride_);
    max_degree_ = graph_stride_ - 1;
  } else {
    throw std::runtime_error("Unknown graph_name specified: " + to_string(graph_name_));
  }
}

// save the graph to file
void Graph::save(std::string path) {
  printf("Saving graph to: %s\n", path.c_str());
  utils::save_graph_fixed_degree(path, graph_, dataset_size_, graph_stride_);
}

// Initialize the graph 
void Graph::init_graph(size_t dataset_size, size_t max_degree) {
  clear();
  dataset_size_ = dataset_size;
  max_degree_ = max_degree;
  graph_stride_ = max_degree_ + 1;
  graph_name_ = GraphName::custom;

  // initialize the graph in memory
  try {
    graph_ = new index_t[dataset_size_ * graph_stride_];
  } catch (const std::bad_alloc& e) {
    throw std::runtime_error("Allocation failed, num_bytes = " + std::to_string(dataset_size_ * graph_stride_ * sizeof(index_t)));
  }

  // set all values to INVALID_INDEX
  memset(graph_, INVALID_INDEX, dataset_size_ * graph_stride_ * sizeof(index_t));
}

// set the neighbors in the graph
void Graph::set_neighbors(index_t index, const std::vector<index_t>& neighbors) {
  assert(graph_);
  assert(index < dataset_size_);

  // set number of links
  index_t num_neighbors = (index_t) neighbors.size();
  if (num_neighbors > max_degree_) num_neighbors = max_degree_;
  graph_[index*graph_stride_] = num_neighbors;

  // validate the neighbors are valid
#ifndef NDEBUG
  for (size_t i = 0; i < num_neighbors; i++) {
    index_t neighbor = neighbors[i];
    if (neighbor >= dataset_size_) throw std::runtime_error("Neighbor is out of bounds!\n");
  }
#endif

  // copy the neighbors
  memcpy((graph_ + index*graph_stride_ + 1), neighbors.data(), num_neighbors*sizeof(index_t));
  return;
}

// get the neighbors from the graph
std::vector<index_t> Graph::get_neighbors(index_t index) const {
  if (!graph_) throw std::runtime_error("No graph defined!\n");
  if (index >= dataset_size_) throw std::runtime_error("Element is out of bounds!\n");

  // copy the neighbors from graph to vector
  index_t num_neighbors;
  index_t* neighbors_ptr = get_neighbors(index, num_neighbors);
  std::vector<index_t> neighbors(num_neighbors);
  memcpy(neighbors.data(), neighbors_ptr, num_neighbors*sizeof(index_t));
  return neighbors;
}

index_t* Graph::get_neighbors(index_t index, index_t& num_neighbors) const {
  num_neighbors = *(graph_ + index*graph_stride_);
  return graph_ + index*graph_stride_ + 1;
}

}  // namespace swarm