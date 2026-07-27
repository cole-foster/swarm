#pragma once
/**
 *@file graph.hpp
 *@author Cole Foster (cole_foster@brown.edu)
 *@brief Loading graphs for use in similarity search
 *@date 2025-12-01
 *
 *@copyright Copyright (c) 2025
 *
 */
#include <sys/stat.h>

#include <cstring>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>
#include <typeinfo>
#include <vector>

namespace graphs {

using uint = uint32_t;
const uint INVALID_INDEX = std::numeric_limits<uint>::max();
inline bool file_exists(std::string filename) {
  struct stat buffer;
  return (stat(filename.c_str(), &buffer) == 0);
}

enum struct GraphName { NONE, HNSW, VAMANA, DEG, NSG, CAGRA };
inline std::string to_string(GraphName val) {
  switch (val) {
    case GraphName::HNSW:
      return "HNSW";
    case GraphName::VAMANA:
      return "VAMANA";
    case GraphName::DEG:
      return "DEG";
    case GraphName::NSG:
      return "NSG";
    case GraphName::CAGRA:
      return "CAGRA";
    default:
      return "NONE";
  }
}
inline GraphName to_GraphName(const std::string& str) {
  if (str == "HNSW") {
    return GraphName::HNSW;
  } else if (str == "VAMANA") {
    printf("VAMANA detected..\n");
    return GraphName::VAMANA;
  } else if (str == "DEG") {
    return GraphName::DEG;
  } else if (str == "NSG") {
    return GraphName::NSG;
  } else if (str == "CAGRA") {
    return GraphName::CAGRA;
  } else {
    return GraphName::NONE;
  }
}

/* initialiations for I/O funcs */
void load_graph_fixed_degree(std::string path, uint*& graph, size_t& num_rows, size_t& num_cols);
void save_graph_fixed_degree(std::string path, uint*& graph, size_t num_rows, size_t num_cols);
void load_graph_hnsw(std::string path, uint*& graph, size_t& num_rows, size_t& num_cols);
void load_graph_parlayann(std::string path, uint*& graph, size_t& num_rows, size_t& num_cols);
void load_graph_deg(std::string path, uint*& graph, size_t& num_rows, size_t& num_cols);
void load_array(std::string path, std::vector<uint>& array, size_t& num_elements);
void save_array(std::string path, std::vector<uint>& array, size_t& num_elements);

// MARK: GRAPH
class Graph {
 private:
  /* graph */
  GraphName graph_name_{GraphName::NONE};
  uint* graph_{nullptr};
  size_t dataset_size_{0};
  size_t max_degree_{0};
  size_t graph_stride_{0};

 public:
  Graph() {};
  Graph(size_t dataset_size, size_t max_degree) {
    init(dataset_size, max_degree);
  }
  ~Graph() { clear(); }

  /* initialize a graph in memory */
  inline void init(size_t dataset_size, size_t max_degree) {
    dataset_size_ = dataset_size;
    max_degree_ = max_degree;
    graph_stride_ = max_degree_ + 1;
    try {
      graph_ = new uint[dataset_size_ * graph_stride_];
    } catch (const std::bad_alloc& e) {
      throw std::runtime_error("Allocation failed, num_bytes = " +
          std::to_string(dataset_size_ * graph_stride_ * sizeof(uint)));
    }
    std::memset(graph_, INVALID_INDEX, dataset_size_ * graph_stride_ * sizeof(uint));
  }


  inline void clear() {
    if (graph_) delete[] graph_;
    graph_ = nullptr;
  }

  inline void print_info() const {
    printf("Graph Information\n");
    printf(" * graph: %s\n", to_string(graph_name_).c_str());
    printf(" * dataset_size: %lu\n", dataset_size_);
    printf(" * max_degree: %lu\n", max_degree_);
  }

  /* setters */
  inline void set_neighbors(uint index, const std::vector<uint>& neighbors) {
    if (index >= dataset_size_) throw std::runtime_error("error: index exceeded dataset size");
    uint num_neighbors = (uint) neighbors.size();
    if (num_neighbors > max_degree_) num_neighbors = max_degree_;
    graph_[index * graph_stride_] = num_neighbors;
    memcpy((graph_ + index * graph_stride_ + 1), neighbors.data(), num_neighbors * sizeof(uint));
    return;
  }

  /* getters */
  inline size_t get_dataset_size() const { return dataset_size_; }
  inline size_t get_max_degree() const { return max_degree_; }
  inline const uint* get_graph() const { return graph_; }
  inline const uint* get_neighbors(uint index, uint& num_neighbors) const {
    num_neighbors = *(graph_ + index * graph_stride_);
    return graph_ + index * graph_stride_ + 1;
  }
  inline uint get_num_neighbors(uint index) const {
    uint num_neighbors = *(graph_ + index * graph_stride_);
    return num_neighbors;
  }
  inline std::vector<uint> get_neighbors(uint index) const {
    if (!graph_) throw std::runtime_error("No graph defined!\n");
    if (index >= dataset_size_) throw std::runtime_error("Element is out of bounds!\n");
    /* copy the neighbors over */
    uint num_neighbors;
    const uint* neighbors_ptr = get_neighbors(index, num_neighbors);
    std::vector<uint> neighbors(num_neighbors);
    memcpy(neighbors.data(), neighbors_ptr, num_neighbors * sizeof(uint));
    return neighbors;
  }

  /* load graph from file, based on the type of file */
  inline void load(std::string path, GraphName graph_name = GraphName::NONE) {
    graph_name_ = graph_name;
    printf("Loading graph type: %s\n", to_string(graph_name_).c_str());
    if (graph_name_ == GraphName::NONE) {
      load_graph_fixed_degree(path, graph_, dataset_size_, graph_stride_);
      max_degree_ = graph_stride_ - 1;
    } else if (graph_name_ == GraphName::HNSW) {
      load_graph_hnsw(path, graph_, dataset_size_, graph_stride_);
      max_degree_ = graph_stride_ - 1;
    } else if (graph_name_ == GraphName::VAMANA) {
      load_graph_parlayann(path, graph_, dataset_size_, graph_stride_);
      max_degree_ = graph_stride_ - 1;
    } else if (graph_name_ == GraphName::DEG) {
      load_graph_deg(path, graph_, dataset_size_, graph_stride_);
      max_degree_ = graph_stride_ - 1;
    } else {
      throw std::runtime_error("Unknown graph_name specified: " + to_string(graph_name_));
    }
  };

  /* save graph to file, using fixed-degree saving */
  inline void save(std::string path) {
    printf("Saving graph to: %s\n", path.c_str());
    save_graph_fixed_degree(path, graph_, dataset_size_, graph_stride_);
  }
};

// MARK: DEFINITIONS

void load_graph_fixed_degree(std::string path, uint*& graph, size_t& num_rows, size_t& num_cols) {
  // Open the file
  std::ifstream input_file(path, std::ios::binary);
  if (!input_file.is_open()) {
    throw std::runtime_error("Unable to open file: " + path);
  }

  // Read the num rows (first 4 bytes, i.e., an uint32_t)
  uint32_t nr;
  input_file.read(reinterpret_cast<char*>(&nr), sizeof(uint32_t));
  num_rows = (size_t)nr;

  // Read the num cols (first 4 bytes, i.e., an uint32_t)
  uint32_t nc;
  input_file.read(reinterpret_cast<char*>(&nc), sizeof(uint32_t));
  num_cols = (size_t)nc;

  // Get the file size to determine how many vectors are in the file
  input_file.seekg(0, std::ios::end);
  size_t file_size = input_file.tellg();
  input_file.seekg(2 * sizeof(uint32_t), std::ios::beg);  // Go back to just after the rows/cols
  if (num_rows != (file_size) / (num_cols * sizeof(uint32_t))) {
    throw std::runtime_error("file size does not match num_rows / num_cols / data type");
  }

  // Try to allocate space
  try {
    graph = new uint[num_rows * num_cols];
  } catch (const std::bad_alloc& e) {
    throw std::runtime_error("Allocation failed, num_bytes = " + std::to_string(num_rows * num_cols * sizeof(uint)));
  }

  // Read all the vectors
  input_file.read(reinterpret_cast<char*>(graph), num_rows * num_cols * sizeof(uint));

  // Close the file
  input_file.close();
  return;
}

/* save a graph to file, fixed-degree array */
void save_graph_fixed_degree(std::string path, uint*& graph, size_t num_rows, size_t num_cols) {
  // Open the file for writing
  std::ofstream output_file(path, std::ios::binary);
  if (!output_file.is_open()) {
    throw std::runtime_error("Unable to open file: " + path);
  }

  // Write the num rows (first 4 bytes, i.e., an uint32_t)
  uint32_t nr = (uint32_t)num_rows;
  output_file.write(reinterpret_cast<char*>(&nr), sizeof(uint32_t));

  // Write the num cols (first 4 bytes, i.e., an uint32_t)
  uint32_t nc = (uint32_t)num_cols;
  output_file.write(reinterpret_cast<char*>(&nc), sizeof(uint32_t));

  // Write all the vectors to file
  output_file.write(reinterpret_cast<char*>(graph), num_rows * num_cols * sizeof(uint));

  // Close the file
  output_file.close();
  return;
}

/* load the hnsw graph from file */
void load_graph_hnsw1(std::string path, uint*& graph, size_t& num_rows, size_t& num_cols) {
  // open the file
  std::ifstream input_file(path, std::ios::binary);
  if (!input_file.is_open()) {
    throw std::runtime_error("Unable to open file: " + path);
  }

  // read the values, as done for hnsw
  {
    size_t offsetLevel0_;
    input_file.read((char*)&offsetLevel0_, sizeof(offsetLevel0_));
    size_t max_elements_;
    input_file.read((char*)&max_elements_, sizeof(max_elements_));
    size_t cur_element_count;
    input_file.read((char*)&cur_element_count, sizeof(cur_element_count));
    num_rows = cur_element_count;  // number of elements
    size_t size_data_per_element_;
    input_file.read((char*)&size_data_per_element_, sizeof(size_data_per_element_));
    size_t label_offset_;
    input_file.read((char*)&label_offset_, sizeof(label_offset_));
    size_t offsetData_;
    input_file.read((char*)&offsetData_, sizeof(offsetData_));
    int maxlevel_;
    input_file.read((char*)&maxlevel_, sizeof(maxlevel_));
    uint enterpoint_node_;
    input_file.read((char*)&enterpoint_node_, sizeof(enterpoint_node_));
    size_t maxM_;
    input_file.read((char*)&maxM_, sizeof(maxM_));
    size_t maxM0_;  // 2*M_
    input_file.read((char*)&maxM0_, sizeof(maxM0_));
    num_cols = 1 + maxM0_;  // the linked list size: max of maxM0_ links per element
    size_t M_;
    input_file.read((char*)&M_, sizeof(M_));
    double mult_;
    input_file.read((char*)&mult_, sizeof(mult_));
    size_t ef_construction_;
    input_file.read((char*)&ef_construction_, sizeof(ef_construction_));

    // so, our graph has cur_element_count rows and 1+maxM0_ columns
    try {
      graph = new uint[num_rows * num_cols];
    } catch (const std::bad_alloc& e) {
      throw std::runtime_error("Allocation failed, num_bytes = " + std::to_string(num_rows * num_cols * sizeof(uint)));
    }
    // size_data_per_element_ = size_links_level0_ + data_size_ + sizeof(size_t);
    // size_links_level0_ = maxM0_ * sizeof(uint) + sizeof(uint);
    // data_size_ = s->get_data_size() which is dimension*sizeof(float), but dimension is unknown

    // the format of data_level0_memory_:
    // - each row of size: size_data_per_element_
    // - store the neighbors linkedlist first, of size size_links_level0_
    // - then store the data vector, of size data_size_
    // - then store the id, of size size_t
    size_t size_links_level0_ = maxM0_ * sizeof(uint) + sizeof(uint);
    size_t bytes_remaining = size_data_per_element_ - size_links_level0_;
    size_t data_size_ = bytes_remaining - sizeof(size_t);

    auto pos_start_data = input_file.tellg();  // to return to

    // start by reading the labels for each point
    std::vector<size_t> label_vec(num_rows);
    for (size_t i = 0; i < num_rows; i++) {  // this is internal id
      input_file.seekg(size_links_level0_ + data_size_,
                       input_file.cur);  // skip neighbors and label

      // read the external label, add to the map
      size_t label;
      input_file.read(reinterpret_cast<char*>(&label), sizeof(label));
      label_vec[i] = label;
    }

    // now read the links, converting internal ids to their external labels
    input_file.seekg(pos_start_data, input_file.beg);
    for (size_t i = 0; i < num_rows; i++) {  // this is internal id
      size_t external_i = label_vec[i];

      // reading the neighbors linked list (internal id)
      std::vector<uint> tmp_vec(maxM0_ + 1);
      input_file.read(reinterpret_cast<char*>(tmp_vec.data()), size_links_level0_);

      // convert to the proper labels
      uint num_neighbors = tmp_vec[0];
      graph[external_i * num_cols] = (uint)num_neighbors;  // size of linked list
      for (uint j = 0; j < num_neighbors; j++) {
        uint internal_neighbor = tmp_vec[j + 1];
        graph[external_i * num_cols + j + 1] = (uint)label_vec[internal_neighbor];
      }
      // skip over the data and the label
      input_file.seekg(bytes_remaining, input_file.cur);
    }
    // no need to read the links from the upper layer
  }

  input_file.close();
  return;
};  // fn load_graph_hnsw


/* load the hnsw graph from file */
void load_graph_hnsw(std::string path, uint*& graph, size_t& num_rows, size_t& num_cols) {
  // open the file
  std::ifstream input_file(path, std::ios::binary);
  if (!input_file.is_open()) {
    throw std::runtime_error("Unable to open file: " + path);
  }

  // read the values, as done for hnsw
  {
    size_t offsetLevel0_;
    input_file.read((char*)&offsetLevel0_, sizeof(offsetLevel0_));
    size_t max_elements_;
    input_file.read((char*)&max_elements_, sizeof(max_elements_));
    size_t cur_element_count;
    input_file.read((char*)&cur_element_count, sizeof(cur_element_count));
    num_rows = cur_element_count;  // number of elements
    size_t size_data_per_element_;
    input_file.read((char*)&size_data_per_element_, sizeof(size_data_per_element_));
    size_t label_offset_;
    input_file.read((char*)&label_offset_, sizeof(label_offset_));
    size_t offsetData_;
    input_file.read((char*)&offsetData_, sizeof(offsetData_));
    int maxlevel_;
    input_file.read((char*)&maxlevel_, sizeof(maxlevel_));
    uint enterpoint_node_;
    input_file.read((char*)&enterpoint_node_, sizeof(enterpoint_node_));
    size_t maxM_;
    input_file.read((char*)&maxM_, sizeof(maxM_));
    size_t maxM0_;  // 2*M_
    input_file.read((char*)&maxM0_, sizeof(maxM0_));
    num_cols = 1 + maxM0_;  // the linked list size: max of maxM0_ links per element
    size_t M_;
    input_file.read((char*)&M_, sizeof(M_));
    double mult_;
    input_file.read((char*)&mult_, sizeof(mult_));
    size_t ef_construction_;
    input_file.read((char*)&ef_construction_, sizeof(ef_construction_));

    // so, our graph has cur_element_count rows and 1+maxM0_ columns
    try {
      graph = new uint[num_rows * num_cols];
    } catch (const std::bad_alloc& e) {
      throw std::runtime_error("Allocation failed, num_bytes = " + std::to_string(num_rows * num_cols * sizeof(uint)));
    }

    // Optional but recommended: unused neighbor slots become zero instead of garbage.
    std::fill(graph, graph + num_rows * num_cols, 0);

    /// size_data_per_element_ = size_links_level0_ + data_size_ + sizeof(size_t);
    // size_links_level0_ = maxM0_ * sizeof(uint) + sizeof(uint);
    // data_size_ = s->get_data_size() which is dimension*sizeof(float), but dimension is unknown

    // the format of data_level0_memory_:
    // - each row of size: size_data_per_element_
    // - store the neighbors linkedlist first, of size size_links_level0_
    // - then store the data vector, of size data_size_
    // - then store the id, of size size_t
    size_t size_links_level0_ = maxM0_ * sizeof(uint) + sizeof(uint);
    size_t bytes_remaining = size_data_per_element_ - size_links_level0_;
    size_t data_size_ = bytes_remaining - sizeof(size_t);

    auto pos_start_data = input_file.tellg();  // to return to

    // start by reading the labels for each point
    std::vector<size_t> label_vec(num_rows);
    for (size_t i = 0; i < num_rows; i++) {  // this is internal id
      input_file.seekg(size_links_level0_ + data_size_,
                       input_file.cur);  // skip neighbors and label

      // read the external label, add to the map
      size_t label;
      input_file.read(reinterpret_cast<char*>(&label), sizeof(label));
      label_vec[i] = label;
    }

    // now read the links, converting internal ids to their external labels
    input_file.clear();
    input_file.seekg(pos_start_data, input_file.beg);

    const size_t chunk_rows = 100000;
    std::vector<char> chunk_buffer(chunk_rows * size_data_per_element_);

    for (size_t chunk_start = 0; chunk_start < num_rows; chunk_start += chunk_rows) {
      size_t rows_this_chunk = std::min(chunk_rows, num_rows - chunk_start);
      size_t bytes_this_chunk = rows_this_chunk * size_data_per_element_;

      // Read 100k full rows at a time:
      // [links | vector data | label] for each row.
      input_file.read(reinterpret_cast<char*>(chunk_buffer.data()), bytes_this_chunk);
      if (!input_file) {
        delete[] graph;
        graph = nullptr;
        throw std::runtime_error("Failed while reading HNSW level-0 chunk");
      }

      for (size_t local_i = 0; local_i < rows_this_chunk; local_i++) {
        size_t i = chunk_start + local_i;  // internal id
        size_t external_i = label_vec[i];

        const char* row_ptr = chunk_buffer.data() + local_i * size_data_per_element_;

        // The linked list is at the start of each row.
        const uint* tmp_vec = reinterpret_cast<const uint*>(row_ptr);

        // convert to the proper labels
        uint num_neighbors = tmp_vec[0];
        graph[external_i * num_cols] = (uint)num_neighbors;  // size of linked list

        for (uint j = 0; j < num_neighbors; j++) {
          uint internal_neighbor = tmp_vec[j + 1];
          graph[external_i * num_cols + j + 1] = (uint)label_vec[internal_neighbor];
        }
      }
    }

    // no need to read the links from the upper layer
  }

  input_file.close();
  return;
};  // fn load_graph_hnsw




/* load a graph created by parlayann from file */
void load_graph_parlayann(std::string path, uint*& graph, size_t& num_rows, size_t& num_cols) {
  // Open the file
  std::ifstream input_file(path, std::ios::binary);
  if (!input_file.is_open()) {
    throw std::runtime_error("Unable to open file: " + path);
  }

  // Read the num rows (first 4 bytes, i.e., an uint32_t)
  uint32_t nr;
  input_file.read(reinterpret_cast<char*>(&nr), sizeof(uint32_t));
  num_rows = (size_t)nr;

  // Read the max degree (parlayann does this)
  uint32_t max_degree;
  input_file.read(reinterpret_cast<char*>(&max_degree), sizeof(uint32_t));
  num_cols = (size_t)max_degree + 1;

  // Try to allocate space
  try {
    graph = new uint[num_rows * num_cols];
  } catch (const std::bad_alloc& e) {
    throw std::runtime_error("Allocation failed, num_bytes = " + std::to_string(num_rows * num_cols * sizeof(uint32_t)));
  }
  memset(graph, 0, num_rows * num_cols * sizeof(uint32_t)); // initialize as zeros

  /* read the degree for each node (parlayann style) */
  std::vector<uint32_t> vec_degree(num_rows);
  input_file.read(reinterpret_cast<char*>(vec_degree.data()), num_rows * sizeof(uint32_t));

  /* read the neighbors (compressed format) */
  for (size_t i = 0; i < num_rows; i++) {
    uint32_t degree = vec_degree[i];
    if (degree > max_degree) throw std::runtime_error("issue: degree larger than max degree");
    graph[i * num_cols] = degree;

    /* read the neighbors */
    uint32_t* ptr = graph + i * num_cols + 1;
    input_file.read(reinterpret_cast<char*>(ptr), degree * sizeof(uint32_t));
  }

  input_file.close();
  return;
};  // fn load_graph_parlayann

/* load a graph created by DEG from file
    DynamicExplorationGraph/cpp/deglib/include/graph/sizebounded_graph.h line 459

    issue: the neighbors are stored according to internal id, not external.
    need to skip through file to get external labels first, create map.
    then, grab the neighbors and convert to external ids
*/
void load_graph_deg(std::string path, uint*& graph, size_t& num_rows, size_t& num_cols) {
  // Open the file
  std::ifstream input_file(path, std::ios::binary);
  if (!input_file.is_open()) {
    throw std::runtime_error("Unable to open file: " + path);
  }

  /* read info on the space */
  size_t dimension;
  {
    uint8_t metric_type;
    input_file.read(reinterpret_cast<char*>(&metric_type), sizeof(metric_type));
    uint16_t dim;
    input_file.read(reinterpret_cast<char*>(&dim), sizeof(dim));
    dimension = size_t(dim);
  }

  // Read the num rows (first 4 bytes, i.e., an uint32_t)
  uint32_t nr;
  input_file.read(reinterpret_cast<char*>(&nr), sizeof(uint32_t));
  num_rows = (size_t)nr;

  // Read the degree (fixed degree)
  uint8_t edges_per_vertex;
  input_file.read(reinterpret_cast<char*>(&edges_per_vertex), sizeof(uint8_t));
  num_cols = (size_t)edges_per_vertex + 1;

  /* storing many things together, single I/O */
  // feature_byte_size: (uint16_t) number of bytes in the representation, D*sizeof(data_t), assuming float
  // neighbors: (uint32_t) the labels for the neighbors, contains edges_per_vertex values
  // weights: (float) the edge weights for the neighbors, contains edges_per_vertex values
  // label: (uint32_t) the label of the vertex
  size_t feature_byte_size = dimension * sizeof(float);
  // uint32_t byte_size_per_vertex = uint32_t(feature_byte_size) + uint32_t(edges_per_vertex) * (sizeof(uint32_t) +
  // sizeof(float)) + sizeof(uint32_t);

  /* first, read the labels to get external ids, ignore the rest */
  std::vector<uint32_t> vec_labels(num_rows);
  /* iterate through all points */
  for (size_t i = 0; i < num_rows; i++) {
    // skip the data feature vector, neighbors and weights
    input_file.seekg(feature_byte_size + edges_per_vertex * (sizeof(uint32_t) + sizeof(float)), std::ios::cur);

    /* read the label */
    input_file.read(reinterpret_cast<char*>(&vec_labels[i]), sizeof(uint32_t));
  }

  // Try to allocate space
  try {
    graph = new uint[num_rows * num_cols];
  } catch (const std::bad_alloc& e) {
    throw std::runtime_error("Allocation failed, num_bytes = " + std::to_string(num_rows * num_cols * sizeof(uint)));
  }

  /* return back to the beginning */
  input_file.seekg(sizeof(uint8_t) + sizeof(uint16_t) + sizeof(uint32_t) + sizeof(uint8_t), std::ios::beg);

  /* iterate through all points */
  for (size_t i = 0; i < num_rows; i++) {
    uint32_t ext_i = vec_labels[i];

    // skip the data feature vector
    input_file.seekg(feature_byte_size, std::ios::cur);

    // read the neighbors (internal ids)
    std::vector<uint32_t> tmp(edges_per_vertex);
    input_file.read(reinterpret_cast<char*>(tmp.data()), edges_per_vertex * sizeof(uint32_t));

    /* convert to the external labels */
    graph[ext_i * num_cols] = uint32_t(edges_per_vertex);
    for (size_t j = 0; j < edges_per_vertex; j++) {
      uint32_t neighbor_internal_id = tmp[j];
      graph[ext_i * num_cols + 1 + j] = vec_labels[neighbor_internal_id];
    }

    /* skip the edge weights and label */
    input_file.seekg(edges_per_vertex * sizeof(float) + sizeof(uint32_t), std::ios::cur);
  }

  input_file.close();
  return;
};  // fn load_graph_parlaynn




/* load an array of uint */
void load_array(std::string path, std::vector<uint>& array) {
  std::ifstream input_file(path, std::ios::binary);
  if (!input_file.is_open()) {
    throw std::runtime_error("Unable to open file: " + path);
  }

  // Read the num rows (first 4 bytes, i.e., an uint32_t)
  uint32_t num_elements;
  input_file.read(reinterpret_cast<char*>(&num_elements), sizeof(uint32_t));

  // Write all the vectors to file
  array.resize(num_elements);
  input_file.read(reinterpret_cast<char*>(array.data()), num_elements * sizeof(uint));
  input_file.close();
  return;
}



/* save an array of uint */
void save_array(std::string path, const std::vector<uint>& array) {
  std::ofstream output_file(path, std::ios::binary);
  if (!output_file.is_open()) {
    throw std::runtime_error("Unable to open file: " + path);
  }

  // Write the num rows (first 4 bytes, i.e., an uint32_t)
  uint32_t num_elements = (uint32_t) array.size();
  output_file.write(reinterpret_cast<char*>(&num_elements), sizeof(uint32_t));

  // Write all the vectors to file
  output_file.write(reinterpret_cast<const char*>(array.data()), num_elements * sizeof(uint));
  output_file.close();
  return;
}




};  // namespace graphs