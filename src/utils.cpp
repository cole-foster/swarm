///@file utils.cpp
///@author Cole Foster (cole_foster@brown.edu)
///@brief
///@version 0.1
///@date 2025-10-22
///
///@copyright Copyright (c) 2025
///
///

#include <swarm/utils.hpp>

#include <fstream>

namespace swarm {
namespace utils {

// MARK: LOAD DATASET
// load a dataset file in i8bin format
//  num_rows (uint32_t), num_columns (uint32_t), values (int8_t)
void load_dataset_i8bin(std::string path, data_t*& data, size_t& dataset_size, size_t& dimension) {
  size_t expected_dataset_size = dataset_size;
  size_t expected_dimension = dimension;

  // Open the file
  std::ifstream input_file(path, std::ios::binary);
  if (!input_file.is_open()) {
    throw std::runtime_error("Unable to open file: " + path);
  }

  // Read the num rows (first 4 bytes, i.e., an uint32_t)
  uint32_t num_rows;
  input_file.read(reinterpret_cast<char*>(&num_rows), sizeof(uint32_t));
  dataset_size = (size_t)num_rows;
  if (expected_dataset_size > 0 && dataset_size != expected_dataset_size) {
    throw std::runtime_error("dataset_size different than expected: " + std::to_string(dataset_size));
  }

  // Read the num cols (first 4 bytes, i.e., an uint32_t)
  uint32_t num_cols;
  input_file.read(reinterpret_cast<char*>(&num_cols), sizeof(uint32_t));
  dimension = (size_t)num_cols;
  if (expected_dimension > 0 && dimension != expected_dimension) {
    throw std::runtime_error("dimension different than expected: " + std::to_string(dimension));
  }

  // Get the file size to determine how many vectors are in the file
  input_file.seekg(0, std::ios::end);
  size_t file_size = input_file.tellg();
  input_file.seekg(2 * sizeof(uint32_t), std::ios::beg);  // Go back to just after the rows/cols
  if (dataset_size != (file_size) / (dimension * sizeof(int8_t))) {
    throw std::runtime_error("file size does not match num_rows / num_cols / data type");
  }

  // Try to allocate space
  try {
    data = new data_t[dataset_size * dimension];
  } catch (const std::bad_alloc& e) {
    throw std::runtime_error("Allocation failed, num_bytes = " +
                             std::to_string(dataset_size * dimension * sizeof(data_t)));
  }

  // Read all the vectors, converting int8_t to data_t
  std::vector<int8_t> temp_vec(dimension);
  for (size_t i = 0; i < dataset_size; ++i) {
    input_file.read(reinterpret_cast<char*>(temp_vec.data()), dimension * sizeof(int8_t));
    for (size_t d = 0; d < dimension; d++) {
      data[i * dimension + d] = static_cast<data_t>(temp_vec[d]);
    }
  }

  input_file.close();
  return;
}

// MARK: LOAD GRAPH
//  load the graph, stored in u32bin format. linked list format, so num_cols = degree + 1
//  num_rows (uint32_t), num_columns (uint32_t), values (uint32_t/index_t)
void load_graph_fixed_degree(std::string path, index_t*& graph, size_t& num_rows, size_t& num_cols) {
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
    graph = new index_t[num_rows * num_cols];
  } catch (const std::bad_alloc& e) {
    throw std::runtime_error("Allocation failed, num_bytes = " + std::to_string(num_rows * num_cols * sizeof(index_t)));
  }

  // Read all the vectors
  input_file.read(reinterpret_cast<char*>(graph), num_rows * num_cols * sizeof(index_t));

  // Close the file
  input_file.close();
  return;
}

// MARK: SAVE GRAPH
// save the graph, stored in u32bin format. linked list format, so num_cols = degree + 1
// num_rows (uint32_t), num_columns (uint32_t), values (uint32_t/index_t)
void save_graph_fixed_degree(std::string path, index_t*& graph, size_t num_rows, size_t num_cols) {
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
  output_file.write(reinterpret_cast<char*>(graph), num_rows * num_cols * sizeof(index_t));

  // Close the file
  output_file.close();
  return;
}

// MARK: GT

void load_groundtruth(const std::string& filename, size_t& k, std::vector<std::vector<uint32_t>>& neighbors,
                      std::vector<std::vector<float>>& distances) {
  std::ifstream input_file(filename, std::ios::binary);
  if (!input_file.is_open()) {
    throw std::runtime_error("Unable to open file: " + filename);
  }

  // Read the num rows, testset_size (first 4 bytes, i.e., an uint32_t)
  uint32_t num_rows;
  input_file.read(reinterpret_cast<char*>(&num_rows), sizeof(uint32_t));

  // Read the num cols, k (first 4 bytes, i.e., an uint32_t)
  uint32_t num_cols;
  input_file.read(reinterpret_cast<char*>(&num_cols), sizeof(uint32_t));
  k = (size_t)num_cols;

  // Get the file size to determine how many vectors are in the file
  {
    input_file.seekg(0, std::ios::end);
    size_t file_size = input_file.tellg();
    input_file.seekg(2 * sizeof(uint32_t), std::ios::beg);  // Go back to just after rows/cols
    size_t ideal_file_size =
        (size_t)num_rows * (size_t)num_cols * (sizeof(float) + sizeof(uint32_t));  // index + distance
    if (file_size - 2 * sizeof(uint32_t) != ideal_file_size) {
      throw std::runtime_error("Incorrect num vectors / filesize");
    }
  }

  // Create a container for the vectors
  neighbors.resize(num_rows, std::vector<uint32_t>(k));
  distances.resize(num_rows, std::vector<float>(k));

  // Read all the neighbor ids
  for (uint32_t i = 0; i < (uint32_t)num_rows; i++) {
    input_file.read(reinterpret_cast<char*>(neighbors[i].data()), k * sizeof(uint32_t));
  }

  // Read all the neighbor distances
  for (uint32_t i = 0; i < (uint32_t)num_rows; i++) {
    input_file.read(reinterpret_cast<char*>(distances[i].data()), k * sizeof(float));
  }

  input_file.close();
  return;
}

///@brief Loading the graph from hnsw index
/// Details:
///   - Taking the bottom layer links only
///   - Only getting the links, not the dataset points
///   - saving in a linked list form: num_cols = 1 + max_degree
///
///@param path 
///@param graph 
///@param num_rows 
///@param num_cols 
///
void load_graph_hnsw(std::string path, index_t*& graph, size_t& num_rows, size_t& num_cols) {

  // open the file
  std::ifstream input_file(path, std::ios::binary);
  if (!input_file.is_open()) {
    throw std::runtime_error("Unable to open file: " + path);
  }

  // read the values, as done for hnsw
  printf("Loading HNSW Graph\n");
  {
    size_t offsetLevel0_;
    input_file.read((char*) &offsetLevel0_, sizeof(offsetLevel0_));

    size_t max_elements_;
    input_file.read((char*) &max_elements_, sizeof(max_elements_));

    size_t cur_element_count;
    input_file.read((char*) &cur_element_count, sizeof(cur_element_count));
    num_rows = cur_element_count; // number of elements
    printf(" * num_rows = %lu\n", num_rows);

    size_t size_data_per_element_;
    input_file.read((char*) &size_data_per_element_, sizeof(size_data_per_element_));

    size_t label_offset_;
    input_file.read((char*) &label_offset_, sizeof(label_offset_));

    size_t offsetData_;
    input_file.read((char*) &offsetData_, sizeof(offsetData_));

    int maxlevel_;
    input_file.read((char*) &maxlevel_, sizeof(maxlevel_));

    unsigned int enterpoint_node_;
    input_file.read((char*) &enterpoint_node_, sizeof(enterpoint_node_));

    size_t maxM_;
    input_file.read((char*) &maxM_, sizeof(maxM_));

    size_t maxM0_;  // 2*M_
    input_file.read((char*) &maxM0_, sizeof(maxM0_));
    num_cols = 1 + maxM0_; // the linked list size: max of maxM0_ links per element
    printf(" * num_cols = %lu\n", num_cols);

    size_t M_;
    input_file.read((char*) &M_, sizeof(M_));

    double mult_;
    input_file.read((char*) &mult_, sizeof(mult_));

    size_t ef_construction_;
    input_file.read((char*) &ef_construction_, sizeof(ef_construction_));

    // so, our graph has cur_element_count rows and 1+maxM0_ columns
    try {
      graph = new index_t[num_rows * num_cols];
    } catch (const std::bad_alloc& e) {
      throw std::runtime_error("Allocation failed, num_bytes = " + std::to_string(num_rows * num_cols * sizeof(index_t)));
    }

    // size_data_per_element_ = size_links_level0_ + data_size_ + sizeof(size_t);
    // size_links_level0_ = maxM0_ * sizeof(unsigned int) + sizeof(unsigned int);
    // data_size_ = s->get_data_size() which is dimension*sizeof(float), but dimension is unknown

    // the format of data_level0_memory_:
    // - each row of size: size_data_per_element_
    // - store the neighbors linkedlist first, of size size_links_level0_
    // - then store the data vector, of size data_size_
    // - then store the id, of size size_t
    size_t size_links_level0_ = maxM0_ * sizeof(unsigned int) + sizeof(unsigned int);
    size_t bytes_remaining = size_data_per_element_ - size_links_level0_;
    size_t data_size_ = bytes_remaining - sizeof(size_t);

    auto pos_start_data = input_file.tellg(); // to return to

    // start by reading the labels for each point
    std::vector<size_t> label_vec(num_rows);
    for (size_t i = 0; i < num_rows; i++) { // this is internal id
      input_file.seekg(size_links_level0_+data_size_, input_file.cur); // skip neighbors and label

      // read the external label, add to the map
      size_t label;
      input_file.read(reinterpret_cast<char*>(&label), sizeof(label)); 
      label_vec[i] = label;
    }

    // now read the links, converting internal ids to their external labels
    input_file.seekg(pos_start_data, input_file.beg);
    for (size_t i = 0; i < num_rows; i++) { // this is internal id
      size_t external_i = label_vec[i];

      // reading the neighbors linked list (internal id)
      std::vector<unsigned int> tmp_vec(maxM0_+1);
      input_file.read(reinterpret_cast<char*>(tmp_vec.data()), size_links_level0_); 

      // convert to the proper labels
      unsigned int num_neighbors = tmp_vec[0];
      graph[external_i*num_cols] = (index_t) num_neighbors; // size of linked list
      for (unsigned int j = 0; j < num_neighbors; j++) {
        unsigned int internal_neighbor = tmp_vec[j+1];
        graph[external_i*num_cols + j + 1] = (index_t) label_vec[internal_neighbor];
      }

      // skip over the data and the label
      input_file.seekg(bytes_remaining, input_file.cur); 
    }

    // no need to read the links from the upper layer
  }

  input_file.close();
  return;
}; // fn load_graph_hnsw

};  // namespace utils
};  // namespace swarm