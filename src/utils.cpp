///@file utils.cpp
///@author Cole Foster (cole_foster@brown.edu)
///@brief
///@version 0.1
///@date 2025-10-22
///
///@copyright Copyright (c) 2025
///
///

#include "utils.hpp"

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

};  // namespace utils
};  // namespace swarm