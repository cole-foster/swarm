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
#include <vector>

namespace swarm {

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
    dataset_size = (size_t) num_rows;
    if (dataset_size != expected_dataset_size) {
        throw std::runtime_error("dataset_size different than expected: " + std::to_string(dataset_size));
    }

    // Read the num cols (first 4 bytes, i.e., an uint32_t)
    uint32_t num_cols;
    input_file.read(reinterpret_cast<char*>(&num_cols), sizeof(uint32_t));
    dimension = (size_t) num_cols;
    if (dimension != expected_dimension) {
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
        throw std::runtime_error("Allocation failed, num_bytes = " + std::to_string(dataset_size * dimension * sizeof(data_t)));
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
// read a graph, stored in u32bin format
//  num_rows (uint32_t), num_columns (uint32_t), values (uint32_t/index_t)
void load_graph(std::string path, index_t*& graph, size_t& dataset_size, size_t& degree)  {
    size_t expected_dataset_size = dataset_size;

    // Open the file
    std::ifstream input_file(path, std::ios::binary);
    if (!input_file.is_open()) {
        throw std::runtime_error("Unable to open file: " + path);
    }

    // Read the num rows (first 4 bytes, i.e., an uint32_t)
    uint32_t num_rows;
    input_file.read(reinterpret_cast<char*>(&num_rows), sizeof(uint32_t));
    dataset_size = (size_t) num_rows;
    if (dataset_size != expected_dataset_size) {
        throw std::runtime_error("dataset_size different than expected: " + std::to_string(dataset_size));
    }

    // Read the num cols (first 4 bytes, i.e., an uint32_t)
    uint32_t num_cols;
    input_file.read(reinterpret_cast<char*>(&num_cols), sizeof(uint32_t));
    degree = (size_t) num_cols;

    // Get the file size to determine how many vectors are in the file
    input_file.seekg(0, std::ios::end);
    size_t file_size = input_file.tellg();
    input_file.seekg(2 * sizeof(uint32_t), std::ios::beg);  // Go back to just after the rows/cols
    if (dataset_size != (file_size) / (degree * sizeof(uint32_t))) {
        throw std::runtime_error("file size does not match num_rows / num_cols / data type");
    }

    // Try to allocate space
    try {
        graph = new index_t[dataset_size * degree];
    } catch (const std::bad_alloc& e) {
        throw std::runtime_error("Allocation failed, num_bytes = " + std::to_string(dataset_size * degree * sizeof(index_t)));
    }

    // Read all the vectors
    input_file.read(reinterpret_cast<char*>(graph), dataset_size * degree * sizeof(index_t));

    // Close the file
    input_file.close();
    return;
}


// MARK: SAVE GRAPH
// read a graph, stored in u32bin format
//  num_rows (uint32_t), num_columns (uint32_t), values (uint32_t/index_t)
void save_graph(std::string path, index_t*& graph, size_t dataset_size, size_t degree)  {

    // Open the file for writing
    std::ofstream output_file(path, std::ios::binary);
    if (!output_file.is_open()) {
        throw std::runtime_error("Unable to open file: " + path);
    }

    // Write the num rows (first 4 bytes, i.e., an uint32_t)
    uint32_t num_rows = (uint32_t) dataset_size;
    output_file.write(reinterpret_cast<char*>(&num_rows), sizeof(uint32_t));

    // Write the num cols (first 4 bytes, i.e., an uint32_t)
    uint32_t num_cols = (uint32_t) degree;
    output_file.write(reinterpret_cast<char*>(&num_cols), sizeof(uint32_t));

    // Write all the vectors to file
    output_file.write(reinterpret_cast<char*>(graph), dataset_size * degree * sizeof(index_t));

    // Close the file
    output_file.close();
    return;
}


}; // namespace swarm