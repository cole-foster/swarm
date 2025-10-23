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


// read a file in i8bin format
//  num_rows (uint32_t), num_columns (uint32_t), values (int8_t)
void read_dataset_i8bin(std::string path, data_t*& data, size_t& dataset_size, size_t& dimension) {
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



// read a file in u32bin format
//  num_rows (uint32_t), num_columns (uint32_t), values (uint32_t)
void read_graph_u32bin(std::string path, index_t*& graph, size_t& dataset_size, size_t& degree)  {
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
    // if (degree != expected_degree) {
    //     throw std::runtime_error("degree different than expected: " + std::to_string(degree));
    // }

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

    // Read all the vectors, converting uint32_t to data_t
    std::vector<uint32_t> temp_vec(degree);
    for (size_t i = 0; i < dataset_size; ++i) {
        input_file.read(reinterpret_cast<char*>(temp_vec.data()), degree * sizeof(uint32_t));
        for (size_t d = 0; d < degree; d++) {
            graph[i * degree + d] = static_cast<data_t>(temp_vec[d]);
        }
    }

    input_file.close();
    return;
}



}; // namespace swarm