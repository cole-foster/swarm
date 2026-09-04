#pragma once
///@file util.hpp
///@author Cole Foster (cole_foster@brown.edu)
///@brief 
///@version 0.1
///@date 2025-10-22
///
///@copyright Copyright (c) 2025
///

#include <swarm/common.hpp>

#include <cstddef>
#include <filesystem>
#include <string>
#include <vector>


namespace swarm {

namespace utils {

// check if a file exists
inline bool file_exists(const std::string& str) {
    return std::filesystem::exists(str);
}

inline std::string get_filename(const std::string& str) {
  std::filesystem::path p(str);
  return p.filename().string();
}

// functions for loading datasets/queries
void load_dataset_i8bin(std::string path, data_t*& data, size_t& dataset_size, size_t& dimension);

// functions for loading graphs
void load_graph_fixed_degree(std::string path, index_t*& graph, size_t& num_rows, size_t& num_cols);
void save_graph_fixed_degree(std::string path, index_t*& graph, size_t num_rows, size_t num_cols);

// functions for loading custom graphs
void load_graph_hnsw(std::string path, index_t*& graph, size_t& num_rows, size_t& num_cols);

// functions for loading the ground truth
void load_groundtruth(const std::string& filename, size_t& k, std::vector<std::vector<uint32_t>>& neighbors,
                      std::vector<std::vector<float>>& distances);


}

}; // namespace swarm
