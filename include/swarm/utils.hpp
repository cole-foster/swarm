#pragma once
///@file util.hpp
///@author Cole Foster (cole_foster@brown.edu)
///@brief 
///@version 0.1
///@date 2025-10-22
///
///@copyright Copyright (c) 2025
///

#include "common.hpp"
#include <cstddef>
#include <string>


namespace swarm {


// functions for loading datasets
void load_dataset_i8bin(std::string path, data_t*& data, size_t& dataset_size, size_t& dimension);


// functions for loading graphs
void load_graph_fixed_degree(std::string path, index_t*& graph, size_t& dataset_size, size_t& degree);
void save_graph_fixed_degree(std::string path, index_t*& graph, size_t dataset_size, size_t degree);








}; // namespace swarm