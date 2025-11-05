///@file start-nodes.cpp
///@author Cole Foster (cole_foster@brown.edu)
///@brief 
///@version 0.1
///@date 2025-11-05
///
///@copyright Copyright (c) 2025
///

#include <swarm/start-nodes.hpp>

#include <stdlib.h>

namespace swarm {

// select random nodes
std::vector<index_t> StartNodes::select_random(size_t num_starts, size_t seed) {
    std::vector<index_t> nodes;
    srand(seed);
    for (size_t i = 0; i < num_starts; i++) {
        nodes.push_back(rand() % dataset_size_);
    }
    return nodes;
}




} // namespace swarm
