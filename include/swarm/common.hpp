#pragma once
///@file common.hpp
///@author Cole Foster (cole_foster@brown.edu)
///@brief 
///@version 0.1
///@date 2025-10-22
///
///@copyright Copyright (c) 2025
///

#define _RECORD_METRICS
// #define _RECORD_THREAD_STATS
// #define _RECORD_REDUNDANCY
#define _PIN_THREADS

#include <cstdint>
#include <stdexcept>
#include <limits>
#include <utility>
#include <cassert>
#include <chrono>


namespace swarm {
    using uint = uint32_t;
    using index_t = uint32_t;
    using data_t = float;
    using tag_t = uint16_t;
    using pair_t = std::pair<float,index_t>;
    using worker_fn_t = void*(*)(void*); // function for threads
    using clock = std::chrono::steady_clock;

    const index_t INVALID_INDEX = std::numeric_limits<index_t>::max();
    const float MAX_FLOAT = std::numeric_limits<float>::max();


    constexpr const uint MAX_CORES = 128;

    constexpr size_t DEFAULT_START_NODE_SEED = 3;









}