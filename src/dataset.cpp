///@file dataset.cpp
///@author Cole Foster (cole_foster@brown.edu)
///@brief 
///@version 0.1
///@date 2025-10-22
///
///@copyright Copyright (c) 2025
///

#include "dataset.hpp"
#include "utils.hpp"

#include <cstring>


namespace swarm {

// function to load the MS SPACEV 1M dataset
void load_MSSPACEV1M(std::string path, data_t*& data, size_t& dimension, size_t& dataset_size) {
    read_i8bin(path, data, dimension, dataset_size);
}

// 
Dataset::Dataset(data_t* data, size_t dimension, size_t dataset_size, DistanceType distance_type):
    dimension_(dimension), dataset_size_(dataset_size), distance_type_(distance_type) {

    dataset_name_ = "given";

    try {
        data_ = new data_t[dataset_size_ * dimension_];
    } catch (const std::bad_alloc& e) {
        throw std::runtime_error("Allocation failed, num_bytes = " + std::to_string(dataset_size_ * dimension_ * sizeof(data_t)));
    }

    std::memcpy(data_, data, dataset_size_*dimension_*sizeof(data_t));
}

/// 
void Dataset::load(std::string dataset_name, std::string path) {
    if (data_) delete[] data_;

    dataset_name_ = dataset_name;
    if (dataset_name_ == "MSSPACEV1M") {
        dimension_ = 100;
        dataset_size_ = 1'000'000;
        distance_type_ = DistanceType::L2;
        load_MSSPACEV1M(path, data_, dimension_, dataset_size_);
    } else {
        printf("Unknown dataset specified: ");
    }
}

} // namespace swarm