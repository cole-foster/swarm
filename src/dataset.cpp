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

// Constructor, for copying the dataset
Dataset::Dataset(data_t* data, size_t dimension, size_t dataset_size, std::string distance_type):
    dimension_(dimension), dataset_size_(dataset_size), distance_type_(distance_type) {
    dataset_name_ = "given";
    try {
        data_ = new data_t[dataset_size_ * dimension_];
    } catch (const std::bad_alloc& e) {
        throw std::runtime_error("Allocation failed, num_bytes = " + std::to_string(dataset_size_ * dimension_ * sizeof(data_t)));
    }
    std::memcpy(data_, data, dataset_size_*dimension_*sizeof(data_t));
    init_distance(); // init the space
}

// Loading the dataset, setting the variables
void Dataset::load(std::string dataset_name, std::string path) {
    if (data_) delete[] data_;

    dataset_name_ = dataset_name;
    if (dataset_name_ == "MSSPACEV1M") {
        dimension_ = 100;
        dataset_size_ = 1'000'000;
        distance_type_ = "L2";
        read_i8bin(path, data_, dimension_, dataset_size_);
    } else {
        throw std::runtime_error("Unknown dataset_name specified: " + dataset_name_);
    }
    init_distance(); // init the space
}

void Dataset::init_distance() {
    if (distance_type_ == "L2") {
        space_ = new distances::L2Space(dimension_);
    } else if (distance_type_ == "IP") {
        space_ = new distances::InnerProductSpace(dimension_);
    } else {
        throw std::runtime_error("Unknown distance_type specified: " + distance_type_);
    }
    dist_func_ = space_->get_dist_func();
    dist_func_param_ = space_->get_dist_func_param();
    size_t size_element_data = space_->get_data_size();
    if (size_element_data != dimension_ * sizeof(data_t)) {
        throw std::runtime_error("error on mismatch of datasize");
    }
}

} // namespace swarm