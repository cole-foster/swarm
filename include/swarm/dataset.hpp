#pragma once
///@file dataset.hpp
///@author Cole Foster (cole_foster@brown.edu)
///@brief
///@version 0.1
///@date 2025-10-22
///
///@copyright Copyright (c) 2025

#include "common.hpp"
#include "distances.hpp"

#include <string>
#include <memory>

namespace swarm {

// class to own the dataset pointer
class Dataset {
 public:

  Dataset() {};
  Dataset(std::string dataset_name, std::string path) {
    load(dataset_name, path);
  }
  Dataset(data_t* data, size_t dimension, size_t dataset_size, DistanceType distance_type);
  ~Dataset() {
    if (data_) {
      delete[] data_;
    }
  }

  void load(std::string dataset_name, std::string path);
  void print_info() const {
    printf("Dataset Information\n");
    printf(" * dataset: %s\n", dataset_name_.c_str());
    printf(" * dimension: %u\n", (uint) dimension_);
    printf(" * dataset_size: %u\n", (uint) dataset_size_);
  }

 private:
  data_t* data_{nullptr};
  size_t dimension_{0};
  size_t dataset_size_{0};
  std::string dataset_name_{""};
  DistanceType distance_type_{DistanceType::L2};
};  // class Dataset

}  // namespace swarm
