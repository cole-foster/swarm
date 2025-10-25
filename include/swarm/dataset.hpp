#pragma once
///@file dataset.hpp
///@author Cole Foster (cole_foster@brown.edu)
///@brief
///@version 0.1
///@date 2025-10-22
///
///@copyright Copyright (c) 2025

#include <string>
#include <vector>

#include "common.hpp"
#include "distances.hpp"

namespace swarm {

// class to own the dataset pointer
class Dataset {
 public:
  Dataset() {};
  Dataset(std::string dataset_name, std::string path) { load(dataset_name, path); }
  Dataset(data_t* data, size_t dataset_size, size_t dimension, std::string distance_type);
  ~Dataset() { clear(); }

  // clear all data
  void clear() {
    if (data_) {
      delete[] data_;
      data_ = nullptr;
    }
    if (space_) {
      delete space_;
      space_ = nullptr;
    }
    dimension_ = 0;
    dataset_size_ = 0;
    dataset_name_ = "";
    distance_type_ = "";
  }

  // load a specific dataset from file
  void load(std::string dataset_name, std::string path);

  // print information on the dataset
  inline void print_info() const {
    printf("Dataset Information\n");
    printf(" * dataset: %s\n", dataset_name_.c_str());
    printf(" * dimension: %u\n", (uint)dimension_);
    printf(" * dataset_size: %u\n", (uint)dataset_size_);
  }

  // compute distances
  float compute_distance(index_t index1, index_t index2) const;
  float compute_distance(index_t index1, const data_t* index2_ptr) const;
  float compute_distance(const data_t* index1_ptr, index_t index2) const;
  float compute_distance(const data_t* index1_ptr, const data_t* index2_ptr) const;

  // getters
  std::vector<data_t> get_index_data(index_t index) const;
  const data_t* get_index_data_ptr(index_t index) const;
  inline size_t get_dataset_size() const { return dataset_size_; }
  inline size_t get_dimension() const { return dimension_; }

 private:
  data_t* data_{nullptr};  // owning view of the dataset
  size_t dataset_size_{0};
  size_t dimension_{0};
  std::string dataset_name_{""};
  std::string distance_type_{""};

  // distance measure
  distances::SpaceInterface<float>* space_{nullptr};
  DISTFUNC<float> dist_func_;
  void* dist_func_param_{nullptr};
  void init_distance();

  inline data_t* get_data_by_index(index_t index) const { return (data_ + index * dimension_); }

};  // class Dataset
};  // namespace swarm
