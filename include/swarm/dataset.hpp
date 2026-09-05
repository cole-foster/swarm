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

#include <swarm/common.hpp>
#include <swarm/distances.hpp>

namespace swarm {

// MARK: Dataset
// Non-owning search view of a base-vector matrix.
class Dataset {
 public:
  Dataset() = default;
  Dataset(const data_t* data, size_t dataset_size, size_t dimension, DistanceType distance_type);
  ~Dataset() = default;

  // clear all data
  void clear() {
    data_ = nullptr;
    dimension_ = 0;
    dataset_size_ = 0;
    distance_type_ = DistanceType::invalid;
  }

  /* add/update the point representation */
  // void add_point(index_t index, const data_t* ptr);

  // print information on the dataset
  inline void print_info() const {
    printf("Dataset Information\n");
    printf(" * dimension: %lu\n", dimension_);
    printf(" * dataset_size: %lu\n", dataset_size_);
    printf(" * distance metric: %s\n", to_string(distance_type_).c_str());
  }

  // compute distances
  float compute_distance(index_t index1, index_t index2) const;
  float compute_distance(index_t index1, const data_t* index2_ptr) const;
  float compute_distance(const data_t* index1_ptr, index_t index2) const;
  float compute_distance(const data_t* index1_ptr, const data_t* index2_ptr) const;

  template <DistanceType Metric>
  inline float compute_distance(const data_t* query, index_t index) const {
    assert(query);
    assert(index < dataset_size_);
    return distances::distance<Metric>(query, get_data_by_index(index),
                                       dimension_);
  }

  // getters
  std::vector<data_t> get_index_data(index_t index) const;
  const data_t* get_index_data_ptr(index_t index) const;
  inline size_t get_dataset_size() const { return dataset_size_; }
  inline size_t get_dimension() const { return dimension_; }
  inline DistanceType get_distance_type() const { return distance_type_; }

 private:
  const data_t* data_{nullptr};  // non-owning
  size_t dataset_size_{0};
  size_t dimension_{0};
  DistanceType distance_type_{DistanceType::invalid};

  inline const data_t* get_data_by_index(index_t index) const { return (data_ + index * dimension_); }

};  // class Dataset
};  // namespace swarm
