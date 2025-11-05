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

// MARK: DistanceType
enum struct DistanceType { invalid, L2, IP };  // enum struct DistanceType
inline std::string to_string(DistanceType val) {
  switch (val) {
    case DistanceType::L2:
      return "L2";
    case DistanceType::IP:
      return "IP";
    default:
      return "invalid";
  }
}
inline DistanceType to_DistanceType(const std::string& str) {
  if (str == "L2") {
    return DistanceType::L2;
  } else if (str == "IP") {
    return DistanceType::IP;
  } else {
    return DistanceType::invalid;
  }
}

// MARK: DatasetName
enum struct DatasetName { invalid, Given, MSSPACEV1M, MSSPACEV10M };  // struct DatasetName
inline std::string to_string(DatasetName val) {
  switch (val) {
    case DatasetName::Given:
      return "Given";
    case DatasetName::MSSPACEV1M:
      return "MSSPACEV1M";
    case DatasetName::MSSPACEV10M:
      return "MSSPACEV10M";
    default:
      return "invalid";
  }
}
inline DatasetName to_DatasetName(const std::string& str) {
  if (str == "Given") {
    return DatasetName::Given;
  } else if (str == "MSSPACEV1M") {
    return DatasetName::MSSPACEV1M;
  } else if (str == "MSSPACEV10M") {
    return DatasetName::MSSPACEV10M;
  } else {
    return DatasetName::invalid;
  }
}

// MARK: Dataset
// class to own the dataset pointer
class Dataset {
 public:
  Dataset() {};
  Dataset(DatasetName dataset_name, std::string path) { load(dataset_name, path); }
  Dataset(data_t* data, size_t dataset_size, size_t dimension, DistanceType distance_type);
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
    dataset_name_ = DatasetName::invalid;
    distance_type_ = DistanceType::L2;
  }

  // load a specific dataset from file
  void load(DatasetName dataset_name, std::string path);

  // print information on the dataset
  inline void print_info() const {
    printf("Dataset Information\n");
    printf(" * dataset: %s\n", to_string(dataset_name_).c_str());
    printf(" * dimension: %u\n", (uint)dimension_);
    printf(" * dataset_size: %u\n", (uint)dataset_size_);
    printf(" * distance metric: %s\n", to_string(distance_type_).c_str());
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
  inline DatasetName get_dataset_name() const { return dataset_name_; }
  inline size_t get_dimension() const { return dimension_; }

 private:
  data_t* data_{nullptr};  // owning view of the dataset
  size_t dataset_size_{0};
  size_t dimension_{0};
  DatasetName dataset_name_{DatasetName::invalid};
  DistanceType distance_type_{DistanceType::invalid};

  // distance measure
  distances::SpaceInterface<float>* space_{nullptr};
  DISTFUNC<float> dist_func_;
  void* dist_func_param_{nullptr};
  void init_distance();

  inline data_t* get_data_by_index(index_t index) const { return (data_ + index * dimension_); }

};  // class Dataset
};  // namespace swarm
