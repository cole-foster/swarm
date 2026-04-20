///@file dataset.cpp
///@author Cole Foster (cole_foster@brown.edu)
///@brief
///@version 0.1
///@date 2025-10-22
///
///@copyright Copyright (c) 2025
///

#include <swarm/dataset.hpp>
#include <swarm/utils.hpp>

#include <cstring>
#include <memory>


namespace swarm {


/* Constructor, for initializing the dataset (and later adding points) */
// Dataset::Dataset(size_t dataset_size, size_t dimension, DistanceType distance_type)
//     : dataset_size_(dataset_size), dimension_(dimension), distance_type_(distance_type) {
  
//   /* init the dataset*/
//   try {
//     data_ = new data_t[dataset_size_ * dimension_];
//   } catch (const std::bad_alloc& e) {
//     throw std::runtime_error("Allocation failed, num_bytes = " + std::to_string(dataset_size_ * dimension_ * sizeof(data_t)));
//   }
//   init_distance();  // init the space
// }

/* Constructor, for copying the dataset */
Dataset::Dataset(const data_t* data, size_t dataset_size, size_t dimension, DistanceType distance_type)
    : dataset_size_(dataset_size), dimension_(dimension), distance_type_(distance_type) {

  // /* init the dataset*/
  // try {
  //   data_ = new data_t[dataset_size_ * dimension_];
  // } catch (const std::bad_alloc& e) {
  //   throw std::runtime_error("Allocation failed, num_bytes = " +
  //                            std::to_string(dataset_size_ * dimension_ * sizeof(data_t)));
  // }

  /* copy the dataset */
  // std::memcpy(data_, data, dataset_size_ * dimension_ * sizeof(data_t));
  data_ = data;
  init_distance();  // init the space
}

/* add this point to the initialized dataset */
// void Dataset::add_point(index_t index, const data_t* ptr) {
//   if (!data_) throw std::runtime_error("No dataset defined!\n");
//   if (index >= dataset_size_) throw std::runtime_error("Element index out of bounds: " + std::to_string(index));
//   std::memcpy(data_ + index*dimension_, ptr, dimension_*sizeof(data_t));
// }

/* add this */
void Dataset::init_distance() {
  if (distance_type_ == DistanceType::L2) {
    space_ = new distances::L2Space(dimension_);
  } else if (distance_type_ == DistanceType::IP) {
    space_ = new distances::InnerProductSpace(dimension_);
  } else {
    throw std::runtime_error("Unknown distance_type specified: " + to_string(distance_type_));
  }
  dist_func_ = space_->get_dist_func();
  dist_func_param_ = space_->get_dist_func_param();
  size_t size_element_data = space_->get_data_size();
  if (size_element_data != dimension_ * sizeof(data_t)) {
    throw std::runtime_error("error on mismatch of datasize");
  }
}

// between members of the dataset
float Dataset::compute_distance(index_t index1, index_t index2) const {
  assert(space_);
  assert(index1 < dataset_size_);
  assert(index2 < dataset_size_);
  return dist_func_(get_data_by_index(index1), get_data_by_index(index2), dist_func_param_);
}
float Dataset::compute_distance(index_t index1, const data_t* index2_ptr) const {
  assert(space_);
  assert(index1 < dataset_size_);
  return dist_func_(get_data_by_index(index1), index2_ptr, dist_func_param_);
}
float Dataset::compute_distance(const data_t* index1_ptr, index_t index2) const {
  assert(space_);
  assert(index2 < dataset_size_);
  return dist_func_(index1_ptr, get_data_by_index(index2), dist_func_param_);
}
float Dataset::compute_distance(const data_t* index1_ptr, const data_t* index2_ptr) const {
  assert(space_);
  return dist_func_(index1_ptr, index2_ptr, dist_func_param_);
}

std::vector<data_t> Dataset::get_index_data(index_t index) const {
  if (!data_) throw std::runtime_error("No dataset defined!\n");
  if (index >= dataset_size_) throw std::runtime_error("Element of requested data out of bounds: " + std::to_string(index));
  const data_t* ptr = get_data_by_index(index);
  std::vector<data_t> vec(dimension_);
  std::memcpy(vec.data(), ptr, dimension_ * sizeof(data_t));
  return vec;
}

const data_t* Dataset::get_index_data_ptr(index_t index) const {
  if (!data_) throw std::runtime_error("No dataset defined!\n");
  if (index >= dataset_size_) throw std::runtime_error("Element of requested data out of bounds: " + std::to_string(index));
  return get_data_by_index(index);
}

}  // namespace swarm