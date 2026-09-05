///@file dataset.cpp
///@author Cole Foster (cole_foster@brown.edu)
///@brief Non-owning base-vector dataset view

#include <swarm/dataset.hpp>

#include <cstring>

namespace swarm {

Dataset::Dataset(const data_t* data, size_t dataset_size, size_t dimension,
                 DistanceType distance_type)
    : data_(data),
      dataset_size_(dataset_size),
      dimension_(dimension),
      distance_type_(distance_type) {
  if (!data_) throw std::invalid_argument("Dataset data pointer is null");
  if (dataset_size_ == 0) {
    throw std::invalid_argument("Dataset size must be greater than zero");
  }
  if (dimension_ == 0) {
    throw std::invalid_argument("Dataset dimension must be greater than zero");
  }
  if (distance_type_ != DistanceType::L2 &&
      distance_type_ != DistanceType::IP) {
    throw std::invalid_argument("Unknown distance type: " +
                                to_string(distance_type_));
  }
}

float Dataset::compute_distance(index_t first, index_t second) const {
  assert(first < dataset_size_);
  assert(second < dataset_size_);
  return compute_distance(get_data_by_index(first), get_data_by_index(second));
}

float Dataset::compute_distance(index_t first, const data_t* second) const {
  assert(first < dataset_size_);
  return compute_distance(get_data_by_index(first), second);
}

float Dataset::compute_distance(const data_t* first, index_t second) const {
  assert(second < dataset_size_);
  return compute_distance(first, get_data_by_index(second));
}

float Dataset::compute_distance(const data_t* first,
                                const data_t* second) const {
  assert(first);
  assert(second);
  switch (distance_type_) {
    case DistanceType::L2:
      return distances::distance<DistanceType::L2>(first, second, dimension_);
    case DistanceType::IP:
      return distances::distance<DistanceType::IP>(first, second, dimension_);
    default:
      throw std::runtime_error("Dataset has no valid distance type");
  }
}

std::vector<data_t> Dataset::get_index_data(index_t index) const {
  if (!data_) throw std::runtime_error("No dataset defined");
  if (index >= dataset_size_) {
    throw std::out_of_range("Dataset index is out of range: " +
                            std::to_string(index));
  }
  const data_t* pointer = get_data_by_index(index);
  std::vector<data_t> vector(dimension_);
  std::memcpy(vector.data(), pointer, dimension_ * sizeof(data_t));
  return vector;
}

const data_t* Dataset::get_index_data_ptr(index_t index) const {
  if (!data_) throw std::runtime_error("No dataset defined");
  if (index >= dataset_size_) {
    throw std::out_of_range("Dataset index is out of range: " +
                            std::to_string(index));
  }
  return get_data_by_index(index);
}

}  // namespace swarm
