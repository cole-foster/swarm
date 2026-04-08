#pragma once
/**
*@file datasets.hpp
*@author Cole Foster (cole_foster@brown.edu)
*@brief Loading datasets for use in similarity search
*@date 2025-11-26
*
*@copyright Copyright (c) 2025
*
*/
#include <sys/stat.h>
#include <algorithm>
#include <cstring>
#include <fstream>
#include <unordered_set>
#include <iostream>
#include <random>
#include <sstream>
#include <typeinfo>
#include <vector>

namespace datasets {

using uint = uint32_t;
inline bool file_exists(std::string filename) {
  struct stat buffer;
  return (stat(filename.c_str(), &buffer) == 0);
}

// MARK: DISTANCES
enum struct DistanceType { NONE, L2, COS, IP };
inline std::string to_string(DistanceType val) {
  switch (val) {
    case DistanceType::L2:
      return "L2";
    case DistanceType::COS:
      return "COS";
    case DistanceType::IP:
      return "IP";
    default:
      return "NONE";
  }
}

template <typename data_t>
float compute_distance_L2(const data_t* vec1, const data_t* vec2, size_t dimension) {
  float dist = 0;
  for (size_t d = 0; d < dimension; d++) {
    float diff = static_cast<float>(vec1[d]) - static_cast<float>(vec2[d]);
    dist += (diff*diff);
  }
  return dist; // std::sqrt(dist);
}

template <typename data_t>
float compute_distance_IP(const data_t* vec1, const data_t* vec2, size_t dimension) {
  float ip = 0;
  for (size_t d = 0; d < dimension; d++) {
    ip += static_cast<float>(vec1[d]) * static_cast<float>(vec2[d]);
  }
  return 1 - ip;
}

template <typename data_t>
float compute_distance_COS(const data_t* vec1, const data_t* vec2, size_t dimension) {
  float sim = 0, mag1 = 0, mag2 = 0;
  for (size_t d = 0; d < dimension; d++) {
    sim += static_cast<float>(vec1[d]) * static_cast<float>(vec2[d]);
    mag1 += static_cast<float>(vec1[d]) * static_cast<float>(vec1[d]);
    mag2 += static_cast<float>(vec2[d]) * static_cast<float>(vec2[d]);
  }
  sim /= (mag1 * mag2);
  return 1 - sim;
}

// MARK: DATASETS
enum struct DatasetName { NONE, MSSPACEV1M, MSSPACEV10M, MSSPACEV100M, DEEP10M, DEEP100M, TEXT2IMAGE1M, TEXT2IMAGE10M, TEXT2IMAGE100M, OPENAIARXIV100K, OPENAIARXIV2M };
inline std::string to_string(DatasetName val) {
  switch (val) {
    case DatasetName::MSSPACEV1M:
      return "MSSPACEV1M";
    case DatasetName::MSSPACEV10M:
      return "MSSPACEV10M";
    case DatasetName::MSSPACEV100M:
      return "MSSPACEV100M";
    case DatasetName::DEEP10M:
      return "DEEP10M";
    case DatasetName::DEEP100M:
      return "DEEP100M";
    case DatasetName::TEXT2IMAGE1M:
      return "TEXT2IMAGE1M";
    case DatasetName::TEXT2IMAGE10M:
      return "TEXT2IMAGE10M";
    case DatasetName::TEXT2IMAGE100M:
      return "TEXT2IMAGE100M";
    case DatasetName::OPENAIARXIV100K:
      return "OPENAIARXIV100K";
    case DatasetName::OPENAIARXIV2M:
      return "OPENAIARXIV2M";
    default:
      return "NONE";
  }
}
inline DatasetName to_DatasetName(const std::string& str) {
  if (str == "MSSPACEV1M") {
    return DatasetName::MSSPACEV1M;
  } else if (str == "MSSPACEV10M") {
    return DatasetName::MSSPACEV10M;
  } else if (str == "MSSPACEV100M") {
    return DatasetName::MSSPACEV100M;
  } else if (str == "DEEP10M") {
    return DatasetName::DEEP10M;
  } else if (str == "DEEP100M") {
    return DatasetName::DEEP100M;
  } else if (str == "TEXT2IMAGE1M") {
    return DatasetName::TEXT2IMAGE1M;
  } else if (str == "TEXT2IMAGE10M") {
    return DatasetName::TEXT2IMAGE10M;
  } else if (str == "TEXT2IMAGE100M") {
    return DatasetName::TEXT2IMAGE100M;
  } else if (str == "OPENAIARXIV100K") {
    return DatasetName::OPENAIARXIV100K;
  } else if (str == "OPENAIARXIV2M") {
    return DatasetName::OPENAIARXIV2M;
  } else {
    return DatasetName::NONE;
  }
}

template <typename data_t>
void load_file_i8bin(std::string path, data_t*& data, size_t& dataset_size, size_t& dimension);
template <typename data_t>
void load_file_u8bin(std::string path, data_t*& data, size_t& dataset_size, size_t& dimension);
template <typename data_t>
void load_file_fbin(std::string path, data_t*& data, size_t& dataset_size, size_t& dimension);
void load_file_groundtruth(const std::string& filename, size_t& k, std::vector<std::vector<uint32_t>>& neighbors,
                      std::vector<std::vector<float>>& distances);






// MARK: DATASET CLASS
/**
 * @brief Class for interacting with dataset from disk
 * 
 * @tparam data_t data type (float, int8_t, uint8_t, ...)
*/
template <typename data_t>
class Dataset {
 private:
  DatasetName dataset_name_{ DatasetName::NONE };
  DistanceType distance_type_{ DistanceType::NONE };

  /* dataset */
  data_t* data_{nullptr};
  size_t dimension_{0};
  size_t dataset_size_{0};

  /* queries */
  data_t* queries_{nullptr};
  size_t num_queries_{0};

  /* ground truth */
  size_t gt_k_{0};
  std::vector<std::vector<uint32_t>> gt_neighbors_{};
  std::vector<std::vector<float>> gt_distances_{};

 public:

  Dataset() {};
  ~Dataset() {
    clear();
  }

  /* clear all data */
  void clear() {
    dataset_name_ = DatasetName::NONE;
    distance_type_ = DistanceType::L2;
    dimension_ = 0;
    if (data_) delete[] data_;
    data_ = nullptr;
    dataset_size_ = 0;
    if (queries_) delete[] queries_;
    queries_ = nullptr;
    num_queries_ = 0;
    gt_k_ = 0;
    gt_neighbors_.clear();
    gt_distances_.clear();
  }

  inline void print_info() const {
    printf("Dataset Information\n");
    printf(" * dataset: %s\n", to_string(dataset_name_).c_str());
    printf(" * dimension: %u\n", (uint)dimension_);
    printf(" * dataset_size: %u\n", (uint)dataset_size_);
    printf(" * distance metric: %s\n", to_string(distance_type_).c_str());
  }

  // MARK: LOAD
  /* Load the dataset */
  void load_dataset(DatasetName dataset_name, std::string path) {
    if (!file_exists(path)) throw std::runtime_error("Given dataset path doesn't exist!\n");
    clear();
    dataset_name_ = dataset_name;
    /* MS SPACEV: 100D */
    if (dataset_name_ == DatasetName::MSSPACEV1M) {
      distance_type_ = DistanceType::L2;
      dataset_size_ = 1'000'000;
      dimension_ = 100;
      load_file_i8bin(path, data_, dataset_size_, dimension_);
    } else if (dataset_name_ == DatasetName::MSSPACEV10M) {
      distance_type_ = DistanceType::L2;
      dataset_size_ = 10'000'000;
      dimension_ = 100;
      load_file_i8bin(path, data_, dataset_size_, dimension_);
    } else if (dataset_name_ == DatasetName::MSSPACEV100M) {
      distance_type_ = DistanceType::L2;
      dataset_size_ = 100'000'000;
      dimension_ = 100;
      load_file_i8bin(path, data_, dataset_size_, dimension_);
    } 
    /* DEEP: 96D */
    else if (dataset_name_ == DatasetName::DEEP10M) {
      distance_type_ = DistanceType::L2;
      dataset_size_ = 10'000'000;
      dimension_ = 96;
      load_file_fbin(path, data_, dataset_size_, dimension_);
    } else if (dataset_name_ == DatasetName::DEEP100M) {
      distance_type_ = DistanceType::L2;
      dataset_size_ = 100'000'000;
      dimension_ = 96;
      load_file_fbin(path, data_, dataset_size_, dimension_);
    } 
    /* Yandex Text2Image: 200D */
    else if (dataset_name_ == DatasetName::TEXT2IMAGE1M) {
      distance_type_ = DistanceType::IP;
      dataset_size_ = 1'000'000;
      dimension_ = 200;
      load_file_fbin(path, data_, dataset_size_, dimension_);
    } else if (dataset_name_ == DatasetName::TEXT2IMAGE10M) {
      distance_type_ = DistanceType::IP;
      dataset_size_ = 10'000'000;
      dimension_ = 200;
      load_file_fbin(path, data_, dataset_size_, dimension_);
    } else if (dataset_name_ == DatasetName::TEXT2IMAGE100M) {
      distance_type_ = DistanceType::IP;
      dataset_size_ = 100'000'000;
      dimension_ = 200;
      load_file_fbin(path, data_, dataset_size_, dimension_);
    } 
    /* OpenAI ArXiv: 1536D */
    else if (dataset_name_ == DatasetName::OPENAIARXIV100K) {
      distance_type_ = DistanceType::L2;
      dataset_size_ = 100'000;
      dimension_ = 1536;
      load_file_fbin(path, data_, dataset_size_, dimension_);
    } else if (dataset_name_ == DatasetName::OPENAIARXIV2M) {
      distance_type_ = DistanceType::L2;
      dataset_size_ = 2'321'096;
      dimension_ = 1536;
      load_file_fbin(path, data_, dataset_size_, dimension_);
    } 
    /* unsupported */
    else {
      printf("Dataset Unrecognized: %s\n", to_string(dataset_name_).c_str());
      exit(0);
    }
    return;
  }

  /* load the queries from file */
  void load_queries(DatasetName dataset_name, std::string path) {
    if (!file_exists(path)) throw std::runtime_error("Given query path doesn't exist!\n");
    if (dataset_name != dataset_name_) return;

    /* MS SPACEV: 100D */
    if (dataset_name_ == DatasetName::MSSPACEV1M) {
      num_queries_ = 0;
      load_file_i8bin(path, queries_, num_queries_, dimension_);
    } else if (dataset_name_ == DatasetName::MSSPACEV10M) {
      num_queries_ = 0;
      load_file_i8bin(path, queries_, num_queries_, dimension_);
    } else if (dataset_name_ == DatasetName::MSSPACEV100M) {
      num_queries_ = 0;
      load_file_i8bin(path, queries_, num_queries_, dimension_);
    } 
    /* DEEP: 96D */
    else if (dataset_name_ == DatasetName::DEEP10M) {
      num_queries_ = 0;
      load_file_fbin(path, queries_, num_queries_, dimension_);
    } else if (dataset_name_ == DatasetName::DEEP100M) {
      num_queries_ = 0;
      load_file_fbin(path, queries_, num_queries_, dimension_);
    } 
    /* Text2Image: 200D */
    else if (dataset_name_ == DatasetName::TEXT2IMAGE1M) {
      num_queries_ = 0;
      load_file_fbin(path, queries_, num_queries_, dimension_);
    } else if (dataset_name_ == DatasetName::TEXT2IMAGE10M) {
      num_queries_ = 0;
      load_file_fbin(path, queries_, num_queries_, dimension_);
    } else if (dataset_name_ == DatasetName::TEXT2IMAGE100M) {
      num_queries_ = 0;
      load_file_fbin(path, queries_, num_queries_, dimension_);
    }
    /* OpenAI ArXiv: 1536D */
    else if (dataset_name_ == DatasetName::OPENAIARXIV100K) {
      num_queries_ = 0;
      load_file_fbin(path, queries_, num_queries_, dimension_);
    } else if (dataset_name_ == DatasetName::OPENAIARXIV2M) {
      num_queries_ = 0;
      load_file_fbin(path, queries_, num_queries_, dimension_);
    } 
    /* unsupported */
    else {
      printf("Dataset Unrecognized: %s\n", to_string(dataset_name).c_str());
      exit(0);
    }
    return;
  }

  /* load groundtruth from file */
  void load_groundtruth(DatasetName dataset_name, std::string path) {
    if (!file_exists(path)) throw std::runtime_error("Given GT path doesn't exist!\n");
    if (dataset_name != dataset_name_) return;

    /* MS SPACEV: 100D */
    if (dataset_name_ == DatasetName::MSSPACEV1M) {
      load_file_groundtruth(path, gt_k_, gt_neighbors_, gt_distances_);
    } else if (dataset_name_ == DatasetName::MSSPACEV10M) {
      load_file_groundtruth(path, gt_k_, gt_neighbors_, gt_distances_);
    } else if (dataset_name_ == DatasetName::MSSPACEV100M) {
      load_file_groundtruth(path, gt_k_, gt_neighbors_, gt_distances_);
    } 
    /* DEEP: 96D */
    else if (dataset_name_ == DatasetName::DEEP10M) {
      load_file_groundtruth(path, gt_k_, gt_neighbors_, gt_distances_);
    } else if (dataset_name_ == DatasetName::DEEP100M) {
      load_file_groundtruth(path, gt_k_, gt_neighbors_, gt_distances_);
    } 
    /* Text2Image: 200D */
    else if (dataset_name_ == DatasetName::TEXT2IMAGE1M) {
      load_file_groundtruth(path, gt_k_, gt_neighbors_, gt_distances_);
    } else if (dataset_name_ == DatasetName::TEXT2IMAGE10M) {
      load_file_groundtruth(path, gt_k_, gt_neighbors_, gt_distances_);
    } else if (dataset_name_ == DatasetName::TEXT2IMAGE100M) {
      load_file_groundtruth(path, gt_k_, gt_neighbors_, gt_distances_);
    } 
    /* OpenAI ArXiv: 1536D */
    else if (dataset_name_ == DatasetName::OPENAIARXIV100K) {
      load_file_groundtruth(path, gt_k_, gt_neighbors_, gt_distances_);
    } else if (dataset_name_ == DatasetName::OPENAIARXIV2M) {
      load_file_groundtruth(path, gt_k_, gt_neighbors_, gt_distances_);
    } 
    /* unsupported */
    else {
      printf("Dataset Unrecognized: %s\n", to_string(dataset_name).c_str());
      exit(0);
    }
    return;
  }

  // MARK: RECALL
  /* computing recall */
  template <typename T>
  inline double compute_recall(const std::vector<std::vector<T>>& est_neighbors, size_t k, bool flag_duplicates=false) {
    size_t num_queries = est_neighbors.size();
    
    size_t total_hits = 0;
    for (size_t q = 0; q < num_queries; q++) {
      total_hits += count_correct(est_neighbors[q], gt_neighbors_[q], k, flag_duplicates);
    }

    double recall = ((double) total_hits) / ((double) num_queries * k);
    return recall;
  }
  template <typename T>
  inline double compute_recall(const std::vector<std::vector<std::pair<float,T>>>& est_neighbors, size_t k, bool flag_duplicates=false) {
    size_t num_queries = est_neighbors.size();
    
    size_t total_hits = 0;
    for (size_t q = 0; q < num_queries; q++) {
      total_hits += count_correct(est_neighbors[q], gt_neighbors_[q], k, flag_duplicates);
    }

    double recall = ((double) total_hits) / ((double) num_queries * k);
    return recall;
  }

  template <typename T>
  inline size_t count_correct(std::vector<T> est_neighbors, std::vector<uint> gt_neighbors, size_t k, bool flag_duplicates=false) {
    if (gt_neighbors.size() > k) 
      gt_neighbors.resize(k);
    if (est_neighbors.size() > k) 
      est_neighbors.resize(k);

    // make sure no duplicates in the estimated neighbors
    std::unordered_set<T> est_set(est_neighbors.begin(), est_neighbors.end());

    // count the number of hits
    size_t hits = 0;
    for (T index : est_set) {
      if (std::find(gt_neighbors.begin(), gt_neighbors.end(), static_cast<uint>(index)) != gt_neighbors.end()) {
        hits++;
      } else if (flag_duplicates) {
        /* see if it is a duplicate */
        for (uint gtn : gt_neighbors) {
          if (is_duplicate((uint) index, gtn)) {
            hits++;
            break;
          }
        }
      }
    }

    return hits;
  }
  template <typename T>
  inline size_t count_correct(std::vector<std::pair<float,T>> est_neighbors, std::vector<uint> gt_neighbors, size_t k, bool flag_duplicates=false) {
    if (gt_neighbors.size() > k) 
      gt_neighbors.resize(k);
    if (est_neighbors.size() > k) 
      est_neighbors.resize(k);

    // make sure no duplicates in the estimated neighbors
    std::unordered_set<uint> est_set;
    for (auto v : est_neighbors) {
      est_set.insert(static_cast<uint>(v.second));
    }

    // count the number of hits
    size_t hits = 0;
    for (uint index : est_set) {
      if (std::find(gt_neighbors.begin(), gt_neighbors.end(), index) != gt_neighbors.end()) {
        hits++;
      } else if (flag_duplicates) {
        /* see if it is a duplicate */
        for (uint gtn : gt_neighbors) {
          if (is_duplicate((uint) index, gtn)) {
            hits++;
            break;
          }
        }
      }
    }

    return hits;
  }

  // MARK: DISTANCES
  inline float compute_distance(const data_t* vec1, const data_t* vec2) {
    if (distance_type_ == DistanceType::L2) {
      return compute_distance_L2(vec1, vec2, dimension_);
    } else if (distance_type_ == DistanceType::IP) {
      return compute_distance_IP(vec1, vec2, dimension_);
    } else if (distance_type_ == DistanceType::COS) {
      return compute_distance_COS(vec1, vec2, dimension_);
    } else {
      return 1000000.0f;
    }
  }

  /* check if two vectors are duplicates */
  inline bool is_duplicate(const uint vec1, const uint vec2) {
    return (compute_distance_L2(get_data_ptr(vec1), get_data_ptr(vec2), dimension_) <= 0.0001);
  }


  // MARK: GETTERS
  /* getters: dataset */
  inline const size_t get_dataset_size() const { return dataset_size_; }
  inline const size_t get_dimension() const { return dimension_; }
  inline DistanceType get_distance_type() const { return distance_type_; }
  inline const data_t* get_data_ptr() const { 
    if (!data_) throw std::runtime_error("No dataset defined!\n");
    return data_; 
  }
  inline const data_t* get_data_ptr(uint32_t index) const {
    if (!data_) throw std::runtime_error("No dataset defined!\n");
    if (index >= dataset_size_) throw std::runtime_error("Element of requested data out of bounds: " + std::to_string(index));
    return (data_ + index*dimension_);
  }
  inline const std::vector<data_t> get_data_vec(uint32_t index) const {
    const data_t* ptr = get_data_ptr(index);
    std::vector<data_t> vec(dimension_);
    std::memcpy(vec.data(), ptr, dimension_ * sizeof(data_t));
    return vec;
  }
  /* getters: queries */
  inline const size_t get_num_queries() const { return num_queries_; }
  inline const data_t* get_query_ptr() const {
    if (!queries_) throw std::runtime_error("No queries defined!\n");
    return queries_;
  }
  inline const data_t* get_query_ptr(uint32_t index) const {
    if (!queries_) throw std::runtime_error("No queries defined!\n");
    if (index >= num_queries_) throw std::runtime_error("QueryID too high: " + std::to_string(index));
    return (queries_ + index*dimension_);
  }
  inline std::vector<const data_t*> get_queries(size_t num_queries = 0) const {
    if (!queries_) throw std::runtime_error("No queries loaded!\n");
    if (num_queries == 0 || num_queries > num_queries_) 
      num_queries = num_queries_;
    std::vector<const data_t*> out(num_queries);
    for (size_t q = 0; q < num_queries; q++) {
      out[q] = get_query_ptr(q);
    }
    return out;
  }
  /* getters: ground truth */
  inline const std::vector<std::vector<uint32_t>>& get_gt_neighbors() const {
    return gt_neighbors_;
  }
  inline std::vector<uint32_t> get_gt_neighbors(uint32_t query_id) const {
    return gt_neighbors_[query_id];
  }
};


// MARK: DEFINITIONS

/* Load a dataset stored as type int8_t */
template <typename data_t>
void load_file_i8bin(std::string path, data_t*& data, size_t& dataset_size, size_t& dimension) {
  size_t expected_dataset_size = dataset_size;
  size_t expected_dimension = dimension;

  // Open the file
  std::ifstream input_file(path, std::ios::binary);
  if (!input_file.is_open()) {
    throw std::runtime_error("Unable to open file: " + path);
  }

  // Read the num rows (first 4 bytes, i.e., an uint32_t)
  uint32_t num_rows;
  input_file.read(reinterpret_cast<char*>(&num_rows), sizeof(uint32_t));
  dataset_size = (size_t)num_rows;
  if (expected_dataset_size > 0 && dataset_size != expected_dataset_size) {
    throw std::runtime_error("dataset_size different than expected: " + std::to_string(dataset_size));
  }

  // Read the num cols (first 4 bytes, i.e., an uint32_t)
  uint32_t num_cols;
  input_file.read(reinterpret_cast<char*>(&num_cols), sizeof(uint32_t));
  dimension = (size_t)num_cols;
  if (expected_dimension > 0 && dimension != expected_dimension) {
    throw std::runtime_error("dimension different than expected: " + std::to_string(dimension));
  }

  // Get the file size to determine how many vectors are in the file
  input_file.seekg(0, std::ios::end);
  size_t file_size = input_file.tellg();
  input_file.seekg(2 * sizeof(uint32_t), std::ios::beg);  // Go back to just after the rows/cols
  if (dataset_size != (file_size) / (dimension * sizeof(int8_t))) {
    throw std::runtime_error("file size does not match num_rows / num_cols / data type");
  }

  // Try to allocate space
  try {
    data = new data_t[dataset_size * dimension];
  } catch (const std::bad_alloc& e) {
    throw std::runtime_error("Allocation failed, num_bytes = " +
                             std::to_string(dataset_size * dimension * sizeof(data_t)));
  }

  // Read all the vectors, converting int8_t to data_t
  std::vector<int8_t> temp_vec(dimension);
  for (size_t i = 0; i < dataset_size; ++i) {
    input_file.read(reinterpret_cast<char*>(temp_vec.data()), dimension * sizeof(int8_t));
    for (size_t d = 0; d < dimension; d++) {
      data[i * dimension + d] = static_cast<data_t>(temp_vec[d]);
    }
  }

  input_file.close();
  return;
}


/* Load a dataset stored as type uint8_t */
template <typename data_t>
void load_file_u8bin(std::string path, data_t*& data, size_t& dataset_size, size_t& dimension) {
  size_t expected_dataset_size = dataset_size;
  size_t expected_dimension = dimension;

  // Open the file
  std::ifstream input_file(path, std::ios::binary);
  if (!input_file.is_open()) {
    throw std::runtime_error("Unable to open file: " + path);
  }

  // Read the num rows (first 4 bytes, i.e., an uint32_t)
  uint32_t num_rows;
  input_file.read(reinterpret_cast<char*>(&num_rows), sizeof(uint32_t));
  dataset_size = (size_t)num_rows;
  if (expected_dataset_size > 0 && dataset_size != expected_dataset_size) {
    throw std::runtime_error("dataset_size different than expected: " + std::to_string(dataset_size));
  }

  // Read the num cols (first 4 bytes, i.e., an uint32_t)
  uint32_t num_cols;
  input_file.read(reinterpret_cast<char*>(&num_cols), sizeof(uint32_t));
  dimension = (size_t)num_cols;
  if (expected_dimension > 0 && dimension != expected_dimension) {
    throw std::runtime_error("dimension different than expected: " + std::to_string(dimension));
  }

  // Get the file size to determine how many vectors are in the file
  input_file.seekg(0, std::ios::end);
  size_t file_size = input_file.tellg();
  input_file.seekg(2 * sizeof(uint32_t), std::ios::beg);  // Go back to just after the rows/cols
  if (dataset_size != (file_size) / (dimension * sizeof(uint8_t))) {
    throw std::runtime_error("file size does not match num_rows / num_cols / data type");
  }

  // Try to allocate space
  try {
    data = new data_t[dataset_size * dimension];
  } catch (const std::bad_alloc& e) {
    throw std::runtime_error("Allocation failed, num_bytes = " +
                             std::to_string(dataset_size * dimension * sizeof(data_t)));
  }

  // Read all the vectors, converting uint8_t to data_t
  std::vector<uint8_t> temp_vec(dimension);
  for (size_t i = 0; i < dataset_size; ++i) {
    input_file.read(reinterpret_cast<char*>(temp_vec.data()), dimension * sizeof(uint8_t));
    for (size_t d = 0; d < dimension; d++) {
      data[i * dimension + d] = static_cast<data_t>(temp_vec[d]);
    }
  }

  input_file.close();
  return;
}


/* Load a dataset stored as type float */
template <typename data_t>
void load_file_fbin(std::string path, data_t*& data, size_t& dataset_size, size_t& dimension) {
  size_t expected_dataset_size = dataset_size;
  size_t expected_dimension = dimension;

  // Open the file
  std::ifstream input_file(path, std::ios::binary);
  if (!input_file.is_open()) {
    throw std::runtime_error("Unable to open file: " + path);
  }

  // Read the num rows (first 4 bytes, i.e., an uint32_t)
  uint32_t num_rows;
  input_file.read(reinterpret_cast<char*>(&num_rows), sizeof(uint32_t));
  dataset_size = (size_t)num_rows;
  if (expected_dataset_size > 0 && dataset_size != expected_dataset_size) {
    throw std::runtime_error("dataset_size different than expected: " + std::to_string(dataset_size));
  }

  // Read the num cols (first 4 bytes, i.e., an uint32_t)
  uint32_t num_cols;
  input_file.read(reinterpret_cast<char*>(&num_cols), sizeof(uint32_t));
  dimension = (size_t)num_cols;
  if (expected_dimension > 0 && dimension != expected_dimension) {
    throw std::runtime_error("dimension different than expected: " + std::to_string(dimension));
  }

  // Get the file size to determine how many vectors are in the file
  input_file.seekg(0, std::ios::end);
  size_t file_size = input_file.tellg();
  input_file.seekg(2 * sizeof(uint32_t), std::ios::beg);  // Go back to just after the rows/cols
  if (dataset_size != (file_size) / (dimension * sizeof(float))) {
    throw std::runtime_error("file size does not match num_rows / num_cols / data type");
  }

  // Try to allocate space
  try {
    data = new data_t[dataset_size * dimension];
  } catch (const std::bad_alloc& e) {
    throw std::runtime_error("Allocation failed, num_bytes = " +
                             std::to_string(dataset_size * dimension * sizeof(data_t)));
  }

  // Read all the vectors, converting float to data_t
  std::vector<float> temp_vec(dimension);
  for (size_t i = 0; i < dataset_size; ++i) {
    input_file.read(reinterpret_cast<char*>(temp_vec.data()), dimension * sizeof(float));
    for (size_t d = 0; d < dimension; d++) {
      data[i * dimension + d] = static_cast<data_t>(temp_vec[d]);
    }
  }

  input_file.close();
  return;
}

/* Load groundtruth (neighbors/distances) from file */
void load_file_groundtruth(const std::string& filename, size_t& k, std::vector<std::vector<uint32_t>>& neighbors,
                      std::vector<std::vector<float>>& distances) {
  std::ifstream input_file(filename, std::ios::binary);
  if (!input_file.is_open()) {
    throw std::runtime_error("Unable to open file: " + filename);
  }

  // Read the num rows, testset_size (first 4 bytes, i.e., an uint32_t)
  uint32_t num_rows;
  input_file.read(reinterpret_cast<char*>(&num_rows), sizeof(uint32_t));

  // Read the num cols, k (first 4 bytes, i.e., an uint32_t)
  uint32_t num_cols;
  input_file.read(reinterpret_cast<char*>(&num_cols), sizeof(uint32_t));
  k = (size_t)num_cols;

  // Get the file size to determine how many vectors are in the file
  {
    input_file.seekg(0, std::ios::end);
    size_t file_size = input_file.tellg();
    input_file.seekg(2 * sizeof(uint32_t), std::ios::beg);  // Go back to just after rows/cols
    size_t ideal_file_size =
        (size_t)num_rows * (size_t)num_cols * (sizeof(float) + sizeof(uint32_t));  // index + distance
    if (file_size - 2 * sizeof(uint32_t) != ideal_file_size) {
      throw std::runtime_error("Incorrect num vectors / filesize");
    }
  }

  // Create a container for the vectors
  neighbors.resize(num_rows, std::vector<uint32_t>(k));
  distances.resize(num_rows, std::vector<float>(k));

  // Read all the neighbor ids
  for (uint32_t i = 0; i < (uint32_t)num_rows; i++) {
    input_file.read(reinterpret_cast<char*>(neighbors[i].data()), k * sizeof(uint32_t));
  }

  // Read all the neighbor distances
  for (uint32_t i = 0; i < (uint32_t)num_rows; i++) {
    input_file.read(reinterpret_cast<char*>(distances[i].data()), k * sizeof(float));
  }

  input_file.close();
  return;
}



}; // namespace dataset