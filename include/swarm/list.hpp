#pragma once
///@file list.hpp
///@author Cole Foster (cole_foster@brown.edu)
///@brief
///@version 0.1
///@date 2025-10-24
///
///@copyright Copyright (c) 2025
///

#include <cstring>

#include "common.hpp"

namespace swarm {

class TagArray {
 public:
  TagArray(size_t dataset_size) {
    dataset_size_ = dataset_size;
    array = new tag_t[dataset_size_];
    renew();
  }

  ~TagArray() { delete[] array; }

  inline void renew() {
    tag = 1;
    memset(array, 0, sizeof(tag_t) * dataset_size_);  // clean initial state at 0
  }

  // insert the item to the set
  inline bool insert(index_t index) {
    if (index >= dataset_size_) throw std::runtime_error("OOB request on tag array");
    if (array[index] == tag) {
      return false;  // already present; no insertion occurred
    } else {
      array[index] = tag;
      return true;  // newly inserted
    }
  }

  // memset wipe the array once overflow occurs. uint16_t --> after 65,536 queries
  inline void reset() {
    tag++;
    if (tag == 0) {
      memset(array, 0, sizeof(tag_t) * dataset_size_);
      tag++;
    }
  }

 private:
  tag_t tag;
  tag_t* array;
  size_t dataset_size_;
};

};  // namespace swarm