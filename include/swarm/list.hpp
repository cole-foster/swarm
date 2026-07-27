#pragma once
///@file list.hpp
///@author Cole Foster (cole_foster@brown.edu)
///@brief
///@version 0.1
///@date 2025-10-24
///
///@copyright Copyright (c) 2025
///

#include <atomic>
#include <cstring>
#include <swarm/common.hpp>

namespace swarm {

///@brief A set based on a tag array
///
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

  inline bool find(index_t index) {
    assert(index < dataset_size_);
    if (array[index] == tag) {
      return true;
    } else {
      return false;
    }
  }

  // insert the item to the set
  inline bool insert(index_t index) {
    assert(index < dataset_size_);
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
      renew();
    }
  }

 private:
  tag_t tag;
  tag_t* array;
  size_t dataset_size_;
};  // class TagArray

///@brief A thread-safe set using atomic operations, using tag array
///
class TagArrayShared {
 public:
  TagArrayShared(size_t dataset_size) {
    dataset_size_ = dataset_size;
    array = new std::atomic<tag_t>[dataset_size_];
    renew();
  }

  ~TagArrayShared() { delete[] array; }

  inline void renew() {
    tag = 1;
    for (size_t i = 0; i < dataset_size_; i++) {
      array[i].store(0, std::memory_order_relaxed);
    }
  }

  inline bool find(index_t index) {
    assert(index < dataset_size_);
    if (array[index].load(std::memory_order_relaxed) == tag) {
      return true;
    } else {
      return false;
    }
  }

  // insert the item to the set
  inline bool insert(index_t index) {
    assert(index < dataset_size_);
    // Most duplicate visits need only a shared read. Avoiding an unconditional
    // exchange prevents them from taking exclusive ownership of the cache line
    // and writing the same tag again.
    tag_t expected = array[index].load(std::memory_order_relaxed);
    if (expected == tag) return false;

    // During a search epoch, entries only transition from an older tag to the
    // current tag. A failed CAS therefore means another thread claimed it.
    return array[index].compare_exchange_strong(expected, tag, std::memory_order_relaxed,
                                                std::memory_order_relaxed);
  }

  // memset wipe the array once overflow occurs. uint16_t --> after 65,536 queries
  inline void reset() {
    tag++;
    if (tag == 0) {
      renew();
    }
  }

 private:
  tag_t tag;
  std::atomic<tag_t>* array;
  size_t dataset_size_;
};  // class TagArrayShared

};  // namespace swarm
