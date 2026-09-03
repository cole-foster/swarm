#pragma once
///@file list.hpp
///@author Cole Foster (cole_foster@brown.edu)
///@brief Visited-list implementations used by beam and swarm search.
///@version 0.3
///@date 2026-09-02
///
///@copyright Copyright (c) 2026
///

#include <atomic>
#include <cstdint>
#include <cstring>
#include <memory>

#include <swarm/common.hpp>

namespace swarm {

///@brief A non-concurrent uint8_t tag array used by beam search.
class TagArray {
 public:
  explicit TagArray(size_t dataset_size)
      : array_(std::make_unique<uint8_t[]>(dataset_size)), dataset_size_(dataset_size) {
    renew();
  }

  TagArray(const TagArray&) = delete;
  TagArray& operator=(const TagArray&) = delete;
  TagArray(TagArray&&) noexcept = default;
  TagArray& operator=(TagArray&&) noexcept = default;

  inline void renew() {
    tag_ = 1;
    std::memset(array_.get(), 0, sizeof(uint8_t) * dataset_size_);
  }

  inline bool find(index_t index) const {
    assert(index < dataset_size_);
    return array_[index] == tag_;
  }

  /// Insert an item, returning true only when it was not already present.
  inline bool insert(index_t index) {
    assert(index < dataset_size_);
    if (array_[index] == tag_) return false;
    array_[index] = tag_;
    return true;
  }

  /// Advance to an empty logical set, physically clearing on uint8_t wraparound.
  inline void reset() {
    ++tag_;
    if (tag_ == 0) renew();
  }

  size_t memory_bytes() const { return sizeof(uint8_t) * dataset_size_; }

 private:
  uint8_t tag_{1};
  std::unique_ptr<uint8_t[]> array_;
  size_t dataset_size_;
};

///@brief A packed concurrent visited set used by Swarm search.
///
/// Each word stores the visited state for 64 nodes. An already-visited node
/// requires only a relaxed load; compare-and-exchange gives exactly one thread
/// ownership of a newly visited node.
class AtomicVisitedBitset {
 public:
  explicit AtomicVisitedBitset(size_t dataset_size)
      : word_count_((dataset_size + kBitsPerWord - 1) / kBitsPerWord),
        words_(std::make_unique<std::atomic<uint64_t>[]>(word_count_)),
        dataset_size_(dataset_size) {
    renew();
  }

  AtomicVisitedBitset(const AtomicVisitedBitset&) = delete;
  AtomicVisitedBitset& operator=(const AtomicVisitedBitset&) = delete;
  AtomicVisitedBitset(AtomicVisitedBitset&&) noexcept = default;
  AtomicVisitedBitset& operator=(AtomicVisitedBitset&&) noexcept = default;

  inline void renew() {
    for (size_t i = 0; i < word_count_; ++i) {
      words_[i].store(0, std::memory_order_relaxed);
    }
  }

  inline void reset() { renew(); }

  inline bool find(index_t index) const {
    assert(index < dataset_size_);
    const size_t word_index = index / kBitsPerWord;
    const uint64_t mask = uint64_t{1} << (index % kBitsPerWord);
    return (words_[word_index].load(std::memory_order_relaxed) & mask) != 0;
  }

  /// Atomically claim an item, returning true to exactly one thread after a reset.
  inline bool insert(index_t index) {
    assert(index < dataset_size_);
    const size_t word_index = index / kBitsPerWord;
    const uint64_t mask = uint64_t{1} << (index % kBitsPerWord);
    std::atomic<uint64_t>& word = words_[word_index];

    uint64_t observed = word.load(std::memory_order_relaxed);
    while ((observed & mask) == 0) {
      if (word.compare_exchange_weak(observed, observed | mask, std::memory_order_relaxed,
                                     std::memory_order_relaxed)) {
        return true;
      }
    }
    return false;
  }

  size_t memory_bytes() const { return sizeof(std::atomic<uint64_t>) * word_count_; }

 private:
  static constexpr size_t kBitsPerWord = 64;

  size_t word_count_;
  std::unique_ptr<std::atomic<uint64_t>[]> words_;
  size_t dataset_size_;
};

}  // namespace swarm
