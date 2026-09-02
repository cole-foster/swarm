#pragma once
///@file list.hpp
///@author Cole Foster (cole_foster@brown.edu)
///@brief Visited-list implementations used by beam and swarm search.
///@version 0.2
///@date 2026-09-02
///
///@copyright Copyright (c) 2026
///

#include <atomic>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>

#include <swarm/common.hpp>

namespace swarm {

///@brief A non-concurrent set based on a uint16_t tag array.
class TagArray {
 public:
  explicit TagArray(size_t dataset_size)
      : array_(std::make_unique<tag_t[]>(dataset_size)), dataset_size_(dataset_size) {
    renew();
  }

  TagArray(const TagArray&) = delete;
  TagArray& operator=(const TagArray&) = delete;
  TagArray(TagArray&&) noexcept = default;
  TagArray& operator=(TagArray&&) noexcept = default;

  inline void renew() {
    tag_ = 1;
    std::memset(array_.get(), 0, sizeof(tag_t) * dataset_size_);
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

  /// Advance to an empty logical set, physically clearing only on tag wraparound.
  inline void reset() {
    ++tag_;
    if (tag_ == 0) renew();
  }

  size_t memory_bytes() const { return sizeof(tag_t) * dataset_size_; }

 private:
  tag_t tag_{1};
  std::unique_ptr<tag_t[]> array_;
  size_t dataset_size_;
};

///@brief A concurrent tag array. Tag must be an unsigned integer epoch type.
template <typename Tag>
class AtomicTagArray {
  static_assert(std::is_integral<Tag>::value && std::is_unsigned<Tag>::value,
                "AtomicTagArray requires an unsigned integer tag type");

 public:
  explicit AtomicTagArray(size_t dataset_size)
      : array_(std::make_unique<std::atomic<Tag>[]>(dataset_size)), dataset_size_(dataset_size) {
    renew();
  }

  AtomicTagArray(const AtomicTagArray&) = delete;
  AtomicTagArray& operator=(const AtomicTagArray&) = delete;
  AtomicTagArray(AtomicTagArray&&) noexcept = default;
  AtomicTagArray& operator=(AtomicTagArray&&) noexcept = default;

  inline void renew() {
    tag_ = 1;
    for (size_t i = 0; i < dataset_size_; ++i) {
      array_[i].store(0, std::memory_order_relaxed);
    }
  }

  inline bool find(index_t index) const {
    assert(index < dataset_size_);
    return array_[index].load(std::memory_order_relaxed) == tag_;
  }

  /// Atomically claim an item, returning true to exactly one thread per epoch.
  inline bool insert(index_t index) {
    assert(index < dataset_size_);
    const Tag previous = array_[index].exchange(tag_, std::memory_order_relaxed);
    return previous != tag_;
  }

  /// Advance to an empty logical set, physically clearing only on tag wraparound.
  inline void reset() {
    ++tag_;
    if (tag_ == 0) renew();
  }

  size_t memory_bytes() const { return sizeof(std::atomic<Tag>) * dataset_size_; }

 private:
  Tag tag_{1};
  std::unique_ptr<std::atomic<Tag>[]> array_;
  size_t dataset_size_;
};

using TagArrayShared16 = AtomicTagArray<uint16_t>;
using TagArrayShared8 = AtomicTagArray<uint8_t>;
// Preserve the original public name and behavior for existing users.
using TagArrayShared = TagArrayShared16;

enum class AtomicBitsetMode {
  FetchOrRelaxed,
  CompareExchangeRelaxed,
  FetchOrSequentiallyConsistent,
};

///@brief A packed, concurrent visited set with one atomic uint64_t per 64 nodes.
template <AtomicBitsetMode Mode>
class AtomicBitset {
 public:
  explicit AtomicBitset(size_t dataset_size)
      : word_count_((dataset_size + kBitsPerWord - 1) / kBitsPerWord),
        words_(std::make_unique<std::atomic<uint64_t>[]>(word_count_)),
        dataset_size_(dataset_size) {
    renew();
  }

  AtomicBitset(const AtomicBitset&) = delete;
  AtomicBitset& operator=(const AtomicBitset&) = delete;
  AtomicBitset(AtomicBitset&&) noexcept = default;
  AtomicBitset& operator=(AtomicBitset&&) noexcept = default;

  /// Physically clear the bitset. Unlike a tag array, every reset is O(n / 64).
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
    return (words_[word_index].load(load_order()) & mask) != 0;
  }

  /// Atomically claim an item, returning true to exactly one thread after a reset.
  inline bool insert(index_t index) {
    assert(index < dataset_size_);
    const size_t word_index = index / kBitsPerWord;
    const uint64_t mask = uint64_t{1} << (index % kBitsPerWord);
    std::atomic<uint64_t>& word = words_[word_index];

    if constexpr (Mode == AtomicBitsetMode::CompareExchangeRelaxed) {
      uint64_t observed = word.load(std::memory_order_relaxed);
      while ((observed & mask) == 0) {
        if (word.compare_exchange_weak(observed, observed | mask, std::memory_order_relaxed,
                                       std::memory_order_relaxed)) {
          return true;
        }
      }
      return false;
    } else if constexpr (Mode == AtomicBitsetMode::FetchOrSequentiallyConsistent) {
      const uint64_t previous = word.fetch_or(mask, std::memory_order_seq_cst);
      return (previous & mask) == 0;
    } else {
      const uint64_t previous = word.fetch_or(mask, std::memory_order_relaxed);
      return (previous & mask) == 0;
    }
  }

  size_t memory_bytes() const { return sizeof(std::atomic<uint64_t>) * word_count_; }

 private:
  static constexpr size_t kBitsPerWord = 64;

  static constexpr std::memory_order load_order() {
    if constexpr (Mode == AtomicBitsetMode::FetchOrSequentiallyConsistent) {
      return std::memory_order_seq_cst;
    }
    return std::memory_order_relaxed;
  }

  size_t word_count_;
  std::unique_ptr<std::atomic<uint64_t>[]> words_;
  size_t dataset_size_;
};

using AtomicBitsetFetchOr = AtomicBitset<AtomicBitsetMode::FetchOrRelaxed>;
using AtomicBitsetCompareExchange = AtomicBitset<AtomicBitsetMode::CompareExchangeRelaxed>;
using AtomicBitsetFetchOrSeqCst = AtomicBitset<AtomicBitsetMode::FetchOrSequentiallyConsistent>;

enum class VisitedListType {
  Tag16,
  Tag8,
  AtomicBitsetFetchOr,
  AtomicBitsetCompareExchange,
  AtomicBitsetFetchOrSeqCst,
};

inline const char* to_string(VisitedListType type) {
  switch (type) {
    case VisitedListType::Tag16:
      return "tag16";
    case VisitedListType::Tag8:
      return "tag8";
    case VisitedListType::AtomicBitsetFetchOr:
      return "bitset-fetch-or";
    case VisitedListType::AtomicBitsetCompareExchange:
      return "bitset-cas";
    case VisitedListType::AtomicBitsetFetchOrSeqCst:
      return "bitset-fetch-or-seq-cst";
  }
  throw std::invalid_argument("unknown visited-list type");
}

inline VisitedListType visited_list_type_from_string(const std::string& name) {
  if (name == "tag16") return VisitedListType::Tag16;
  if (name == "tag8") return VisitedListType::Tag8;
  if (name == "bitset-fetch-or") return VisitedListType::AtomicBitsetFetchOr;
  if (name == "bitset-cas") return VisitedListType::AtomicBitsetCompareExchange;
  if (name == "bitset-fetch-or-seq-cst") return VisitedListType::AtomicBitsetFetchOrSeqCst;
  throw std::invalid_argument("unknown visited-list type '" + name +
                              "' (expected tag16, tag8, bitset-fetch-or, bitset-cas, or "
                              "bitset-fetch-or-seq-cst)");
}

inline size_t visited_list_memory_bytes(size_t dataset_size, VisitedListType type) {
  switch (type) {
    case VisitedListType::Tag16:
      return sizeof(std::atomic<uint16_t>) * dataset_size;
    case VisitedListType::Tag8:
      return sizeof(std::atomic<uint8_t>) * dataset_size;
    case VisitedListType::AtomicBitsetFetchOr:
    case VisitedListType::AtomicBitsetCompareExchange:
    case VisitedListType::AtomicBitsetFetchOrSeqCst:
      return sizeof(std::atomic<uint64_t>) * ((dataset_size + 63) / 64);
  }
  throw std::invalid_argument("unknown visited-list type");
}

///@brief Runtime owner for a shared visited list.
///
/// Search code should call visit() once around its hot loop. Calling insert through
/// this wrapper is intentionally unsupported so variant dispatch cannot accidentally
/// enter the per-neighbor path.
class SharedVisitedList {
 public:
  explicit SharedVisitedList(size_t dataset_size, VisitedListType type) : type_(type) {
    switch (type_) {
      case VisitedListType::Tag16:
        storage_ = std::make_unique<TagArrayShared16>(dataset_size);
        break;
      case VisitedListType::Tag8:
        storage_ = std::make_unique<TagArrayShared8>(dataset_size);
        break;
      case VisitedListType::AtomicBitsetFetchOr:
        storage_ = std::make_unique<AtomicBitsetFetchOr>(dataset_size);
        break;
      case VisitedListType::AtomicBitsetCompareExchange:
        storage_ = std::make_unique<AtomicBitsetCompareExchange>(dataset_size);
        break;
      case VisitedListType::AtomicBitsetFetchOrSeqCst:
        storage_ = std::make_unique<AtomicBitsetFetchOrSeqCst>(dataset_size);
        break;
    }
  }

  SharedVisitedList(const SharedVisitedList&) = delete;
  SharedVisitedList& operator=(const SharedVisitedList&) = delete;
  SharedVisitedList(SharedVisitedList&&) noexcept = default;
  SharedVisitedList& operator=(SharedVisitedList&&) noexcept = default;

  template <typename Visitor>
  decltype(auto) visit(Visitor&& visitor) {
    return std::visit(
        [&visitor](auto& list) -> decltype(auto) { return visitor(*list); }, storage_);
  }

  template <typename Visitor>
  decltype(auto) visit(Visitor&& visitor) const {
    return std::visit(
        [&visitor](const auto& list) -> decltype(auto) { return visitor(*list); }, storage_);
  }

  void renew() { visit([](auto& list) { list.renew(); }); }
  void reset() { visit([](auto& list) { list.reset(); }); }
  size_t memory_bytes() const { return visit([](const auto& list) { return list.memory_bytes(); }); }
  VisitedListType type() const { return type_; }
  const char* name() const { return to_string(type_); }

 private:
  using Storage =
      std::variant<std::unique_ptr<TagArrayShared16>, std::unique_ptr<TagArrayShared8>,
                   std::unique_ptr<AtomicBitsetFetchOr>, std::unique_ptr<AtomicBitsetCompareExchange>,
                   std::unique_ptr<AtomicBitsetFetchOrSeqCst>>;

  VisitedListType type_;
  Storage storage_;
};

}  // namespace swarm
