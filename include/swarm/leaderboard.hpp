#pragma once

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cctype>
#include <cstddef>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <swarm/common.hpp>
#include <vector>

namespace swarm {

enum class ThresholdMode {
  OWN_K,
  MIN_K,
  MAX_KW,
  BEST,
  RANK,
  EXACT,
};

inline const char* threshold_mode_name(ThresholdMode mode) {
  switch (mode) {
    case ThresholdMode::OWN_K:
      return "OWN_K";
    case ThresholdMode::MIN_K:
      return "MIN_K";
    case ThresholdMode::MAX_KW:
      return "MAX_KW";
    case ThresholdMode::BEST:
      return "BEST";
    case ThresholdMode::RANK:
      return "RANK";
    case ThresholdMode::EXACT:
      return "EXACT";
  }
  throw std::invalid_argument("Unknown adaptive threshold mode");
}

inline ThresholdMode threshold_mode_from_string(std::string name) {
  for (char& character : name) {
    if (character == '-') character = '_';
    character = static_cast<char>(std::toupper(static_cast<unsigned char>(character)));
  }
  if (name == "OWN_K") return ThresholdMode::OWN_K;
  if (name == "MIN_K") return ThresholdMode::MIN_K;
  if (name == "MAX_KW") return ThresholdMode::MAX_KW;
  if (name == "BEST") return ThresholdMode::BEST;
  if (name == "RANK") return ThresholdMode::RANK;
  if (name == "EXACT") return ThresholdMode::EXACT;
  throw std::invalid_argument(
      "Unknown threshold mode '" + name + "'; expected OWN_K, MIN_K, MAX_KW, BEST, RANK, or EXACT");
}

inline size_t local_kw_rank(size_t k, size_t num_workers) {
  assert(k > 0);
  assert(num_workers > 0);
  return k / num_workers + static_cast<size_t>(k % num_workers != 0);
}

// Shared per-team ranked distances. Each worker is the sole writer of one
// logical row and all workers may read every row. Rows are separated by a full
// cache line in addition to a cache-line-rounded stride, preventing adjacent
// writers from sharing a cache line even if the allocation itself is not
// cache-line aligned.
//
// Relaxed atomics are sufficient: each published local rank is monotonically
// nonincreasing, and a stale or torn snapshot can only make an upper bound
// looser. SearchBeam pruning preserves at least k candidates to maintain that
// invariant once a rank becomes finite.
class Leaderboard {
 public:
  Leaderboard(size_t num_workers, size_t k)
      : num_workers_(num_workers),
        k_(k),
        row_stride_(padded_row_stride(k)),
        distances_(allocate_table(num_workers, row_stride_)) {
    reset();
  }

  Leaderboard(const Leaderboard&) = delete;
  Leaderboard& operator=(const Leaderboard&) = delete;
  Leaderboard(Leaderboard&&) = delete;
  Leaderboard& operator=(Leaderboard&&) = delete;

  inline void reset() {
    for (size_t worker = 0; worker < num_workers_; ++worker) {
      for (size_t rank = 0; rank < k_; ++rank) {
        distances_[offset(worker, rank)].store(MAX_FLOAT, std::memory_order_relaxed);
      }
    }
  }

  // Publish a worker's complete ranked prefix without depending on the beam
  // type. distance_at receives a zero-based rank. Missing values are infinity.
  template <typename DistanceAt>
  inline void update(size_t worker, size_t count, DistanceAt&& distance_at) {
    assert(worker < num_workers_);
    const size_t present = std::min(count, k_);
    for (size_t rank = 0; rank < present; ++rank) {
      distances_[offset(worker, rank)].store(distance_at(rank), std::memory_order_relaxed);
    }
    for (size_t rank = present; rank < k_; ++rank) {
      distances_[offset(worker, rank)].store(MAX_FLOAT, std::memory_order_relaxed);
    }
  }

  inline void update(size_t worker, size_t rank, float value) {
    assert(worker < num_workers_);
    assert(rank < k_);
    distances_[offset(worker, rank)].store(value, std::memory_order_relaxed);
  }

  inline float get(size_t worker, size_t rank) const {
    assert(worker < num_workers_);
    assert(rank < k_);
    return distances_[offset(worker, rank)].load(std::memory_order_relaxed);
  }

  inline float get_k(size_t worker) const { return get(worker, k_ - 1); }

  inline float get_min_k() const {
    float result = MAX_FLOAT;
    for (size_t worker = 0; worker < num_workers_; ++worker) {
      result = std::min(result, get_k(worker));
    }
    return result;
  }

  inline float get_max_kw(size_t worker) const {
    const size_t rank = local_kw_rank(k_, num_workers_) - 1;
    float result = std::numeric_limits<float>::lowest();
    for (size_t index = 0; index < num_workers_; ++index) {
      result = std::max(result, get(index, rank));
    }
    return std::min(result, get_k(worker));
  }

  inline float get_best(size_t worker) const { return std::min(get_min_k(), get_max_kw(worker)); }

  // U_m: select the mth-smallest worker value at rank ceil(k / m).
  inline float rank_coverage(size_t m, std::vector<float>& scratch) const {
    assert(m >= 1 && m <= std::min(num_workers_, k_));
    assert(scratch.size() >= scratch_size());
    const size_t rank = local_kw_rank(k_, m) - 1;
    for (size_t worker = 0; worker < num_workers_; ++worker) {
      scratch[worker] = get(worker, rank);
    }
    auto begin = scratch.begin();
    std::nth_element(begin, begin + static_cast<std::ptrdiff_t>(m - 1),
                     begin + static_cast<std::ptrdiff_t>(num_workers_));
    return scratch[m - 1];
  }

  inline float get_rank_coverage(std::vector<float>& scratch) const {
    assert(scratch.size() >= scratch_size());
    float result = MAX_FLOAT;
    size_t previous_rank = 0;
    const size_t max_contributors = std::min(num_workers_, k_);
    for (size_t m = 1; m <= max_contributors; ++m) {
      const size_t rank = local_kw_rank(k_, m);
      if (rank == previous_rank) continue;
      result = std::min(result, rank_coverage(m, scratch));
      previous_rank = rank;
    }
    return result;
  }

  // Stale-table estimate of the exact kth distance across all worker rows.
  inline float get_exact(std::vector<float>& scratch) const {
    const size_t logical_size = scratch_size();
    assert(scratch.size() >= logical_size);
    size_t output = 0;
    for (size_t worker = 0; worker < num_workers_; ++worker) {
      for (size_t rank = 0; rank < k_; ++rank) {
        scratch[output++] = get(worker, rank);
      }
    }
    auto begin = scratch.begin();
    std::nth_element(begin, begin + static_cast<std::ptrdiff_t>(k_ - 1),
                     begin + static_cast<std::ptrdiff_t>(logical_size));
    return scratch[k_ - 1];
  }

  template <ThresholdMode Mode>
  inline float get_upperbound(size_t worker, std::vector<float>& scratch) const {
    if constexpr (Mode == ThresholdMode::OWN_K) {
      return get_k(worker);
    } else if constexpr (Mode == ThresholdMode::MIN_K) {
      return get_min_k();
    } else if constexpr (Mode == ThresholdMode::MAX_KW) {
      return get_max_kw(worker);
    } else if constexpr (Mode == ThresholdMode::BEST) {
      return get_best(worker);
    } else if constexpr (Mode == ThresholdMode::RANK) {
      return get_rank_coverage(scratch);
    } else {
      static_assert(Mode == ThresholdMode::EXACT, "Unhandled adaptive threshold mode");
      return get_exact(scratch);
    }
  }

  inline size_t size() const { return num_workers_; }
  inline size_t rank_count() const { return k_; }
  inline size_t scratch_size() const { return num_workers_ * k_; }
  inline size_t row_stride() const { return row_stride_; }

 private:
  static constexpr size_t CACHE_LINE_BYTES = 64;

  static size_t padded_row_stride(size_t k) {
    if (k == 0) throw std::invalid_argument("Leaderboard requires k greater than zero");
    static_assert(sizeof(std::atomic<float>) <= CACHE_LINE_BYTES,
                  "atomic float must fit within the assumed cache line");
    static_assert(CACHE_LINE_BYTES % sizeof(std::atomic<float>) == 0,
                  "cache line must contain a whole number of atomic floats");
    constexpr size_t slots_per_line = CACHE_LINE_BYTES / sizeof(std::atomic<float>);
    if (k > std::numeric_limits<size_t>::max() - (slots_per_line - 1)) {
      throw std::length_error("Leaderboard row size overflow");
    }
    const size_t rounded = ((k + slots_per_line - 1) / slots_per_line) * slots_per_line;
    if (rounded > std::numeric_limits<size_t>::max() - slots_per_line) {
      throw std::length_error("Leaderboard row size overflow");
    }
    return rounded + slots_per_line;
  }

  static std::unique_ptr<std::atomic<float>[]> allocate_table(size_t num_workers, size_t row_stride) {
    if (num_workers == 0) throw std::invalid_argument("Leaderboard requires at least one worker");
    if (row_stride > std::numeric_limits<size_t>::max() / num_workers) {
      throw std::length_error("Leaderboard table size overflow");
    }
    return std::make_unique<std::atomic<float>[]>(num_workers * row_stride);
  }

  inline size_t offset(size_t worker, size_t rank) const { return worker * row_stride_ + rank; }

  size_t num_workers_;
  size_t k_;
  size_t row_stride_;
  std::unique_ptr<std::atomic<float>[]> distances_;
};

}  // namespace swarm
