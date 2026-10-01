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

namespace swarm {

enum class ThresholdMode {
  OWN_K,
  MIN_K,
  MAX_KW,
  BEST,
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
  throw std::invalid_argument("Unknown threshold mode '" + name + "'; expected OWN_K, MIN_K, MAX_KW, or BEST");
}

inline size_t local_kw_rank(size_t k, size_t num_workers) {
  assert(k > 0);
  assert(num_workers > 0);
  return k / num_workers + static_cast<size_t>(k % num_workers != 0);
}

// Shared per-team adaptive-distance bounds. Each worker owns one slot in each
// array, while every worker may read all slots. Relaxed atomics are sufficient:
// the algorithm tolerates stale observations, while individual slot updates
// remain race-free.
class Leaderboard {
 public:
  explicit Leaderboard(size_t num_workers)
      : num_workers_(num_workers),
        k_distances_(std::make_unique<std::atomic<float>[]>(num_workers)),
        kw_distances_(std::make_unique<std::atomic<float>[]>(num_workers)) {
    if (num_workers_ == 0) {
      throw std::invalid_argument("Leaderboard requires at least one worker");
    }
    reset();
  }

  Leaderboard(const Leaderboard&) = delete;
  Leaderboard& operator=(const Leaderboard&) = delete;
  Leaderboard(Leaderboard&&) = delete;
  Leaderboard& operator=(Leaderboard&&) = delete;

  inline void reset() {
    for (size_t worker = 0; worker < num_workers_; ++worker) {
      k_distances_[worker].store(MAX_FLOAT, std::memory_order_relaxed);
      kw_distances_[worker].store(MAX_FLOAT, std::memory_order_relaxed);
    }
  }

  inline void update_k(size_t worker, float value) {
    assert(worker < num_workers_);
    k_distances_[worker].store(value, std::memory_order_relaxed);
  }

  inline void update_kw(size_t worker, float value) {
    assert(worker < num_workers_);
    kw_distances_[worker].store(value, std::memory_order_relaxed);
  }

  inline float get_k(size_t worker) const {
    assert(worker < num_workers_);
    return k_distances_[worker].load(std::memory_order_relaxed);
  }

  inline float get_min_k() const {
    float result = MAX_FLOAT;
    for (size_t worker = 0; worker < num_workers_; ++worker) {
      result = std::min(result, k_distances_[worker].load(std::memory_order_relaxed));
    }
    return result;
  }

  inline float get_max_kw(size_t worker) const {
    float result = std::numeric_limits<float>::lowest();
    for (size_t index = 0; index < num_workers_; ++index) {
      result = std::max(result, kw_distances_[index].load(std::memory_order_relaxed));
    }
    return std::min(result, get_k(worker));
  }

  inline float get_best(size_t worker) const { return std::min(get_min_k(), get_max_kw(worker)); }

  template <ThresholdMode Mode>
  inline float get_upperbound(size_t worker) const {
    if constexpr (Mode == ThresholdMode::OWN_K) {
      return get_k(worker);
    } else if constexpr (Mode == ThresholdMode::MIN_K) {
      return get_min_k();
    } else if constexpr (Mode == ThresholdMode::MAX_KW) {
      return get_max_kw(worker);
    } else {
      static_assert(Mode == ThresholdMode::BEST, "Unhandled adaptive threshold mode");
      return get_best(worker);
    }
  }

  inline size_t size() const { return num_workers_; }

 private:
  size_t num_workers_;
  std::unique_ptr<std::atomic<float>[]> k_distances_;
  std::unique_ptr<std::atomic<float>[]> kw_distances_;
};

}  // namespace swarm
