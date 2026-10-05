#pragma once

#include <atomic>
#include <cstddef>
#include <limits>

namespace swarm {

inline float adaptive_distance_limit(float gamma, float team_kth_distance) {
  return (1.0f + gamma) * team_kth_distance;
}

inline bool is_adaptive_candidate_eligible(float candidate_distance,
                                           float gamma,
                                           float team_kth_distance) {
  return candidate_distance <= adaptive_distance_limit(gamma, team_kth_distance);
}

// One monotonically decreasing adaptive threshold shared by a worker team.
// Relaxed operations are sufficient: a stale load can only observe a larger
// value, which may cause extra traversal but cannot terminate search early.
class TeamThreshold {
 public:
  TeamThreshold() noexcept { reset(); }

  TeamThreshold(const TeamThreshold&) = delete;
  TeamThreshold& operator=(const TeamThreshold&) = delete;
  TeamThreshold(TeamThreshold&&) = delete;
  TeamThreshold& operator=(TeamThreshold&&) = delete;

  void reset() noexcept {
    global_kth_distance_.store(std::numeric_limits<float>::infinity(),
                               std::memory_order_relaxed);
  }

  void publish(float local_kth_distance) noexcept {
    float current = global_kth_distance_.load(std::memory_order_relaxed);
    while (local_kth_distance < current &&
           !global_kth_distance_.compare_exchange_weak(
               current, local_kth_distance, std::memory_order_relaxed,
               std::memory_order_relaxed)) {
    }
  }

  float load() const noexcept {
    return global_kth_distance_.load(std::memory_order_relaxed);
  }

 private:
  static constexpr size_t CACHE_LINE_BYTES = 64;
  alignas(CACHE_LINE_BYTES) std::atomic<float> global_kth_distance_;
};

}  // namespace swarm
