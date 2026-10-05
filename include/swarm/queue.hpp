#pragma once
///@file queue.hpp
///@author Cole Foster (cole_foster@brown.edu)
///@brief
///@version 0.1
///@date 2025-10-24
/// modified 2026-09-09
/// Used codex for adding numa-first-touch capabilities
///
///@copyright Copyright (c) 2025
///
#include <algorithm>
#include <swarm/common.hpp>
#include <vector>

namespace swarm {

// a single candidate (node id & distance)
struct Candidate {
  index_t id{INVALID_INDEX};
  float dist{MAX_FLOAT};
  bool flag{false};

  Candidate() = default;
  Candidate(index_t id1, float dist1, bool flag1 = false) : id(id1), dist(dist1), flag(flag1) {};
  inline bool valid() const { return id != INVALID_INDEX; }
  // Sort by distance, breaking ties deterministically by node ID.
  inline bool operator<(const Candidate& x) const { return (dist < x.dist) || (dist == x.dist && id < x.id); }
};  // class Candidate

// MARK: Beam
class SearchBeam {
 private:
  std::vector<Candidate> queue_{};
  size_t next_{0};

  inline bool insert_(const Candidate& cand, size_t max_size) {
    if (max_size == 0) return false;
    if (queue_.size() >= max_size && cand.dist >= queue_.back().dist) return false;

    const size_t old_next = next_;
    if (queue_.size() >= max_size) queue_.pop_back();

    auto position_it = std::lower_bound(queue_.begin(), queue_.end(), cand);
    const size_t position = static_cast<size_t>(position_it - queue_.begin());
    queue_.insert(position_it, cand);

    if (position <= old_next) {
      next_ = cand.flag ? std::min(old_next + 1, queue_.size()) : position;
    } else if (next_ > queue_.size()) {
      next_ = queue_.size();
    }
    return true;
  }

 public:
  SearchBeam() noexcept = default;

  // Insert without a size limit. Adaptive search bounds the queue by distance.
  inline bool insert(index_t id, float dist, bool flag = false) {
    return insert_(Candidate(id, dist, flag), std::numeric_limits<size_t>::max());
  }
  inline bool insert(const Candidate& cand) {
    return insert_(cand, std::numeric_limits<size_t>::max());
  }

  // Insert while retaining only the closest max_size candidates.
  inline bool insert_bounded(index_t id, float dist, size_t max_size, bool flag = false) {
    return insert_(Candidate(id, dist, flag), max_size);
  }
  inline bool insert_bounded(const Candidate& cand, size_t max_size) {
    return insert_(cand, max_size);
  }

  // return candidate at postition
  inline const Candidate* at(size_t pos) const {
    if (pos >= queue_.size()) return nullptr;
    return &queue_[pos];
  }

  inline float get_distance_at(size_t pos) const {
    return pos < queue_.size() ? queue_[pos].dist : MAX_FLOAT;
  }

  // get next candidate in beam
  inline size_t get_next_and_mark() {
    while (next_ < queue_.size() && queue_[next_].flag) ++next_;
    const size_t position = next_;
    if (position < queue_.size()) {
      queue_[position].flag = true;
      ++next_;
    }
    return position;
  }

  // Claim the closest unexplored candidate outside a protected ranked prefix.
  // Concurrent callers must synchronize all access to this SearchBeam.
  inline Candidate claim_for_steal(size_t protected_prefix,
                                   float maximum_distance = MAX_FLOAT) {
    const size_t first_eligible = std::max(protected_prefix, next_);
    for (size_t position = first_eligible; position < queue_.size(); ++position) {
      if (queue_[position].flag) continue;
      if (queue_[position].dist > maximum_distance) {
        return Candidate{};
      }
      queue_[position].flag = true;
      Candidate claimed = queue_[position];
      if (position == next_) {
        while (next_ < queue_.size() && queue_[next_].flag) ++next_;
      }
      return claimed;
    }
    return Candidate{};
  }

  inline std::vector<pair_t> get_pair_vec() const {
    std::vector<pair_t> pairs;
    pairs.reserve(queue_.size());
    for (const Candidate& candidate : queue_) pairs.emplace_back(candidate.dist, candidate.id);
    return pairs;
  }
  inline size_t size() const { return queue_.size(); }
  inline bool empty() const { return queue_.empty(); }
  inline void clear() {
    queue_.clear();
    next_ = 0;
  }

  inline void truncate(size_t size) {
    if (size < queue_.size()) {
      queue_.erase(queue_.begin() + static_cast<std::ptrdiff_t>(size), queue_.end());
    }
    if (next_ > queue_.size()) next_ = queue_.size();
  }

  inline void prune(float threshold, size_t minimum_size = 0) {
    const auto first_farther = std::upper_bound(
        queue_.begin(), queue_.end(), threshold,
        [](float distance, const Candidate& candidate) {
          return distance < candidate.dist;
        });
    const size_t threshold_size = static_cast<size_t>(first_farther - queue_.begin());
    const size_t retained_size = std::max(threshold_size, std::min(minimum_size, queue_.size()));
    queue_.erase(queue_.begin() + static_cast<std::ptrdiff_t>(retained_size), queue_.end());
    if (next_ > queue_.size()) next_ = queue_.size();
  }
  inline void reset_marks() {
    for (Candidate& candidate : queue_) candidate.flag = false;
    next_ = 0;
  }

};  // class SearchBeam

};  // namespace swarm
