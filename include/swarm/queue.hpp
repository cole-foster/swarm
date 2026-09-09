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
  index_t id{0};
  float dist{MAX_FLOAT};
  bool flag{false};

  Candidate(index_t id1, float dist1, bool flag1 = false) : id(id1), dist(dist1), flag(flag1) {};
  // Sort by distance, breaking ties deterministically by node ID.
  inline bool operator<(const Candidate& x) const { return (dist < x.dist) || (dist == x.dist && id < x.id); }
};  // class Candidate

// MARK: Beam
class SearchBeam {
 private:
  std::vector<Candidate> queue_{};
  size_t max_size_{1};
  size_t next_{0};

 public:
  SearchBeam() noexcept { queue_.reserve(max_size_); }
  explicit SearchBeam(size_t max_size) : max_size_(max_size) {
    assert(max_size_ > 0);
    queue_.reserve(max_size_);
  }

  // insert node+distance+flag into queue
  inline bool insert(index_t id, float dist, bool flag = false) {
    if (queue_.size() >= max_size_ && dist >= queue_.back().dist) return false;

    Candidate cand(id, dist, flag);
    const size_t old_next = next_;
    if (queue_.size() >= max_size_) queue_.pop_back();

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
  inline void insert(const Candidate& cand) { insert(cand.id, cand.dist, cand.flag); }

  // return candidate at postition
  inline const Candidate* at(size_t pos) const {
    if (pos >= queue_.size()) return nullptr;
    return &queue_[pos];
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
  inline void resize(size_t max_size) {
    max_size_ = max_size;
    if (max_size_ < queue_.size()) {
      queue_.erase(queue_.begin() + static_cast<std::ptrdiff_t>(max_size_), queue_.end());
    }
    if (max_size_ > queue_.capacity()) queue_.reserve(max_size_);
    if (next_ > queue_.size()) next_ = queue_.size();
  }
  inline void reset_marks() {
    for (Candidate& candidate : queue_) candidate.flag = false;
    next_ = 0;
  }

};  // class SearchBeam

};  // namespace swarm
