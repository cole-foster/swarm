#pragma once
///@file queue.hpp
///@author Cole Foster (cole_foster@brown.edu)
///@brief
///@version 0.1
///@date 2025-10-24
///
///@copyright Copyright (c) 2025
///
#include <algorithm>
#include <vector>

#include <swarm/common.hpp>

namespace swarm {

// Adapted from AverSearch implementation
struct Candidate {
  index_t id{0};
  float dist{MAX_FLOAT};
  bool flag{false};

  Candidate() : id(INVALID_INDEX), dist(MAX_FLOAT), flag(true) {}

  Candidate(index_t id1, float dist1, bool flag1 = false) : id(id1), dist(dist1), flag(flag1) {};

  // define operators for sorting/finding
  inline bool operator<(const Candidate& x) const { return (dist < x.dist) || (dist == x.dist && id < x.id); }
  inline bool operator>(const Candidate& x) const { return (dist > x.dist) || (dist == x.dist && id > x.id); }
  inline bool operator<=(const Candidate& x) const { return (dist < x.dist) || (dist == x.dist && id <= x.id); }
  inline bool operator>=(const Candidate& x) const { return (dist > x.dist) || (dist == x.dist && id >= x.id); }
  inline bool operator==(const Candidate& x) const { return id == x.id; }
  inline bool operator!=(const Candidate& x) const { return id != x.id; }
};  // class Candidate

///@brief Sorted-vector beam with a cursor for the next unexpanded candidate.
///
/// The caller's visited list guarantees that each node is inserted at most once.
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

  inline const Candidate* at(size_t pos) const {
    if (pos >= queue_.size()) return nullptr;
    return &queue_[pos];
  }

  inline bool mark(size_t pos) {
    if (pos >= queue_.size()) return false;
    queue_[pos].flag = true;
    return true;
  }

  inline size_t get_next() {
    while (next_ < queue_.size() && queue_[next_].flag) ++next_;
    return next_;
  }

  inline size_t get_next_and_mark() {
    const size_t position = get_next();
    if (position < queue_.size()) {
      queue_[position].flag = true;
      ++next_;
    }
    return position;
  }

  inline std::vector<Candidate> get_beam_vec() const { return queue_; }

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
    if (max_size_ < queue_.size()) queue_.resize(max_size_);
    if (max_size_ > queue_.capacity()) queue_.reserve(max_size_);
    if (next_ > queue_.size()) next_ = queue_.size();
  }

  inline void reset_marks() {
    for (Candidate& candidate : queue_) candidate.flag = false;
    next_ = 0;
  }

};  // class SearchBeam

};  // namespace swarm
