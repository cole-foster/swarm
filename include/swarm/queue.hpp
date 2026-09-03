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
#include <queue>
#include <unordered_set>
#include <utility>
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

// Beam: ordered by increasing distance
class Beam {
 private:
  std::vector<Candidate> queue_{};
  size_t max_size_{1};

 public:
  Beam() noexcept : max_size_(1) { queue_.reserve(max_size_); } // safe default
  explicit Beam(size_t max_size) : max_size_(max_size) {
    assert(max_size_ > 0);
    queue_.reserve(max_size_);
  }

  // insert a candidate to the beam, preserving order and size, no duplicates
  inline bool insert(index_t id, float dist, bool flag = false) {
    // check that it is valid to be added
    if (queue_.size() >= max_size_ && dist >= queue_.back().dist) return false;

    // ensure it is not a duplicate
    Candidate cand(id, dist, flag);
    if (std::find(queue_.begin(), queue_.end(), cand) != queue_.end()) return false;

    // pop last element now to avoid vec resizing
    if (queue_.size() >= max_size_) queue_.pop_back();

    // add candidate in correct positition
    auto it1 = std::lower_bound(queue_.begin(), queue_.end(), cand);
    queue_.insert(it1, cand);
    return true;
  }

  inline void insert(const Candidate& cand) {
    insert(cand.id, cand.dist, cand.flag);
  }

  inline void insert(Beam& beam) {
    for (size_t i = 0; i < beam.size(); i++) {
      const Candidate* cand = beam.at(i);
      (*this).insert(cand->id, cand->dist); // , cand->flag);
    }
  }

  // get the candidate from a specific position
  inline const Candidate* at(size_t pos) const {
    if (pos >= queue_.size()) return nullptr;
    return &queue_.at(pos);
  }

  // mark a candidate (as explored)
  inline bool mark(size_t pos) {
    if (pos >= queue_.size()) return false;
    queue_[pos].flag = true;
    return true;
  }

  // get the index of the next position (closest node where flag is false)
  // change this to maintain this iterator eventually
  inline size_t get_next() {
    size_t it = queue_.size();
    for (size_t i = 0; i < queue_.size(); i++) {
      if (queue_[i].flag == false) {
        it = i;
        break;
      }
    }
    return it;
  }

  // get the index of the next position (closest node where flag is false)
  // change this to maintain this iterator eventually
  inline size_t get_next_and_mark() {
    size_t it = get_next();
    mark(it);
    return it;
  }

  inline std::vector<Candidate> get_beam_vec() const { return queue_; }
  inline std::vector<pair_t> get_pair_vec() const { 
    std::vector<pair_t> vec_pairs;
    for (auto q : queue_) {
      vec_pairs.emplace_back(q.dist, q.id);
    }
    return vec_pairs; 
  }

  inline size_t size() const { return queue_.size(); }

  inline bool empty() const { return (queue_.size() == 0); }

  inline void clear() { queue_.clear(); }

  inline void resize(size_t max_size) {
    max_size_ = max_size;
    if (max_size_ < queue_.size()) {
      queue_.resize(max_size_);
    } else if (max_size > queue_.size()) {
      queue_.reserve(max_size_);
    }
  }

  inline void reset_marks() {
    for (size_t i = 0; i < queue_.size(); i++) {
      queue_[i].flag = false;
    }
  }

};  // class Beam


///@brief Sorted-vector beam with a cursor for the next unexpanded candidate.
///
/// The search visited list guarantees that each node is inserted at most once.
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

};

// Priority queue that ensures unique elements
class UniquePriorityQueue {
 public:
  std::priority_queue<pair_t> pq;
  std::unordered_set<index_t> set;  // Set to track unique elements

  // Insert element if not a duplicate
  inline bool push(pair_t pair) {
    if (set.find(pair.second) == set.end()) {
      pq.emplace(pair);
      set.insert(pair.second);
      return true;  // Successfully added
    }
    return false;  // Duplicate found, not added
  }

  // Check if the element is already in the set
  inline bool emplace(float fval, index_t uval) { return push(pair_t(fval, uval)); }
  inline bool emplace(std::pair<float, uint> val) { return emplace(val.first, val.second); }

  // Access the top element
  inline const std::pair<float, uint>& top() const { return pq.top(); }

  // Remove from the priority queue and set
  inline void pop() {
    set.erase(pq.top().second);
    pq.pop();
  }

  // Remove from the priority queue (but not set)
  inline void pop_fast() { pq.pop(); }

  // Check if the queue is empty
  inline bool empty() const { return pq.empty(); }

  // Get the size of the queue
  inline std::size_t size() const { return pq.size(); }

  inline void clear() {
    while (!pq.empty()) pq.pop();
    set.clear();
  }
};  // UniquePriorityQueue

};  // namespace swarm
