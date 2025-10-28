#pragma once
///@file queue.hpp
///@author Cole Foster (cole_foster@brown.edu)
///@brief
///@version 0.1
///@date 2025-10-24
///
///@copyright Copyright (c) 2025
///
#include "common.hpp"

#include <queue>
#include <unordered_set>
#include <utility>

namespace swarm {

// Priority queue that ensures unique elements
class UniquePriorityQueue {
 public:
  std::priority_queue<pair_t> pq;
  std::unordered_set<index_t> set;      // Set to track unique elements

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
  inline bool emplace(float fval, index_t uval) {
    return push(pair_t(fval, uval));
  }
  inline bool emplace(std::pair<float, uint> val) { return emplace(val.first, val.second); }

  // Access the top element
  inline const std::pair<float, uint>& top() const { return pq.top(); }

  // Remove from the priority queue and set  
  inline void pop() {
    set.erase(pq.top().second);
    pq.pop();
  }

  // Remove from the priority queue (but not set)
  inline void pop_fast() {
    pq.pop();
  }

  // Check if the queue is empty
  inline bool empty() const { return pq.empty(); }

  // Get the size of the queue
  inline std::size_t size() const { return pq.size(); }
};  // UniquePriorityQueue

};  // namespace swarm