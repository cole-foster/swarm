// #pragma once
// ///@file queue.hpp
// ///@author Cole Foster (cole_foster@brown.edu)
// ///@brief
// ///@version 0.1
// ///@date 2025-10-24
// ///
// ///@copyright Copyright (c) 2025
// ///

// #include "common.hpp"
// #include <queue>

// namespace swarm {

// // using pair_t = std::pair<float, index_t> 

// // Normal queue to store/pop the largest values. Uses positive distances.
// class LargestFirstQueue {
//  public:
//   LargestFirstQueue() {
//     while (queue.size() > 0) queue.pop();
//   }
//   LargestFirstQueue(size_t max_size) {
//     max_size_ = size;
//     while (queue.size() > 0) queue.pop();
//   }
//   ~LargestFirstQueue() {};

//   void emplace(float dist, index_t index) {
//     queue.emplace(dist, index);
//   }

//   const pair_t& top() const {
//     queue.top();
//   }

//   const pair_t 




//  private:
//   std::priority_queue<pair_t> queue;
//   size_t max_size_{10000};

// };  // class Queue

// };  // namespace swarm