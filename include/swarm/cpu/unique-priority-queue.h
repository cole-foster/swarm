#pragma once
/**
 * @file unique-priority-queue.hpp
 * @author Cole Foster (cole_foster@brown.edu)
 * @date 2024-10-26
 * 
 */
#include <queue>
#include <unordered_set>
#include <utility>
#include <cstdint>
#include <cmath>

typedef uint32_t uint;

namespace swarm {

///@brief The UniquePriorityQueue ensures unique elements within the queue
///
///
class UniquePriorityQueue {
public:
    std::priority_queue<std::pair<float,uint>> pq;          // Priority queue to store elements
    std::unordered_set<uint> seen;                          // Set to track unique elements

    UniquePriorityQueue() {};
    UniquePriorityQueue(UniquePriorityQueue& queue) {
        pq = queue.pq;
        seen = queue.seen;
    }
    UniquePriorityQueue(std::priority_queue<std::pair<float,uint>>& queue) {
        while (queue.size() > 0) {
            this->push(queue.top());
            queue.pop();
        }
    }

    // Add pair to the unique queue
    bool push(std::pair<float,uint> val) {
        return emplace(val.first, val.second);
    }

    // Add the arguments to the queue
    bool emplace(float fval, uint uval) {
        // Check if the element is already in the set
        if (seen.find(uval) == seen.end()) {
            pq.emplace(fval,uval);
            seen.insert(uval);
            return true; // Successfully added
        }
        return false; // Duplicate found, not added
    }

    // Access the top element
    const std::pair<float,uint>& top() const {
        return pq.top();
    }

    // Remove the top element, from the priority queue and the set
    void pop() {
        seen.erase(pq.top().second);
        pq.pop();
    }

    // Remove the top element without erasing from the set
    void pop_fast() {
        pq.pop();
    }

    // Check if the queue is empty
    bool empty() const {
        return pq.empty();
    }

    // Get the size of the queue
    std::size_t size() const {
        return pq.size();
    }
};


}