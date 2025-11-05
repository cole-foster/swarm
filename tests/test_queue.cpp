#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN

#include <swarm/common.hpp>
#include <doctest.h>
#include <swarm/queue.hpp>

using namespace swarm;

TEST_CASE("UniquePriorityQueue basic uniqueness and size") {
  UniquePriorityQueue upq;

  // First insert of index 3 should succeed
  CHECK(upq.push({5.0f, static_cast<index_t>(3)}) == true);
  CHECK(upq.size() == 1);

  // Duplicate index should be rejected
  CHECK(upq.push({7.0f, static_cast<index_t>(3)}) == false);
  CHECK(upq.size() == 1);

  // Different index should succeed
  CHECK(upq.emplace(6.0f, static_cast<index_t>(1)) == true);
  CHECK(upq.size() == 2);
}

TEST_CASE("UniquePriorityQueue top is max by distance") {
  UniquePriorityQueue upq;
  upq.emplace(1.0f, static_cast<index_t>(10));
  upq.emplace(3.0f, static_cast<index_t>(11));
  upq.emplace(2.0f, static_cast<index_t>(12));

  // Max-heap by first (distance)
  CHECK(upq.top().first == doctest::Approx(3.0f));
  CHECK(upq.top().second == static_cast<index_t>(11));
}

TEST_CASE("UniquePriorityQueue pop removes from set; pop_fast does not") {
  UniquePriorityQueue upq;
  const index_t idx = 5;

  // Insert once
  CHECK(upq.emplace(10.0f, idx) == true);
  CHECK_FALSE(upq.empty());

  SUBCASE("pop removes from set allowing reinsertion") {
    upq.pop();
    CHECK(upq.empty());
    // Reinserting the same index should now succeed (set cleared)
    CHECK(upq.emplace(2.0f, idx) == true);
    CHECK(upq.size() == 1);
  }

  SUBCASE("pop_fast leaves set entry blocking reinsertion") {
    upq.pop_fast();
    // Queue is empty but index remains in set, so reinsertion should fail
    CHECK(upq.empty());
    CHECK(upq.emplace(2.0f, idx) == false);
    // Pushing a different index should still work
    CHECK(upq.emplace(1.0f, static_cast<index_t>(idx + 1)) == true);
  }
}
