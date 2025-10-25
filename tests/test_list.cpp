#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN

#include "common.hpp"
#include "doctest.h"
#include "list.hpp"

using namespace swarm;

TEST_CASE("TagArray basic insert semantics") {
  const size_t N = 10;
  TagArray tags(N);

  // First insert of index 3 should return true
  CHECK(tags.insert(3) == true);
  // Second insert of the same index should return false (already present)
  CHECK(tags.insert(3) == false);

  // Different index should behave similarly
  CHECK(tags.insert(0) == true);
  CHECK(tags.insert(0) == false);
}

TEST_CASE("TagArray out-of-bounds throws") {
  const size_t N = 4;
  TagArray tags(N);

  CHECK_THROWS_AS(tags.insert(static_cast<index_t>(N)), std::runtime_error);
  // largest valid index is N-1
  CHECK(tags.insert(static_cast<index_t>(N - 1)) == true);
}

TEST_CASE("TagArray reset advances tag and clears logical set") {
  const size_t N = 5;
  TagArray tags(N);

  // Insert a couple
  CHECK(tags.insert(1) == true);
  CHECK(tags.insert(4) == true);
  // Re-inserting now should be false
  CHECK(tags.insert(1) == false);
  CHECK(tags.insert(4) == false);

  // Reset should make them appear absent again without touching memory
  tags.reset();

  // After reset, the same indices should be considered not present -> true on insert
  CHECK(tags.insert(1) == true);
  CHECK(tags.insert(4) == true);
  // And again idempotent per tag epoch
  CHECK(tags.insert(1) == false);
  CHECK(tags.insert(4) == false);
}
