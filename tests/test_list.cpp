#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN

#include <swarm/common.hpp>
#include <doctest.h>
#include <swarm/list.hpp>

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

#ifndef NDEBUG
TEST_CASE("TagArray out-of-bounds asserts (debug only)") {
  const size_t N = 4;
  TagArray tags(N);

  // NOTE: insert() uses assert() for bounds in debug builds.
  // Asserts terminate the process and cannot be caught with CHECK_THROWS.
  // Do NOT call tags.insert(N) here or the test binary will abort.
  // We keep this test as a placeholder to document the behavior.
  CHECK(tags.insert(static_cast<index_t>(N - 1)) == true);
}
#endif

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

// --- TagArrayShared tests ---

TEST_CASE("TagArrayShared basic insert semantics") {
  const size_t N = 10;
  TagArrayShared tags(N);

  // First insert of index 3 should return true
  CHECK(tags.insert(3) == true);
  // Second insert of the same index should return false (already present)
  CHECK(tags.insert(3) == false);

  // Different index should behave similarly
  CHECK(tags.insert(0) == true);
  CHECK(tags.insert(0) == false);
}

#ifndef NDEBUG
TEST_CASE("TagArrayShared out-of-bounds asserts (debug only)") {
  const size_t N = 4;
  TagArrayShared tags(N);
  // As above, do not call insert(N) here; it would abort via assert.
  CHECK(tags.insert(static_cast<index_t>(N - 1)) == true);
}
#endif

TEST_CASE("TagArrayShared reset advances tag and clears logical set") {
  const size_t N = 5;
  TagArrayShared tags(N);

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
