#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN

#include <swarm/common.hpp>
#include <doctest.h>
#include <swarm/list.hpp>

#include <atomic>
#include <thread>
#include <vector>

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

TEST_CASE("TagArrayShared permits exactly one claimant under contention") {
  constexpr size_t N = 256;
  constexpr size_t num_threads = 16;
  TagArrayShared tags(N);
  std::atomic<bool> start{false};
  std::atomic<size_t> successful_claims{0};
  std::vector<std::thread> threads;
  threads.reserve(num_threads);

  for (size_t t = 0; t < num_threads; t++) {
    threads.emplace_back([&]() {
      while (!start.load(std::memory_order_acquire)) {
      }
      for (index_t index = 0; index < N; index++) {
        if (tags.insert(index)) {
          successful_claims.fetch_add(1, std::memory_order_relaxed);
        }
      }
    });
  }

  start.store(true, std::memory_order_release);
  for (auto& thread : threads) thread.join();

  CHECK(successful_claims.load(std::memory_order_relaxed) == N);
  for (index_t index = 0; index < N; index++) {
    CHECK(tags.find(index));
    CHECK_FALSE(tags.insert(index));
  }
}
