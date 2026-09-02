#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN

#include <array>
#include <atomic>
#include <cstdint>
#include <thread>
#include <vector>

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

template <typename List>
void check_common_list_contract() {
  List list(65);
  CHECK_FALSE(list.find(0));
  CHECK(list.insert(0));
  CHECK(list.find(0));
  CHECK_FALSE(list.insert(0));

  CHECK(list.insert(63));
  CHECK(list.insert(64));
  CHECK_FALSE(list.insert(63));
  CHECK_FALSE(list.insert(64));

  list.reset();
  CHECK_FALSE(list.find(0));
  CHECK_FALSE(list.find(63));
  CHECK_FALSE(list.find(64));
  CHECK(list.insert(64));

  list.renew();
  CHECK_FALSE(list.find(64));
}

TEST_CASE("all shared visited lists implement the same contract") {
  check_common_list_contract<TagArrayShared16>();
  check_common_list_contract<TagArrayShared8>();
  check_common_list_contract<AtomicBitsetFetchOr>();
  check_common_list_contract<AtomicBitsetCompareExchange>();
  check_common_list_contract<AtomicBitsetFetchOrSeqCst>();
}

template <typename List>
void check_repeated_reset(size_t reset_count) {
  List list(2);
  for (size_t epoch = 0; epoch < reset_count; ++epoch) {
    CHECK(list.insert(1));
    CHECK_FALSE(list.insert(1));
    list.reset();
    CHECK_FALSE(list.find(1));
  }
}

TEST_CASE("atomic tag arrays remain correct across epoch wraparound") {
  // Exercise more than two complete uint8_t epoch cycles and one uint16_t cycle.
  check_repeated_reset<TagArrayShared8>(512 + 17);
  check_repeated_reset<TagArrayShared16>(65536 + 17);
}

template <typename List>
void check_exactly_one_concurrent_claim() {
  constexpr size_t thread_count = 16;
  List list(65);
  std::atomic<size_t> ready{0};
  std::atomic<bool> start{false};
  std::atomic<size_t> successful_claims{0};
  std::vector<std::thread> threads;
  threads.reserve(thread_count);

  for (size_t thread = 0; thread < thread_count; ++thread) {
    threads.emplace_back([&] {
      ready.fetch_add(1, std::memory_order_relaxed);
      while (!start.load(std::memory_order_acquire)) {
      }
      if (list.insert(17)) successful_claims.fetch_add(1, std::memory_order_relaxed);
    });
  }

  while (ready.load(std::memory_order_acquire) != thread_count) {
  }
  start.store(true, std::memory_order_release);
  for (auto& thread : threads) thread.join();

  CHECK(successful_claims.load() == 1);
  CHECK(list.find(17));
}

TEST_CASE("all shared visited lists provide exactly one concurrent claim") {
  check_exactly_one_concurrent_claim<TagArrayShared16>();
  check_exactly_one_concurrent_claim<TagArrayShared8>();
  check_exactly_one_concurrent_claim<AtomicBitsetFetchOr>();
  check_exactly_one_concurrent_claim<AtomicBitsetCompareExchange>();
  check_exactly_one_concurrent_claim<AtomicBitsetFetchOrSeqCst>();
}

template <typename List>
void check_same_word_concurrency() {
  constexpr size_t thread_count = 16;
  List list(64);
  std::array<bool, thread_count> first_insert{};
  std::array<bool, thread_count> second_insert{};
  std::vector<std::thread> threads;
  threads.reserve(thread_count);

  for (size_t index = 0; index < thread_count; ++index) {
    threads.emplace_back([&, index] {
      first_insert[index] = list.insert(static_cast<index_t>(index));
      second_insert[index] = list.insert(static_cast<index_t>(index));
    });
  }
  for (auto& thread : threads) thread.join();
  for (size_t index = 0; index < thread_count; ++index) {
    CHECK(first_insert[index]);
    CHECK_FALSE(second_insert[index]);
    CHECK(list.find(static_cast<index_t>(index)));
  }
}

TEST_CASE("atomic bitsets preserve different bits under same-word contention") {
  check_same_word_concurrency<AtomicBitsetFetchOr>();
  check_same_word_concurrency<AtomicBitsetCompareExchange>();
  check_same_word_concurrency<AtomicBitsetFetchOrSeqCst>();
}

TEST_CASE("visited-list names parse and report memory") {
  CHECK(visited_list_type_from_string("tag16") == VisitedListType::Tag16);
  CHECK(visited_list_type_from_string("tag8") == VisitedListType::Tag8);
  CHECK(visited_list_type_from_string("bitset-fetch-or") == VisitedListType::AtomicBitsetFetchOr);
  CHECK(visited_list_type_from_string("bitset-cas") == VisitedListType::AtomicBitsetCompareExchange);
  CHECK(visited_list_type_from_string("bitset-fetch-or-seq-cst") ==
        VisitedListType::AtomicBitsetFetchOrSeqCst);
  CHECK_THROWS_AS(visited_list_type_from_string("unknown"), std::invalid_argument);

  CHECK(visited_list_memory_bytes(65, VisitedListType::Tag16) ==
        65 * sizeof(std::atomic<uint16_t>));
  CHECK(visited_list_memory_bytes(65, VisitedListType::Tag8) ==
        65 * sizeof(std::atomic<uint8_t>));
  CHECK(visited_list_memory_bytes(65, VisitedListType::AtomicBitsetFetchOr) ==
        2 * sizeof(std::atomic<uint64_t>));
}

TEST_CASE("runtime owner dispatches to the selected concrete list") {
  for (VisitedListType type : {VisitedListType::Tag16, VisitedListType::Tag8,
                               VisitedListType::AtomicBitsetFetchOr,
                               VisitedListType::AtomicBitsetCompareExchange,
                               VisitedListType::AtomicBitsetFetchOrSeqCst}) {
    SharedVisitedList list(65, type);
    CHECK(std::string(list.name()) == to_string(type));
    CHECK(list.visit([](auto& concrete) { return concrete.insert(64); }));
    CHECK_FALSE(list.visit([](auto& concrete) { return concrete.insert(64); }));
    list.reset();
    CHECK(list.visit([](auto& concrete) { return concrete.insert(64); }));
  }
}
