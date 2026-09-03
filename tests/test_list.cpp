#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN

#include <array>
#include <atomic>
#include <cstdint>
#include <thread>
#include <vector>

#include <doctest.h>
#include <swarm/list.hpp>

using namespace swarm;

TEST_CASE("TagArray implements the visited-list contract") {
  TagArray list(65);

  CHECK_FALSE(list.find(0));
  CHECK(list.insert(0));
  CHECK(list.find(0));
  CHECK_FALSE(list.insert(0));

  CHECK(list.insert(64));
  CHECK_FALSE(list.insert(64));

  list.reset();
  CHECK_FALSE(list.find(0));
  CHECK_FALSE(list.find(64));
  CHECK(list.insert(64));

  list.renew();
  CHECK_FALSE(list.find(64));
  CHECK(list.memory_bytes() == 65 * sizeof(uint8_t));
}

TEST_CASE("TagArray remains correct across uint8_t epoch wraparound") {
  TagArray list(2);
  for (size_t epoch = 0; epoch < 512 + 17; ++epoch) {
    CHECK(list.insert(1));
    CHECK_FALSE(list.insert(1));
    list.reset();
    CHECK_FALSE(list.find(1));
  }
}

#ifndef NDEBUG
TEST_CASE("TagArray accepts its highest valid index in debug builds") {
  TagArray list(4);
  CHECK(list.insert(3));
}
#endif

TEST_CASE("AtomicVisitedBitset implements the visited-list contract") {
  AtomicVisitedBitset list(65);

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
  CHECK(list.memory_bytes() == 2 * sizeof(std::atomic<uint64_t>));
}

#ifndef NDEBUG
TEST_CASE("AtomicVisitedBitset accepts its highest valid index in debug builds") {
  AtomicVisitedBitset list(4);
  CHECK(list.insert(3));
}
#endif

TEST_CASE("AtomicVisitedBitset gives exactly one thread a concurrent claim") {
  constexpr size_t thread_count = 16;
  AtomicVisitedBitset list(65);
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

TEST_CASE("AtomicVisitedBitset preserves different bits under same-word contention") {
  constexpr size_t thread_count = 16;
  AtomicVisitedBitset list(64);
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
