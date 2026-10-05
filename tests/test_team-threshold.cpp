#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN

#include <doctest.h>

#include <cmath>
#include <swarm/queue.hpp>
#include <swarm/team-threshold.hpp>
#include <thread>
#include <vector>

using namespace swarm;

TEST_CASE("TeamThreshold resets and only decreases") {
  std::atomic<float> atomic_distance;
  CHECK(atomic_distance.is_lock_free());

  TeamThreshold threshold;
  CHECK(std::isinf(threshold.load()));

  threshold.publish(20.0f);
  threshold.publish(30.0f);
  CHECK(threshold.load() == doctest::Approx(20.0f));
  threshold.publish(10.0f);
  CHECK(threshold.load() == doctest::Approx(10.0f));

  threshold.reset();
  CHECK(std::isinf(threshold.load()));
}

TEST_CASE("TeamThreshold accepts concurrent atomic-min publication") {
  constexpr size_t workers = 16;
  constexpr size_t publications = 1000;
  TeamThreshold threshold;
  std::vector<std::thread> threads;
  threads.reserve(workers);

  for (size_t worker = 0; worker < workers; ++worker) {
    threads.emplace_back([worker, &threshold]() {
      for (size_t step = publications; step > 0; --step) {
        threshold.publish(static_cast<float>(worker * publications + step));
      }
    });
  }
  for (std::thread& thread : threads) thread.join();

  CHECK(threshold.load() == doctest::Approx(1.0f));
}

TEST_CASE("A threshold tightened after insertion rejects stolen expansion") {
  TeamThreshold threshold;
  threshold.publish(10.0f);
  constexpr float gamma = 0.0f;
  constexpr float stolen_distance = 9.0f;
  CHECK(is_adaptive_candidate_eligible(stolen_distance, gamma,
                                       threshold.load()));

  SearchBeam thief_beam;
  Candidate stolen(42, stolen_distance, true);
  REQUIRE(thief_beam.insert(stolen));
  threshold.publish(5.0f);

  bool expanded_neighbors = false;
  if (is_adaptive_candidate_eligible(stolen.dist, gamma, threshold.load())) {
    expanded_neighbors = true;
  }
  CHECK_FALSE(expanded_neighbors);
  REQUIRE(thief_beam.size() == 1);
  CHECK(thief_beam.at(0)->flag);
}
