#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN

#include <doctest.h>

#include <algorithm>
#include <swarm/leaderboard.hpp>
#include <thread>
#include <vector>

using namespace swarm;

TEST_CASE("Leaderboard initializes and resets every worker bound") {
  std::atomic<float> atomic_distance;
  CHECK(atomic_distance.is_lock_free());

  Leaderboard leaderboard(3);
  CHECK(leaderboard.size() == 3);
  CHECK(leaderboard.get_min_k() == MAX_FLOAT);
  CHECK(leaderboard.get_max_kw(0) == MAX_FLOAT);
  CHECK(leaderboard.get_best(0) == MAX_FLOAT);

  leaderboard.update_k(0, 9.0f);
  leaderboard.update_k(1, 7.0f);
  leaderboard.update_k(2, 8.0f);
  leaderboard.update_kw(0, 2.0f);
  leaderboard.update_kw(1, 5.0f);
  leaderboard.update_kw(2, 4.0f);

  CHECK(leaderboard.get_k(0) == doctest::Approx(9.0f));
  CHECK(leaderboard.get_min_k() == doctest::Approx(7.0f));
  CHECK(leaderboard.get_max_kw(0) == doctest::Approx(5.0f));
  CHECK(leaderboard.get_best(0) == doctest::Approx(5.0f));
  CHECK(leaderboard.get_upperbound<ThresholdMode::OWN_K>(2) == doctest::Approx(8.0f));
  CHECK(leaderboard.get_upperbound<ThresholdMode::MIN_K>(2) == doctest::Approx(7.0f));
  CHECK(leaderboard.get_upperbound<ThresholdMode::MAX_KW>(2) == doctest::Approx(5.0f));
  CHECK(leaderboard.get_upperbound<ThresholdMode::BEST>(2) == doctest::Approx(5.0f));

  leaderboard.reset();
  for (size_t worker = 0; worker < leaderboard.size(); ++worker) {
    CHECK(leaderboard.get_k(worker) == MAX_FLOAT);
  }
  CHECK(leaderboard.get_min_k() == MAX_FLOAT);
  CHECK(leaderboard.get_max_kw(0) == MAX_FLOAT);
}

TEST_CASE("MAX_KW stays conservative until every worker has its local rank") {
  Leaderboard leaderboard(3);
  leaderboard.update_kw(0, 2.0f);
  leaderboard.update_kw(1, 3.0f);
  CHECK(leaderboard.get_max_kw(0) == MAX_FLOAT);

  leaderboard.update_kw(2, 4.0f);
  CHECK(leaderboard.get_max_kw(0) == doctest::Approx(4.0f));
}

TEST_CASE("MAX_KW is capped by the requesting worker's kth distance") {
  Leaderboard leaderboard(2);
  leaderboard.update_k(0, 4.0f);
  leaderboard.update_k(1, 1001.0f);
  leaderboard.update_kw(0, 3.0f);
  leaderboard.update_kw(1, 1000.0f);

  CHECK(leaderboard.get_max_kw(0) == doctest::Approx(4.0f));
  CHECK(leaderboard.get_max_kw(1) == doctest::Approx(1000.0f));
}

TEST_CASE("Worker-local rank uses ceiling division") {
  CHECK(local_kw_rank(10, 5) == 2);
  CHECK(local_kw_rank(10, 3) == 4);
  CHECK(local_kw_rank(2, 4) == 1);
}

TEST_CASE("Both aggregate formulas upper-bound the true union kth distance") {
  // k=5, w=3, so each MAX_KW contribution uses rank ceil(5/3)=2.
  const std::vector<std::vector<float>> beams = {
      {1.0f, 7.0f, 8.0f, 9.0f, 10.0f},
      {2.0f, 3.0f, 11.0f, 12.0f, 13.0f},
      {4.0f, 5.0f, 6.0f, 14.0f, 15.0f},
  };
  constexpr size_t k = 5;
  constexpr size_t workers = 3;
  const size_t local_rank = local_kw_rank(k, workers);

  Leaderboard leaderboard(workers);
  std::vector<float> all;
  for (size_t worker = 0; worker < workers; ++worker) {
    leaderboard.update_k(worker, beams[worker][k - 1]);
    leaderboard.update_kw(worker, beams[worker][local_rank - 1]);
    all.insert(all.end(), beams[worker].begin(), beams[worker].end());
  }
  std::sort(all.begin(), all.end());
  const float true_k = all[k - 1];

  CHECK(leaderboard.get_min_k() >= true_k);
  for (size_t worker = 0; worker < workers; ++worker) {
    CHECK(leaderboard.get_max_kw(worker) >= true_k);
    CHECK(leaderboard.get_best(worker) >= true_k);
  }
}

TEST_CASE("Threshold mode names accept evaluation-friendly spelling") {
  CHECK(threshold_mode_from_string("own_k") == ThresholdMode::OWN_K);
  CHECK(threshold_mode_from_string("min-k") == ThresholdMode::MIN_K);
  CHECK(threshold_mode_from_string("MAX_KW") == ThresholdMode::MAX_KW);
  CHECK(threshold_mode_from_string("best") == ThresholdMode::BEST);
  CHECK(std::string(threshold_mode_name(ThresholdMode::BEST)) == "BEST");
  CHECK_THROWS_AS(threshold_mode_from_string("centralized"), std::invalid_argument);
}

TEST_CASE("Workers may update independent slots concurrently") {
  constexpr size_t workers = 8;
  Leaderboard leaderboard(workers);
  std::vector<std::thread> threads;
  threads.reserve(workers);
  for (size_t worker = 0; worker < workers; ++worker) {
    threads.emplace_back([worker, &leaderboard]() {
      for (size_t iteration = 0; iteration < 1000; ++iteration) {
        leaderboard.update_k(worker, static_cast<float>(iteration + 100 + worker));
        leaderboard.update_kw(worker, static_cast<float>(iteration + 10 + worker));
      }
      leaderboard.update_k(worker, static_cast<float>(100 + worker));
      leaderboard.update_kw(worker, static_cast<float>(10 + worker));
    });
  }
  for (std::thread& thread : threads) thread.join();

  CHECK(leaderboard.get_min_k() == doctest::Approx(100.0f));
  CHECK(leaderboard.get_max_kw(0) == doctest::Approx(17.0f));
  CHECK(leaderboard.get_best(0) == doctest::Approx(17.0f));
}
