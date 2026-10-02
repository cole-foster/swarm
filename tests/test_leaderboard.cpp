#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN

#include <doctest.h>

#include <algorithm>
#include <swarm/leaderboard.hpp>
#include <thread>
#include <vector>

using namespace swarm;

namespace {

void publish(Leaderboard& leaderboard, size_t worker, const std::vector<float>& distances) {
  leaderboard.update(worker, distances.size(),
                     [&distances](size_t rank) { return distances[rank]; });
}

}  // namespace

TEST_CASE("Leaderboard initializes and resets every ranked worker row") {
  std::atomic<float> atomic_distance;
  CHECK(atomic_distance.is_lock_free());

  Leaderboard leaderboard(3, 3);
  std::vector<float> scratch(leaderboard.scratch_size());
  CHECK(leaderboard.size() == 3);
  CHECK(leaderboard.rank_count() == 3);
  CHECK(leaderboard.get_min_k() == MAX_FLOAT);
  CHECK(leaderboard.get_max_kw(0) == MAX_FLOAT);
  CHECK(leaderboard.get_best(0) == MAX_FLOAT);
  CHECK(leaderboard.get_rank_coverage(scratch) == MAX_FLOAT);
  CHECK(leaderboard.get_exact(scratch) == MAX_FLOAT);

  publish(leaderboard, 0, {1.0f, 2.0f, 9.0f});
  publish(leaderboard, 1, {3.0f, 5.0f, 7.0f});
  publish(leaderboard, 2, {4.0f, 6.0f, 8.0f});

  CHECK(leaderboard.get_k(0) == doctest::Approx(9.0f));
  CHECK(leaderboard.get_min_k() == doctest::Approx(7.0f));
  CHECK(leaderboard.get_max_kw(2) == doctest::Approx(4.0f));
  CHECK(leaderboard.get_best(2) == doctest::Approx(4.0f));
  CHECK(leaderboard.get_rank_coverage(scratch) == doctest::Approx(4.0f));
  CHECK(leaderboard.get_exact(scratch) == doctest::Approx(3.0f));
  CHECK(leaderboard.get_upperbound<ThresholdMode::OWN_K>(2, scratch) == doctest::Approx(8.0f));
  CHECK(leaderboard.get_upperbound<ThresholdMode::MIN_K>(2, scratch) == doctest::Approx(7.0f));
  CHECK(leaderboard.get_upperbound<ThresholdMode::MAX_KW>(2, scratch) == doctest::Approx(4.0f));
  CHECK(leaderboard.get_upperbound<ThresholdMode::BEST>(2, scratch) == doctest::Approx(4.0f));
  CHECK(leaderboard.get_upperbound<ThresholdMode::RANK>(2, scratch) == doctest::Approx(4.0f));
  CHECK(leaderboard.get_upperbound<ThresholdMode::EXACT>(2, scratch) == doctest::Approx(3.0f));

  leaderboard.reset();
  for (size_t worker = 0; worker < leaderboard.size(); ++worker) {
    for (size_t rank = 0; rank < leaderboard.rank_count(); ++rank) {
      CHECK(leaderboard.get(worker, rank) == MAX_FLOAT);
    }
  }
}

TEST_CASE("Leaderboard rejects empty dimensions") {
  CHECK_THROWS_AS(Leaderboard(0, 1), std::invalid_argument);
  CHECK_THROWS_AS(Leaderboard(1, 0), std::invalid_argument);
}

TEST_CASE("Leaderboard rows have cache-line separation") {
  Leaderboard leaderboard(4, 17);
  constexpr size_t slots_per_cache_line = 64 / sizeof(std::atomic<float>);
  CHECK(leaderboard.row_stride() % slots_per_cache_line == 0);
  CHECK(leaderboard.row_stride() >= leaderboard.rank_count() + slots_per_cache_line);
}

TEST_CASE("MAX_KW stays conservative until every worker has its local rank") {
  Leaderboard leaderboard(3, 5);
  leaderboard.update(0, 1, 2.0f);
  leaderboard.update(1, 1, 3.0f);
  CHECK(leaderboard.get_max_kw(0) == MAX_FLOAT);

  leaderboard.update(2, 1, 4.0f);
  CHECK(leaderboard.get_max_kw(0) == doctest::Approx(4.0f));
}

TEST_CASE("MAX_KW is capped by the requesting worker kth distance") {
  Leaderboard leaderboard(2, 2);
  publish(leaderboard, 0, {3.0f, 4.0f});
  publish(leaderboard, 1, {1000.0f, 1001.0f});

  CHECK(leaderboard.get_max_kw(0) == doctest::Approx(4.0f));
  CHECK(leaderboard.get_max_kw(1) == doctest::Approx(1000.0f));
}

TEST_CASE("Worker-local rank uses ceiling division") {
  CHECK(local_kw_rank(10, 5) == 2);
  CHECK(local_kw_rank(10, 3) == 4);
  CHECK(local_kw_rank(2, 4) == 1);
}

TEST_CASE("Rank coverage and exact selection upper-bound the true union kth distance") {
  const std::vector<std::vector<float>> beams = {
      {1.0f, 7.0f, 8.0f, 9.0f, 10.0f},
      {2.0f, 3.0f, 11.0f, 12.0f, 13.0f},
      {4.0f, 5.0f, 6.0f, 14.0f, 15.0f},
  };
  constexpr size_t k = 5;
  Leaderboard leaderboard(beams.size(), k);
  std::vector<float> scratch(leaderboard.scratch_size());
  std::vector<float> all;
  for (size_t worker = 0; worker < beams.size(); ++worker) {
    publish(leaderboard, worker, beams[worker]);
    all.insert(all.end(), beams[worker].begin(), beams[worker].end());
  }
  std::sort(all.begin(), all.end());
  const float true_k = all[k - 1];

  CHECK(true_k == doctest::Approx(5.0f));
  CHECK(leaderboard.rank_coverage(1, scratch) == doctest::Approx(10.0f));
  CHECK(leaderboard.rank_coverage(2, scratch) == doctest::Approx(8.0f));
  CHECK(leaderboard.rank_coverage(3, scratch) == doctest::Approx(7.0f));
  CHECK(leaderboard.get_rank_coverage(scratch) == doctest::Approx(7.0f));
  CHECK(leaderboard.get_exact(scratch) == doctest::Approx(true_k));
  CHECK(leaderboard.get_rank_coverage(scratch) >= true_k);
  CHECK(leaderboard.get_exact(scratch) >= true_k);
}

TEST_CASE("Rank coverage handles more workers than requested neighbors") {
  Leaderboard leaderboard(5, 3);
  std::vector<float> scratch(leaderboard.scratch_size());
  publish(leaderboard, 0, {1.0f});
  publish(leaderboard, 1, {2.0f});
  publish(leaderboard, 2, {3.0f});
  publish(leaderboard, 3, {100.0f});
  publish(leaderboard, 4, {200.0f});

  CHECK(leaderboard.rank_coverage(3, scratch) == doctest::Approx(3.0f));
  CHECK(leaderboard.get_rank_coverage(scratch) == doctest::Approx(3.0f));
  CHECK(leaderboard.get_exact(scratch) == doctest::Approx(3.0f));
}

TEST_CASE("Rank coverage skips later contributor counts with repeated ranks") {
  constexpr size_t workers = 12;
  constexpr size_t k = 10;
  Leaderboard leaderboard(workers, k);
  std::vector<float> scratch(leaderboard.scratch_size());
  for (size_t worker = 0; worker < workers; ++worker) {
    leaderboard.update(worker, k, [worker](size_t rank) {
      return static_cast<float>((rank + 1) * 10 + worker);
    });
  }

  // m=5 and m=6 both use local rank 2; the later selection cannot improve it.
  CHECK(leaderboard.rank_coverage(5, scratch) == doctest::Approx(24.0f));
  CHECK(leaderboard.rank_coverage(6, scratch) == doctest::Approx(25.0f));
  CHECK(leaderboard.get_rank_coverage(scratch) == doctest::Approx(19.0f));
  CHECK(leaderboard.get_exact(scratch) == doctest::Approx(19.0f));
}

TEST_CASE("Uniform rank coverage may be looser than unequal exact allocation") {
  Leaderboard leaderboard(3, 6);
  std::vector<float> scratch(leaderboard.scratch_size());
  publish(leaderboard, 0, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 100.0f});
  publish(leaderboard, 1, {6.0f, 100.0f, 101.0f, 102.0f, 103.0f, 104.0f});
  publish(leaderboard, 2, {100.0f, 101.0f, 102.0f, 103.0f, 104.0f, 105.0f});

  CHECK(leaderboard.get_rank_coverage(scratch) == doctest::Approx(100.0f));
  CHECK(leaderboard.get_exact(scratch) == doctest::Approx(6.0f));
}

TEST_CASE("Missing ranked values remain conservative") {
  Leaderboard leaderboard(3, 4);
  std::vector<float> scratch(leaderboard.scratch_size());
  publish(leaderboard, 0, {1.0f});
  publish(leaderboard, 1, {2.0f});

  CHECK(leaderboard.get_rank_coverage(scratch) == MAX_FLOAT);
  CHECK(leaderboard.get_exact(scratch) == MAX_FLOAT);

  publish(leaderboard, 2, {3.0f, 4.0f});
  CHECK(leaderboard.get_exact(scratch) == doctest::Approx(4.0f));
}

TEST_CASE("Threshold mode names accept evaluation-friendly spelling") {
  CHECK(threshold_mode_from_string("own_k") == ThresholdMode::OWN_K);
  CHECK(threshold_mode_from_string("min-k") == ThresholdMode::MIN_K);
  CHECK(threshold_mode_from_string("MAX_KW") == ThresholdMode::MAX_KW);
  CHECK(threshold_mode_from_string("best") == ThresholdMode::BEST);
  CHECK(threshold_mode_from_string("rank") == ThresholdMode::RANK);
  CHECK(threshold_mode_from_string("exact") == ThresholdMode::EXACT);
  CHECK(std::string(threshold_mode_name(ThresholdMode::RANK)) == "RANK");
  CHECK(std::string(threshold_mode_name(ThresholdMode::EXACT)) == "EXACT");
  CHECK_THROWS_AS(threshold_mode_from_string("centralized"), std::invalid_argument);
}

TEST_CASE("Workers may update independent ranked rows concurrently") {
  constexpr size_t workers = 8;
  constexpr size_t k = 4;
  Leaderboard leaderboard(workers, k);
  std::vector<std::thread> threads;
  threads.reserve(workers);
  for (size_t worker = 0; worker < workers; ++worker) {
    threads.emplace_back([worker, &leaderboard]() {
      for (size_t iteration = 0; iteration < 1000; ++iteration) {
        leaderboard.update(worker, k, [worker, iteration](size_t rank) {
          return static_cast<float>(1000 - iteration + worker * 10 + rank);
        });
      }
      leaderboard.update(worker, k,
                         [worker](size_t rank) { return static_cast<float>(100 + worker * 10 + rank); });
    });
  }
  for (std::thread& thread : threads) thread.join();

  std::vector<float> scratch(leaderboard.scratch_size());
  for (size_t worker = 0; worker < workers; ++worker) {
    for (size_t rank = 0; rank < k; ++rank) {
      CHECK(leaderboard.get(worker, rank) == doctest::Approx(static_cast<float>(100 + worker * 10 + rank)));
    }
  }
  CHECK(leaderboard.get_exact(scratch) == doctest::Approx(103.0f));
}

TEST_CASE("Relaxed readers remain conservative during concurrent monotonic updates") {
  constexpr size_t workers = 4;
  constexpr size_t k = 4;
  Leaderboard leaderboard(workers, k);
  std::vector<std::thread> threads;
  for (size_t worker = 0; worker < workers; ++worker) {
    threads.emplace_back([worker, &leaderboard]() {
      for (size_t step = 1000; step > 0; --step) {
        leaderboard.update(worker, k, [worker, step](size_t rank) {
          return static_cast<float>(worker * 10 + rank + step);
        });
      }
      leaderboard.update(worker, k,
                         [worker](size_t rank) { return static_cast<float>(worker * 10 + rank); });
    });
  }

  std::vector<float> scratch(leaderboard.scratch_size());
  for (size_t read = 0; read < 1000; ++read) {
    CHECK(leaderboard.get_exact(scratch) >= 3.0f);
    CHECK(leaderboard.get_rank_coverage(scratch) >= 3.0f);
  }
  for (std::thread& thread : threads) thread.join();
  CHECK(leaderboard.get_exact(scratch) == doctest::Approx(3.0f));
  CHECK(leaderboard.get_rank_coverage(scratch) == doctest::Approx(3.0f));
}
