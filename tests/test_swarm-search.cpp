#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN

#include <algorithm>
#include <limits>
#include <swarm/common.hpp>
#include <swarm/dataset.hpp>
#include <doctest.h>
#include <swarm/graph.hpp>
#include <swarm/swarm-search.hpp>
#include <unordered_set>

using namespace swarm;

TEST_CASE("OpenMP beam search reuses one visited list per configured team") {
  constexpr size_t n = 40;
  constexpr size_t dimension = 1;
  constexpr size_t degree = n - 1;
  constexpr size_t stride = degree + 1;

  std::vector<data_t> data(n);
  std::vector<index_t> graph_data(n * stride);
  for (index_t i = 0; i < n; i++) {
    data[i] = static_cast<data_t>(i);
    graph_data[i * stride] = degree;
    size_t position = i * stride + 1;
    for (index_t neighbor = 0; neighbor < n; neighbor++) {
      if (neighbor != i) graph_data[position++] = neighbor;
    }
  }

  Dataset dataset(data.data(), n, dimension, DistanceType::L2);
  Graph graph(graph_data.data(), n, degree);
  SwarmSearch searcher(&dataset, &graph);
  searcher.set_start_nodes(0, {0});
  searcher.SP_.k = 3;
  searcher.SP_.beam_width = 8;

  const std::vector<index_t> query_ids = {3, 7, 11, 19, 23, 31, 39};
  std::vector<const data_t*> queries;
  for (const index_t query_id : query_ids) {
    queries.push_back(dataset.get_index_data_ptr(query_id));
  }

  std::vector<std::vector<pair_t>> sequential_results;
  std::vector<std::vector<pair_t>> parallel_results;
  std::vector<double> latencies;

  CHECK_THROWS_AS(searcher.spawn_beam_threads(0), std::invalid_argument);

  searcher.spawn_beam_threads(1);
  searcher.metrics_hops_.store(0);
  searcher.metrics_distance_computations_.store(0);
  searcher.search_beam(queries, sequential_results, latencies);
  const size_t sequential_hops = searcher.metrics_hops_.load();
  const size_t sequential_distances = searcher.metrics_distance_computations_.load();

  // Reinitializing with three teams must prepare exactly three independent
  // visited lists. Seven queries also exercises uneven static scheduling.
  searcher.spawn_beam_threads(3);
  searcher.metrics_hops_.store(0);
  searcher.metrics_distance_computations_.store(0);
  searcher.search_beam(queries, parallel_results, latencies);
  CHECK(parallel_results == sequential_results);
  CHECK(searcher.metrics_hops_.load() == sequential_hops);
  CHECK(searcher.metrics_distance_computations_.load() == sequential_distances);
  CHECK(latencies.size() == queries.size());
  for (size_t q = 0; q < query_ids.size(); q++) {
    REQUIRE(parallel_results[q].size() == searcher.SP_.k);
    std::vector<pair_t> expected;
    expected.reserve(n);
    for (index_t node = 0; node < n; ++node) {
      expected.emplace_back(dataset.compute_distance(query_ids[q], node), node);
    }
    std::sort(expected.begin(), expected.end());
    expected.resize(searcher.SP_.k);
    CHECK(parallel_results[q] == expected);
  }

  // A second batch exercises TagArray reuse rather than allocation in search.
  std::vector<std::vector<pair_t>> repeated_results;
  searcher.search_beam(queries, repeated_results, latencies);
  CHECK(repeated_results == parallel_results);

  searcher.kill_beam_threads();
  CHECK_THROWS_AS(searcher.search_beam(queries, repeated_results, latencies), std::runtime_error);
}

TEST_CASE("Swarm workers stop at their local beam width") {
  constexpr size_t n = 8;
  constexpr size_t dimension = 1;
  constexpr size_t degree = n - 1;
  constexpr size_t stride = degree + 1;

  std::vector<data_t> data(n);
  std::vector<index_t> graph_data(n * stride);
  for (index_t node = 0; node < n; ++node) {
    data[node] = static_cast<data_t>(node);
    graph_data[node * stride] = degree;
    size_t position = node * stride + 1;
    for (index_t neighbor = 0; neighbor < n; ++neighbor) {
      if (neighbor != node) graph_data[position++] = neighbor;
    }
  }

  Dataset dataset(data.data(), n, dimension, DistanceType::L2);
  Graph graph(graph_data.data(), n, degree);
  SwarmSearch searcher(&dataset, &graph);
  searcher.set_start_nodes(0, {0});
  searcher.SP_.k = 3;
  searcher.SP_.beam_width = 1;

  // Starting at the exact nearest neighbor keeps every discovered candidate
  // after beam position zero, so the next iteration reaches the width cutoff.
  const data_t query[dimension] = {0.0f};
  const std::vector<const data_t*> queries = {query};
  std::vector<std::vector<pair_t>> results;
  std::vector<double> latencies;

  searcher.spawn_threads(1, 1);
  searcher.metrics_hops_.store(0);
  searcher.metrics_distance_computations_.store(0);
  searcher.search(queries, results, latencies);

  // One initialization hop plus exactly one graph expansion.
  CHECK(searcher.metrics_hops_.load() == 2);
  CHECK(searcher.metrics_distance_computations_.load() == n);
  REQUIRE(results.size() == 1);
  REQUIRE(results[0].size() == searcher.SP_.k);
  searcher.kill_threads();
}

TEST_CASE("Adaptive termination replaces beam-width termination in both search paths") {
  constexpr size_t n = 4;
  constexpr size_t dimension = 1;
  constexpr size_t max_degree = 2;

  // Node 3 is closer than node 1 but is reachable only by expanding node 1.
  // Node 2 is considered first and then pruned when node 1 tightens d_k.
  const std::vector<data_t> data = {0.0f, 1.0f, 2.0f, 0.5f};
  const std::vector<index_t> graph_data = {
      2, 2, 1,
      1, 3, 0,
      1, 2, 0,
      1, 3, 0,
  };

  Dataset dataset(data.data(), n, dimension, DistanceType::L2);
  Graph graph(graph_data.data(), n, max_degree);
  SwarmSearch searcher(&dataset, &graph);
  searcher.set_start_nodes(0, {0});
  searcher.SP_.k = 2;
  searcher.SP_.beam_width = 1;
  searcher.SP_.gamma = 0.0f;

  const data_t query[dimension] = {0.0f};
  const std::vector<const data_t*> queries = {query};
  const std::vector<pair_t> expected = {{0.0f, 0}, {0.25f, 3}};
  std::vector<std::vector<pair_t>> beam_results;
  std::vector<std::vector<pair_t>> swarm_results;
  std::vector<double> latencies;

  searcher.spawn_beam_threads(1);
  searcher.search_beam(queries, beam_results, latencies);
  searcher.kill_beam_threads();

  searcher.spawn_threads(1, 1);
  searcher.search(queries, swarm_results, latencies);
  searcher.kill_threads();

  REQUIRE(beam_results.size() == 1);
  REQUIRE(swarm_results.size() == 1);
  CHECK(beam_results[0] == expected);
  CHECK(swarm_results[0] == expected);
}

TEST_CASE("Adaptive gamma validation rejects negative and non-finite values") {
  constexpr data_t data[] = {0.0f};
  constexpr index_t graph_data[] = {1, 0};
  Dataset dataset(data, 1, 1, DistanceType::L2);
  Graph graph(graph_data, 1, 1);
  SwarmSearch searcher(&dataset, &graph);
  searcher.set_start_nodes(0, {0});

  const std::vector<const data_t*> queries = {data};
  std::vector<std::vector<pair_t>> results;
  std::vector<double> latencies;

  searcher.spawn_beam_threads(1);
  searcher.SP_.gamma = -0.1f;
  CHECK_THROWS_AS(searcher.search_beam(queries, results, latencies), std::invalid_argument);
  searcher.SP_.gamma = std::numeric_limits<float>::infinity();
  CHECK_THROWS_AS(searcher.search_beam(queries, results, latencies), std::invalid_argument);
  searcher.kill_beam_threads();
}

TEST_CASE("SwarmSearch returns sorted unique results") {
  constexpr size_t n = 24;
  constexpr size_t dimension = 1;
  constexpr size_t degree = n - 1;
  constexpr size_t stride = degree + 1;

  std::vector<data_t> data(n);
  std::vector<index_t> graph_data(n * stride);
  for (index_t i = 0; i < n; ++i) {
    data[i] = static_cast<data_t>(i);
    graph_data[i * stride] = degree;
    size_t position = i * stride + 1;
    for (index_t neighbor = 0; neighbor < n; ++neighbor) {
      if (neighbor != i) graph_data[position++] = neighbor;
    }
  }

  Dataset dataset(data.data(), n, dimension, DistanceType::L2);
  Graph graph(graph_data.data(), n, degree);
  SwarmSearch searcher(&dataset, &graph);
  searcher.set_start_nodes(0, {0});
  searcher.SP_.k = 3;
  searcher.SP_.beam_width = 8;

  const std::vector<index_t> query_ids = {3, 11, 20};
  std::vector<const data_t*> queries;
  for (index_t query_id : query_ids) queries.push_back(dataset.get_index_data_ptr(query_id));

  {
    ThreadPool initialized_pool(&searcher, 2, 2);
    REQUIRE(initialized_pool.thread_info_.size() == 4);
    REQUIRE(initialized_pool.team_info_.size() == 2);
    REQUIRE(initialized_pool.query_counter_ != nullptr);
    CHECK(initialized_pool.query_counter_->load() == 0);
    for (size_t global_thread = 0; global_thread < 4; ++global_thread) {
      REQUIRE(initialized_pool.thread_info_[global_thread] != nullptr);
      CHECK(initialized_pool.thread_info_[global_thread]->thread_id_ ==
            global_thread % 2);
      CHECK(initialized_pool.thread_info_[global_thread]->team_id_ ==
            global_thread / 2);
    }
    for (size_t team_id = 0; team_id < 2; ++team_id) {
      REQUIRE(initialized_pool.team_info_[team_id] != nullptr);
      const TeamContext& team = *initialized_pool.team_info_[team_id];
      CHECK(team.query_id_.load() == team_id);
      REQUIRE(team.search_beams_.size() == 2);
      for (size_t thread = 0; thread < 2; ++thread) {
        const size_t global_thread = team_id * 2 + thread;
        CHECK(team.search_beams_[thread] ==
              &initialized_pool.thread_info_[global_thread]->search_beam_);
      }
    }
  }

  searcher.spawn_threads(1, 1);

  std::vector<double> latencies;
  std::vector<std::vector<pair_t>> results;
  searcher.search(queries, results, latencies);
  REQUIRE(results.size() == query_ids.size());
  CHECK(latencies.size() == query_ids.size());
  for (size_t query = 0; query < query_ids.size(); ++query) {
    REQUIRE(results[query].size() == searcher.SP_.k);
    CHECK(results[query][0].second == query_ids[query]);
  }
  searcher.kill_threads();

  // Exercise multiple workers sharing the CAS visited list.
  for (size_t worker = 0; worker < 4; ++worker) {
    searcher.set_start_nodes(worker, {static_cast<index_t>(worker)});
  }
  searcher.spawn_threads(4, 1);
  searcher.search(queries, results, latencies);
  REQUIRE(results.size() == query_ids.size());
  for (const auto& query_results : results) {
    CHECK(std::is_sorted(query_results.begin(), query_results.end()));
    std::unordered_set<index_t> result_ids;
    for (const pair_t& result : query_results) CHECK(result_ids.insert(result.second).second);
  }
  searcher.kill_threads();

  // Exercise two independently initialized teams, then reuse their NUMA-local
  // contexts and shared team storage for another batch.
  searcher.spawn_threads(2, 2);
  std::vector<std::vector<pair_t>> first_multi_team_results;
  std::vector<std::vector<pair_t>> repeated_multi_team_results;
  searcher.search(queries, first_multi_team_results, latencies);
  searcher.search(queries, repeated_multi_team_results, latencies);
  CHECK(repeated_multi_team_results == first_multi_team_results);
  for (size_t query = 0; query < query_ids.size(); ++query) {
    REQUIRE(first_multi_team_results[query].size() == searcher.SP_.k);
    CHECK(first_multi_team_results[query][0].second == query_ids[query]);
  }
  searcher.kill_threads();

  CHECK_THROWS_AS(searcher.spawn_threads(0, 1), std::invalid_argument);
  CHECK_THROWS_AS(searcher.spawn_threads(1, 0), std::invalid_argument);
}

TEST_CASE("runtime IP dispatch reaches both beam and swarm traversals") {
  constexpr size_t n = 6;
  constexpr size_t dimension = 2;
  constexpr size_t degree = n - 1;
  constexpr size_t stride = degree + 1;

  const std::vector<data_t> data = {
      1.0f, 0.0f,
      0.8f, 0.2f,
      0.5f, 0.5f,
      0.0f, 1.0f,
      -0.5f, 0.5f,
      -1.0f, 0.0f,
  };
  std::vector<index_t> graph_data(n * stride);
  for (index_t node = 0; node < n; ++node) {
    graph_data[node * stride] = degree;
    size_t position = node * stride + 1;
    for (index_t neighbor = 0; neighbor < n; ++neighbor) {
      if (neighbor != node) graph_data[position++] = neighbor;
    }
  }

  Dataset dataset(data.data(), n, dimension, DistanceType::IP);
  Graph graph(graph_data.data(), n, degree);
  SwarmSearch searcher(&dataset, &graph);
  searcher.set_start_nodes(0, {0});
  searcher.SP_.k = 3;
  searcher.SP_.beam_width = n;

  const data_t query[dimension] = {1.0f, 0.0f};
  const std::vector<const data_t*> queries = {query};
  std::vector<pair_t> expected;
  for (index_t node = 0; node < n; ++node) {
    expected.emplace_back(dataset.compute_distance(query, node), node);
  }
  std::sort(expected.begin(), expected.end());
  expected.resize(searcher.SP_.k);

  std::vector<std::vector<pair_t>> results;
  std::vector<double> latencies;

  searcher.spawn_beam_threads(1);
  searcher.search_beam(queries, results, latencies);
  REQUIRE(results.size() == 1);
  CHECK(results[0] == expected);
  searcher.kill_beam_threads();

  searcher.spawn_threads(1, 1);
  searcher.search(queries, results, latencies);
  REQUIRE(results.size() == 1);
  CHECK(results[0] == expected);
  searcher.kill_threads();
}
