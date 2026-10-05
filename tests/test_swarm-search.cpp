#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN

#include <doctest.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <swarm/common.hpp>
#include <swarm/dataset.hpp>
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
      2, 2, 1, 1, 3, 0, 1, 2, 0, 1, 3, 0,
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
  REQUIRE(swarm_results.size() == 1);
  CHECK(swarm_results[0] == expected);
  searcher.kill_threads();

  REQUIRE(beam_results.size() == 1);
  CHECK(beam_results[0] == expected);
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

  searcher.spawn_threads(1, 1);
  searcher.SP_.gamma = -0.1f;
  CHECK_THROWS_AS(searcher.search(queries, results, latencies), std::invalid_argument);
  searcher.SP_.gamma = std::numeric_limits<float>::infinity();
  CHECK_THROWS_AS(searcher.search(queries, results, latencies), std::invalid_argument);
  searcher.kill_threads();
}

TEST_CASE("Swarm k is fixed for the lifetime of its thread pool") {
  constexpr data_t data[] = {0.0f, 1.0f};
  constexpr index_t graph_data[] = {1, 1, 1, 0};
  Dataset dataset(data, 2, 1, DistanceType::L2);
  Graph graph(graph_data, 2, 1);
  SwarmSearch searcher(&dataset, &graph);
  searcher.set_start_nodes(0, {0});
  searcher.SP_.k = 1;
  searcher.spawn_threads(1, 1);

  searcher.SP_.k = 2;
  const std::vector<const data_t*> queries = {data};
  std::vector<std::vector<pair_t>> results;
  std::vector<double> latencies;
  CHECK_THROWS_WITH_AS(searcher.search(queries, results, latencies),
                       "Search k changed after spawning the swarm thread pool; respawn threads after changing k",
                       std::invalid_argument);
  searcher.kill_threads();
}

TEST_CASE("Swarm start-node claims remove duplicates within and across worker beams") {
  constexpr data_t data[] = {0.0f, 1.0f};
  constexpr index_t graph_data[] = {1, 0, 1, 1};
  Dataset dataset(data, 2, 1, DistanceType::L2);
  Graph graph(graph_data, 2, 1);
  SwarmSearch searcher(&dataset, &graph);
  searcher.set_start_nodes(0, {0, 0});
  searcher.set_start_nodes(1, {0});
  searcher.SP_.k = 1;
  searcher.SP_.gamma = 0.0f;

  const std::vector<const data_t*> queries = {data};
  std::vector<std::vector<pair_t>> results;
  std::vector<double> latencies;
  searcher.spawn_threads(2, 1);
  searcher.metrics_distance_computations_.store(0);
  searcher.search(queries, results, latencies);

  REQUIRE(results.size() == 1);
  REQUIRE(results[0].size() == 1);
  CHECK(results[0][0] == pair_t(0.0f, 0));
  CHECK(searcher.metrics_distance_computations_.load() == 1);
  searcher.kill_threads();
}

TEST_CASE("Adaptive swarm uses the team minimum kth distance") {
  constexpr data_t data[] = {1.0f, 2.0f, 10.0f, 11.0f};
  constexpr index_t graph_data[] = {
      1, 0, 1, 1, 1, 2, 1, 3,
  };
  Dataset dataset(data, 4, 1, DistanceType::L2);
  Graph graph(graph_data, 4, 1);
  SwarmSearch searcher(&dataset, &graph);
  searcher.set_start_nodes(0, {0, 1});  // distances 1 and 4
  searcher.set_start_nodes(1, {2, 3});  // distances 100 and 121
  searcher.SP_.k = 2;
  searcher.SP_.gamma = 0.0f;
  searcher.spawn_threads(2, 1);

  const data_t query[] = {0.0f};
  const std::vector<const data_t*> queries = {query};
  std::vector<std::vector<pair_t>> results;
  std::vector<double> latencies;
  const std::vector<pair_t> expected = {{1.0f, 0}, {4.0f, 1}};
  searcher.metrics_hops_.store(0);
  searcher.metrics_distance_computations_.store(0);
  searcher.search(queries, results, latencies);

  REQUIRE(results.size() == 1);
  CHECK(results[0] == expected);
  CHECK(searcher.metrics_hops_.load() == 4);
  CHECK(searcher.metrics_distance_computations_.load() == 4);
  searcher.kill_threads();
}

TEST_CASE("Adaptive team threshold handles multiple workers and query-order changes") {
  constexpr size_t n = 12;
  constexpr size_t dimension = 1;
  constexpr size_t degree = n - 1;
  constexpr size_t stride = degree + 1;

  std::vector<data_t> data(n);
  std::vector<index_t> graph_data(n * stride);
  for (index_t node = 0; node < n; ++node) {
    data[node] = static_cast<float>(node);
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
  searcher.set_start_nodes(1, {n - 1});
  searcher.SP_.k = 3;  // ceil(k/w)=2 exercises a non-divisible local rank.
  searcher.SP_.gamma = 1.0f;
  searcher.SP_.work_stealing = true;
  searcher.spawn_threads(2, 1);

  const std::vector<index_t> query_ids = {2, 9};
  std::vector<const data_t*> forward_queries = {dataset.get_index_data_ptr(query_ids[0]),
                                                dataset.get_index_data_ptr(query_ids[1])};
  std::vector<const data_t*> reverse_queries = {forward_queries[1], forward_queries[0]};
  std::vector<std::vector<pair_t>> forward_results;
  std::vector<std::vector<pair_t>> reverse_results;
  std::vector<double> latencies;

  searcher.search(forward_queries, forward_results, latencies);
  searcher.search(reverse_queries, reverse_results, latencies);

  REQUIRE(forward_results.size() == 2);
  REQUIRE(reverse_results.size() == 2);
  CHECK(forward_results[0] == reverse_results[1]);
  CHECK(forward_results[1] == reverse_results[0]);
  for (size_t query = 0; query < query_ids.size(); ++query) {
    REQUIRE(forward_results[query].size() == searcher.SP_.k);
    CHECK(forward_results[query][0].second == query_ids[query]);
  }
  searcher.kill_threads();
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
      CHECK(initialized_pool.thread_info_[global_thread]->thread_id_ == global_thread % 2);
      CHECK(initialized_pool.thread_info_[global_thread]->team_id_ == global_thread / 2);
    }
    for (size_t team_id = 0; team_id < 2; ++team_id) {
      REQUIRE(initialized_pool.team_info_[team_id] != nullptr);
      const TeamContext& team = *initialized_pool.team_info_[team_id];
      CHECK(team.query_id_.load() == team_id);
      CHECK(std::isinf(team.threshold_.load()));
      REQUIRE(team.search_beams_.size() == 2);
      REQUIRE(team.work_stealing_.beams_.size() == 2);
      for (size_t thread = 0; thread < 2; ++thread) {
        const size_t global_thread = team_id * 2 + thread;
        CHECK(team.search_beams_[thread] == &initialized_pool.thread_info_[global_thread]->search_beam_);
        CHECK(team.work_stealing_.beams_[thread].beam ==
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
  searcher.SP_.work_stealing = true;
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

  searcher.SP_.work_stealing = false;

  CHECK_THROWS_AS(searcher.spawn_threads(0, 1), std::invalid_argument);
  CHECK_THROWS_AS(searcher.spawn_threads(1, 0), std::invalid_argument);
}

TEST_CASE("Fixed and adaptive search support one or multiple workers with stealing off or on") {
  constexpr size_t n = 32;
  constexpr size_t degree = n - 1;
  constexpr size_t stride = degree + 1;
  std::vector<data_t> data(n);
  std::vector<index_t> graph_data(n * stride);
  for (index_t node = 0; node < n; ++node) {
    data[node] = static_cast<float>(node);
    graph_data[node * stride] = degree;
    size_t position = node * stride + 1;
    for (index_t neighbor = 0; neighbor < n; ++neighbor) {
      if (neighbor != node) graph_data[position++] = neighbor;
    }
  }

  Dataset dataset(data.data(), n, 1, DistanceType::L2);
  Graph graph(graph_data.data(), n, degree);
  SwarmSearch searcher(&dataset, &graph);
  searcher.SP_.k = 4;
  searcher.SP_.beam_width = n;
  const data_t query[] = {12.0f};
  const std::vector<const data_t*> queries = {query};
  std::vector<std::vector<pair_t>> results;
  std::vector<double> latencies;

  for (size_t workers : {size_t{1}, size_t{4}}) {
    for (size_t worker = 0; worker < workers; ++worker) {
      searcher.set_start_nodes(worker, {static_cast<index_t>(worker)});
    }
    for (bool adaptive : {false, true}) {
      searcher.SP_.gamma = adaptive ? 1.0f : MAX_FLOAT;
      for (bool work_stealing : {false, true}) {
        searcher.SP_.work_stealing = work_stealing;
        searcher.spawn_threads(workers, 1);
        searcher.search(queries, results, latencies);
        searcher.kill_threads();

        REQUIRE(results.size() == 1);
        REQUIRE(results[0].size() == searcher.SP_.k);
        CHECK(std::is_sorted(results[0].begin(), results[0].end()));
        std::unordered_set<index_t> result_ids;
        for (const pair_t& result : results[0]) {
          CHECK(result_ids.insert(result.second).second);
        }
      }
    }
  }
}

TEST_CASE("Adaptive work stealing handles an imbalanced start beam") {
  constexpr size_t n = 4096;
  constexpr size_t dimension = 1;
  constexpr size_t degree = 1;
  constexpr size_t stride = degree + 1;

  std::vector<data_t> data(n, 0.0f);
  std::vector<index_t> graph_data(n * stride);
  std::vector<index_t> starts;
  starts.reserve(n);
  for (index_t node = 0; node < n; ++node) {
    graph_data[node * stride] = degree;
    graph_data[node * stride + 1] = node;
    starts.push_back(node);
  }

  Dataset dataset(data.data(), n, dimension, DistanceType::L2);
  Graph graph(graph_data.data(), n, degree);
  SwarmSearch searcher(&dataset, &graph);
  searcher.set_start_nodes(0, {});
  searcher.set_start_nodes(1, starts);
  searcher.SP_.k = 1;
  searcher.SP_.gamma = 0.0f;
  searcher.SP_.work_stealing = true;

  const data_t query[] = {0.0f};
  const std::vector<const data_t*> queries = {query};
  std::vector<std::vector<pair_t>> results;
  std::vector<double> latencies;

  searcher.spawn_threads(2, 1);
  searcher.search(queries, results, latencies);

  REQUIRE(results.size() == 1);
  REQUIRE(results[0].size() == 1);
  CHECK(results[0][0] == pair_t(0.0f, 0));
  searcher.kill_threads();
}

TEST_CASE("An idle worker steals eligible work from an imbalanced victim") {
  WorkStealingState state(2);
  SearchBeam thief_beam;
  SearchBeam victim_beam;
  std::mutex thief_mutex;
  std::mutex victim_mutex;
  std::atomic<bool> thief_owner_waiting{false};
  std::atomic<bool> victim_owner_waiting{false};
  state.add_beam(&thief_beam, &thief_mutex, &thief_owner_waiting);
  state.add_beam(&victim_beam, &victim_mutex, &victim_owner_waiting);
  for (index_t node = 0; node < 6; ++node) {
    victim_beam.insert(node, static_cast<float>(node));
  }

  TeamThreshold threshold;
  threshold.publish(4.0f);
  const Candidate stolen = state.wait_for_work(0, 2, &threshold, 0.0f);

  REQUIRE(stolen.valid());
  CHECK(stolen.id == 2);
  CHECK(victim_beam.at(0)->flag == false);
  CHECK(victim_beam.at(1)->flag == false);
  CHECK(victim_beam.at(2)->flag == true);
  CHECK(state.done_count_ == 0);
  CHECK_FALSE(state.done_flags_[0].value.load(std::memory_order_acquire));
  CHECK_FALSE(state.thief_active_);
}

TEST_CASE("Work stealing completes balanced, imbalanced, empty, and single-worker teams") {
  constexpr size_t n = 1024;
  constexpr size_t degree = n - 1;
  constexpr size_t stride = degree + 1;
  std::vector<data_t> data(n, 0.0f);
  std::vector<index_t> graph_data(n * stride);
  for (index_t node = 0; node < n; ++node) {
    graph_data[node * stride] = degree;
    size_t position = node * stride + 1;
    for (index_t neighbor = 0; neighbor < n; ++neighbor) {
      if (neighbor != node) graph_data[position++] = neighbor;
    }
  }
  Dataset dataset(data.data(), n, 1, DistanceType::L2);
  Graph graph(graph_data.data(), n, degree);
  const data_t query[] = {0.0f};
  const std::vector<const data_t*> queries = {query};

  auto run_case = [&](const std::vector<std::vector<index_t>>& starts,
                      float gamma, size_t beam_width) {
    SwarmSearch searcher(&dataset, &graph);
    for (size_t worker = 0; worker < starts.size(); ++worker) {
      searcher.set_start_nodes(worker, starts[worker]);
    }
    searcher.SP_.k = 1;
    searcher.SP_.beam_width = beam_width;
    searcher.SP_.gamma = gamma;
    searcher.SP_.work_stealing = true;

    ThreadPool pool(&searcher, starts.size(), 1);
    std::vector<std::vector<pair_t>> results;
    std::vector<double> latencies;
    pool.search(queries, &thread_main<DistanceType::L2, true>, results,
                latencies);

    const WorkStealingState& state = pool.team_info_[0]->work_stealing_;
    CHECK(state.terminate_);
    CHECK(state.done_count_ == starts.size());
    CHECK_FALSE(state.thief_active_);
    for (size_t worker = 0; worker < starts.size(); ++worker) {
      CHECK(state.done_flags_[worker].value.load(std::memory_order_acquire));
    }
    REQUIRE(results.size() == 1);
    CHECK(std::is_sorted(results[0].begin(), results[0].end()));
    std::unordered_set<index_t> result_ids;
    for (const pair_t& result : results[0]) {
      CHECK(result_ids.insert(result.second).second);
    }
  };

  std::vector<index_t> even;
  std::vector<index_t> odd;
  even.reserve(n / 2);
  odd.reserve(n / 2);
  for (index_t node = 0; node < n; ++node) {
    (node % 2 == 0 ? even : odd).push_back(node);
  }

  SUBCASE("balanced fixed-width work") {
    run_case({even, odd}, MAX_FLOAT, n);
  }
  SUBCASE("adaptive imbalanced work") {
    run_case({{}, {0}}, 0.0f, n);
  }
  SUBCASE("no candidate exists outside protected prefixes") {
    run_case({{0}, {1}}, MAX_FLOAT, 1);
  }
  SUBCASE("one worker") {
    run_case({{0}}, MAX_FLOAT, 1);
  }
}

TEST_CASE("runtime IP dispatch reaches both beam and swarm traversals") {
  constexpr size_t n = 6;
  constexpr size_t dimension = 2;
  constexpr size_t degree = n - 1;
  constexpr size_t stride = degree + 1;

  const std::vector<data_t> data = {
      1.0f, 0.0f, 0.8f, 0.2f, 0.5f, 0.5f, 0.0f, 1.0f, -0.5f, 0.5f, -1.0f, 0.0f,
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
  searcher.SP_.work_stealing = true;
  searcher.search(queries, results, latencies);
  REQUIRE(results.size() == 1);
  CHECK(results[0] == expected);
  searcher.kill_threads();
}
