#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN

#include <swarm/common.hpp>
#include <swarm/dataset.hpp>
#include <doctest.h>
#include <swarm/graph.hpp>
#include <swarm/list.hpp>
#include <swarm/swarm-search.hpp>

using namespace swarm;

// Minimal helper to create a tiny dataset and graph
static void make_tiny_data(size_t N, size_t dim, std::vector<data_t>& data, std::vector<std::vector<index_t>>& graph,
                           size_t& degree) {
  data.resize(N * dim);
  for (size_t i = 0; i < N; ++i) {
    for (size_t d = 0; d < dim; d++) {
      data[i * dim + d] = static_cast<data_t>(i + d);
    }
  }
  // trivial fixed-degree graph: each node connects to itself only
  degree = 1;
  graph.resize(N);
  for (size_t i = 0; i < N; ++i) {
    graph[i].push_back(i);
  }
}

TEST_CASE("SwarmSearch detailed profiling records every participating thread") {
  constexpr size_t N = 64;
  constexpr size_t dim = 4;
  constexpr size_t degree = 4;
  constexpr size_t num_queries = 7;
  constexpr size_t threads_per_team = 2;
  constexpr size_t num_teams = 2;

  std::vector<data_t> data(N * dim);
  for (size_t i = 0; i < N; i++) {
    for (size_t d = 0; d < dim; d++) {
      data[i * dim + d] = static_cast<data_t>(i + d) / static_cast<data_t>(N);
    }
  }

  // Graph storage is [degree, neighbor_0, ..., neighbor_(degree-1)] per row.
  std::vector<index_t> graph_data(N * (degree + 1));
  for (size_t i = 0; i < N; i++) {
    graph_data[i * (degree + 1)] = degree;
    for (size_t j = 0; j < degree; j++) {
      graph_data[i * (degree + 1) + j + 1] = static_cast<index_t>((i + j + 1) % N);
    }
  }

  Dataset dataset(data.data(), N, dim, DistanceType::L2);
  Graph graph(graph_data.data(), N, degree);
  SwarmSearch searcher(&dataset, &graph);
  SwarmSearchParams params;
  params.k = 1;
  params.k_top = 1;
  params.beam_width = 8;
  params.max_beam_width = 8;
  searcher.set_search_params(params);
  searcher.spawn_threads(threads_per_team, num_teams);
  searcher.enable_profiling();

  std::vector<const data_t*> queries(num_queries);
  for (size_t q = 0; q < num_queries; q++) {
    queries[q] = dataset.get_index_data_ptr(static_cast<index_t>(q));
  }
  std::vector<std::vector<pair_t>> results;
  std::vector<double> latencies;
  searcher.search(queries, results, latencies);

  const auto& profiles = searcher.get_thread_profiles();
  REQUIRE(profiles.size() == num_queries * threads_per_team);
  REQUIRE(results.size() == num_queries);
  REQUIRE(latencies.size() == num_queries);
  for (size_t q = 0; q < num_queries; q++) {
    CHECK_FALSE(results[q].empty());
    for (size_t t = 0; t < threads_per_team; t++) {
      const ThreadProfile& profile = profiles[q * threads_per_team + t];
      CHECK(profile.valid);
      CHECK(profile.query_id == q);
      CHECK(profile.thread_id == t);
      CHECK(profile.query_ns > 0);
      CHECK(profile.init_ns > 0);
      CHECK(profile.search_ns > 0);
      CHECK(profile.distance_computations >= 32);
      CHECK(profile.explored_nodes > 0);
      CHECK(profile.visited_attempts >= profile.visited_nodes);
    }
  }
}

TEST_CASE("SwarmSearch brute force scans balanced contiguous blocks") {
  constexpr size_t dataset_size = 10;
  constexpr size_t dimension = 1;
  constexpr size_t num_threads = 3;

  std::vector<data_t> data(dataset_size);
  for (size_t i = 0; i < dataset_size; i++) {
    data[i] = static_cast<data_t>(i);
  }

  Dataset dataset(data.data(), dataset_size, dimension, DistanceType::L2);
  SwarmSearch searcher(&dataset, nullptr);
  SwarmSearchParams params;
  params.k = 3;
  searcher.set_search_params(params);
  searcher.spawn_threads(num_threads, 2);
  searcher.enable_profiling();

  const std::vector<data_t> query_values = {2.2f, 8.9f, -0.2f, 5.5f};
  std::vector<const data_t*> queries;
  for (const data_t& query : query_values) queries.push_back(&query);

  std::vector<std::vector<pair_t>> results;
  std::vector<double> latencies;
  searcher.search_bruteforce(queries, results, latencies);

  REQUIRE(results.size() == queries.size());
  REQUIRE(latencies.size() == queries.size());
  const std::vector<std::vector<index_t>> expected = {
      {2, 3, 1}, {9, 8, 7}, {0, 1, 2}, {5, 6, 4}};
  for (size_t q = 0; q < queries.size(); q++) {
    REQUIRE(results[q].size() == params.k);
    for (size_t i = 0; i < params.k; i++) {
      CHECK(results[q][i].second == expected[q][i]);
    }
  }

  CHECK(searcher.metrics_distance_computations_.load() ==
        dataset_size * queries.size());
  CHECK(searcher.metrics_hops_.load() == 0);

  const auto& profiles = searcher.get_thread_profiles();
  REQUIRE(profiles.size() == queries.size() * num_threads);
  for (size_t q = 0; q < queries.size(); q++) {
    size_t query_distances = 0;
    for (size_t thread_id = 0; thread_id < num_threads; thread_id++) {
      const ThreadProfile& profile =
          profiles[q * num_threads + thread_id];
      CHECK(profile.valid);
      CHECK(profile.query_id == q);
      CHECK(profile.thread_id == thread_id);
      query_distances += profile.distance_computations;
    }
    CHECK(query_distances == dataset_size);
  }
}

// TEST_CASE("SwarmSearchContext move semantics and lifetime") {
//   const size_t N = 8, dim = 2;
//   std::vector<data_t> data;
//   std::vector<std::vector<index_t>> graph;
//   size_t degree;
//   make_tiny_data(N, dim, data, graph, degree);

//   Dataset ds(data.data(), N, dim, DistanceType::L2);
//   Graph gr(N, degree);
//   for (size_t i = 0; i < N; i++) {
//     gr.set_neighbors(i, graph[i]);
//   }

//   // Fake team-shared objects
//   TagArrayShared shared(N);
//   pthread_mutex_t mtx;
//   pthread_mutex_init(&mtx, nullptr);
//   pthread_barrier_t bar;
//   pthread_barrier_init(&bar, nullptr, 1);
//   std::atomic<uint> qid{0};
//   std::priority_queue<pair_t> pq;

//   SwarmSearch search(&ds, &gr);
//   SwarmSearchThreadPool pool(&search, /*threads_per_team*/ 1, /*teams*/ 1);

//   SwarmSearchContext a(&search, &pool, /*tid*/ 0, /*team*/ 0);
//   SwarmSearchContext b = std::move(a);
//   // moved-from should be null; moved-to should have visited_list_
//   CHECK(b.visited_list_ != nullptr);
//   CHECK(a.visited_list_ == nullptr);

//   pthread_barrier_destroy(&bar);
//   pthread_mutex_destroy(&mtx);
// }

// TEST_CASE("SwarmSearchThreadPool construct/renew/destroy") {
//   const size_t N = 8, dim = 2;
//   std::vector<data_t> data;
//   std::vector<std::vector<index_t>> graph;
//   size_t degree;
//   make_tiny_data(N, dim, data, graph, degree);

//   Dataset ds(data.data(), N, dim, DistanceType::L2);
//   Graph gr(N, degree);
//   for (size_t i = 0; i < N; i++) {
//     gr.set_neighbors(i, graph[i]);
//   }

//   SwarmSearch search(&ds, &gr);
//   {
//     SwarmSearchThreadPool pool(&search, /*threads_per_team*/ 1, /*teams*/ 1);
//     pool.renew();
//   }
// }

// TEST_CASE("SwarmSearch test threads spawn/kill") {
//   const size_t N = 8, dim = 2;
//   std::vector<data_t> data;
//   std::vector<std::vector<index_t>> graph;
//   size_t degree;
//   make_tiny_data(N, dim, data, graph, degree);

//   Dataset ds(data.data(), N, dim, DistanceType::L2);
//   Graph gr(N, degree);
//   for (size_t i = 0; i < N; i++) {
//     gr.set_neighbors(i, graph[i]);
//   }

//   SwarmSearch searcher(&ds, &gr);

//   searcher.spawn_threads(/*threads_per_team*/ 2, /*teams*/ 2);
//   searcher.kill_threads();

//   searcher.spawn_threads(/*threads_per_team*/ 1, /*teams*/ 4);
//   searcher.kill_threads();

//   searcher.spawn_threads(/*threads_per_team*/ 4, /*teams*/ 1);
//   searcher.kill_threads();
// }

// TEST_CASE("Testing search on small dataset and knn graph") {
//   // create the dataset
//   size_t n = 1000;
//   size_t d = 4;
//   std::vector<data_t> data(n * d, 0);
//   srand(1);
//   for (size_t i = 0; i < n * d; i++) {
//     data[i] = static_cast<data_t>(rand()) / RAND_MAX;  // float from 0 to 1
//   }
//   Dataset dataset(data.data(), n, d, DistanceType::L2);

//   // create the knn graph on the dataset
//   size_t k = 8;
//   Graph graph(n, k + 1);  // k+1 for testing if neighbors setting/getting works correctly
//   for (index_t x = 0; x < (index_t)n; x++) {
//     // find knn(x)
//     std::priority_queue<pair_t> candidates;
//     for (index_t y = 0; y < (index_t)n; y++) {
//       if (y == x) continue;
//       float dist = dataset.compute_distance(x, y);
//       if (candidates.size() < k || dist < candidates.top().first) {
//         candidates.emplace(dist, y);
//         if (candidates.size() > k) candidates.pop();
//       }
//     }

//     // convert to vec
//     std::vector<index_t> neighbors;
//     while (!candidates.empty()) {
//       neighbors.push_back(candidates.top().second);
//       candidates.pop();
//     }

//     // assign
//     graph.set_neighbors(x, neighbors);
//   }

//   // testing the batch query
//   SUBCASE("Testing swarm search, per_team=1, team=4\n") {
//     SwarmSearch searcher(&dataset, &graph);
//     searcher.spawn_threads(1, 4);

//     // set threads, doing something while threads are idle
//     searcher.SP_.k = 1;
//     searcher.SP_.beam_width = 4;

//     // setup the batch
//     {
//       index_t st = 43;
//       index_t sz = 23;
//       std::vector<const data_t*> queries(sz);
//       for (index_t x = 0; x < sz; x++) {
//         index_t val = st + x;
//         queries[x] = dataset.get_index_data_ptr(val);
//       }
//       std::vector<std::vector<pair_t>> reses;
//       std::vector<double> lats;

//       // perform the batch search of the queries
//       searcher.search(queries, reses, lats);

//       // validate correctness
//       for (index_t x = 0; x < sz; x++) {
//         index_t val = st + x;
//         CHECK(reses[x][0].second == val);
//       }
//     }
//     searcher.kill_threads();
//   }

//   // testing the batch query
//   SUBCASE("Testing swarm search, per_team=2, team=2\n") {
//     SwarmSearch searcher(&dataset, &graph);
//     searcher.spawn_threads(2, 2);

//     // set threads, doing something while threads are idle
//     searcher.SP_.k = 1;
//     searcher.SP_.beam_width = 4;

//     // setup the batch
//     {
//       index_t st = 43;
//       index_t sz = 23;
//       std::vector<const data_t*> queries(sz);
//       for (index_t x = 0; x < sz; x++) {
//         index_t val = st + x;
//         queries[x] = dataset.get_index_data_ptr(val);
//       }
//       std::vector<std::vector<pair_t>> reses;
//       std::vector<double> lats;

//       // perform the batch search of the queries
//       searcher.search(queries, reses, lats);

//       // validate correctness
//       for (index_t x = 0; x < sz; x++) {
//         index_t val = st + x;
//         CHECK(reses[x][0].second == val);
//       }
//     }
//     searcher.kill_threads();
//   }

//   // testing the batch query
//   SUBCASE("Testing swarm search, per_team=4, team=1\n") {
//     SwarmSearch searcher(&dataset, &graph);
//     searcher.spawn_threads(4, 1);

//     // set threads, doing something while threads are idle
//     searcher.SP_.k = 1;
//     searcher.SP_.beam_width = 4;

//     // setup the batch
//     {
//       index_t st = 43;
//       index_t sz = 23;
//       std::vector<const data_t*> queries(sz);
//       for (index_t x = 0; x < sz; x++) {
//         index_t val = st + x;
//         queries[x] = dataset.get_index_data_ptr(val);
//       }
//       std::vector<std::vector<pair_t>> reses;
//       std::vector<double> lats;

//       // perform the batch search of the queries
//       searcher.search(queries, reses, lats);

//       // validate correctness
//       for (index_t x = 0; x < sz; x++) {
//         index_t val = st + x;
//         CHECK(reses[x][0].second == val);
//       }
//     }
//     searcher.kill_threads();
//   }

//   // testing the batch query
//   SUBCASE("Testing swarm search two-stage, per_team=4, team=1\n") {
//     SwarmSearch searcher(&dataset, &graph);
//     searcher.spawn_threads(4, 1);

//     // set threads, doing something while threads are idle
//     searcher.SP_.k = 1;
//     searcher.SP_.beam_width = 4;
//     searcher.SP_.beam_width_top = 1;
//     searcher.SP_.max_neighbors_top = 4;

//     // setup the batch
//     {
//       index_t st = 43;
//       index_t sz = 23;
//       std::vector<const data_t*> queries(sz);
//       for (index_t x = 0; x < sz; x++) {
//         index_t val = st + x;
//         queries[x] = dataset.get_index_data_ptr(val);
//       }
//       std::vector<std::vector<pair_t>> reses;
//       std::vector<double> lats;

//       // perform the batch search of the queries
//       searcher.search_two_stage(queries, reses, lats);

//       // validate correctness
//       for (index_t x = 0; x < sz; x++) {
//         index_t val = st + x;
//         CHECK(reses[x][0].second == val);
//       }
//     }
//     searcher.kill_threads();
//   }

// }
