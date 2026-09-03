#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN

#include <algorithm>
#include <swarm/common.hpp>
#include <swarm/dataset.hpp>
#include <doctest.h>
#include <swarm/graph.hpp>
#include <swarm/list.hpp>
#include <swarm/swarm-search.hpp>
#include <unordered_set>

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
//   AtomicVisitedBitset shared(N);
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
    CHECK(parallel_results[q][0].second == query_ids[q]);
  }

  // A second batch exercises TagArray reuse rather than allocation in search.
  std::vector<std::vector<pair_t>> repeated_results;
  searcher.search_beam(queries, repeated_results, latencies);
  CHECK(repeated_results == parallel_results);

  searcher.kill_beam_threads();
  CHECK_THROWS_AS(searcher.search_beam(queries, repeated_results, latencies), std::runtime_error);
}

TEST_CASE("SwarmSearch queue variants preserve single-worker search results") {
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
  searcher.SP_.k_top = 3;
  searcher.SP_.beam_width = 8;
  searcher.SP_.max_beam_width = 8;

  const std::vector<index_t> query_ids = {3, 11, 20};
  std::vector<const data_t*> queries;
  for (index_t query_id : query_ids) queries.push_back(dataset.get_index_data_ptr(query_id));

  searcher.spawn_threads(1, 1);

  std::vector<std::vector<pair_t>> baseline_results;
  std::vector<double> latencies;
  for (const BeamQueueType type : {BeamQueueType::Baseline, BeamQueueType::Cursor,
                                   BeamQueueType::Search, BeamQueueType::Batch}) {
    searcher.SP_.beam_queue_type = type;
    std::vector<std::vector<pair_t>> results;
    searcher.search(queries, results, latencies);

    if (type == BeamQueueType::Baseline) {
      baseline_results = results;
    } else {
      CHECK(results == baseline_results);
    }

    REQUIRE(results.size() == query_ids.size());
    CHECK(latencies.size() == query_ids.size());
    for (size_t query = 0; query < query_ids.size(); ++query) {
      REQUIRE(results[query].size() == searcher.SP_.k);
      CHECK(results[query][0].second == query_ids[query]);
    }
  }
  searcher.kill_threads();

  // Exercise each implementation with multiple workers sharing the CAS visited list.
  for (size_t worker = 0; worker < 4; ++worker) {
    searcher.set_start_nodes(worker, {static_cast<index_t>(worker)});
  }
  searcher.spawn_threads(4, 1);
  for (const BeamQueueType type : {BeamQueueType::Baseline, BeamQueueType::Cursor,
                                   BeamQueueType::Search, BeamQueueType::Batch}) {
    searcher.SP_.beam_queue_type = type;
    std::vector<std::vector<pair_t>> results;
    searcher.search(queries, results, latencies);
    REQUIRE(results.size() == query_ids.size());
    for (const auto& query_results : results) {
      CHECK(std::is_sorted(query_results.begin(), query_results.end()));
      std::unordered_set<index_t> result_ids;
      for (const pair_t& result : query_results) CHECK(result_ids.insert(result.second).second);
    }
  }
  searcher.kill_threads();
}

TEST_CASE("SwarmSearch merge variants return sorted unique results") {
  constexpr size_t n = 32;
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
  searcher.SP_.beam_queue_type = BeamQueueType::Search;
  searcher.SP_.k = 4;
  searcher.SP_.k_top = 4;
  searcher.SP_.beam_width = 10;
  searcher.SP_.max_beam_width = 10;
  for (size_t worker = 0; worker < 4; ++worker) {
    searcher.set_start_nodes(worker, {static_cast<index_t>(worker)});
  }

  const std::vector<index_t> query_ids = {2, 9, 17, 29};
  std::vector<const data_t*> queries;
  for (const index_t query_id : query_ids) queries.push_back(dataset.get_index_data_ptr(query_id));

  searcher.spawn_threads(4, 1);
  std::vector<double> latencies;
  for (const BeamMergeType type : {BeamMergeType::Locked, BeamMergeType::Leader,
                                   BeamMergeType::Sort, BeamMergeType::KWay}) {
    searcher.SP_.beam_merge_type = type;
    std::vector<std::vector<pair_t>> results;
    searcher.search(queries, results, latencies);
    REQUIRE(results.size() == queries.size());
    CHECK(latencies.size() == queries.size());
    for (const auto& query_results : results) {
      REQUIRE(query_results.size() == searcher.SP_.k);
      CHECK(std::is_sorted(query_results.begin(), query_results.end()));
      std::unordered_set<index_t> ids;
      for (const pair_t& result : query_results) CHECK(ids.insert(result.second).second);
    }
  }

  searcher.SP_.beam_queue_type = BeamQueueType::Cursor;
  searcher.SP_.beam_merge_type = BeamMergeType::Leader;
  std::vector<std::vector<pair_t>> results;
  CHECK_THROWS_AS(searcher.search(queries, results, latencies), std::invalid_argument);
  searcher.kill_threads();
}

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
