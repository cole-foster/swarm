#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
// Basic construction/destruction test for BeamSearch

#include <swarm/beam-search.hpp>
#include <swarm/dataset.hpp>
#include <doctest.h>
#include <swarm/graph.hpp>
#include <swarm/swarm-search.hpp>

using namespace swarm;

namespace {

struct SearchFixture {
  static constexpr size_t N = 128;
  static constexpr size_t dim = 8;
  static constexpr size_t degree = 8;

  std::vector<data_t> data;
  std::vector<index_t> graph_data;
  Dataset dataset;
  Graph graph;

  SearchFixture()
      : data(N * dim),
        graph_data(N * (degree + 1)),
        dataset(data.data(), N, dim, DistanceType::L2),
        graph(graph_data.data(), N, degree) {
    for (size_t i = 0; i < N; i++) {
      for (size_t d = 0; d < dim; d++) {
        data[i * dim + d] =
            static_cast<data_t>((i * (d + 3) + d * d) % 97) / 97.0f;
      }
      graph_data[i * (degree + 1)] = degree;
      for (size_t j = 0; j < degree; j++) {
        graph_data[i * (degree + 1) + j + 1] =
            static_cast<index_t>((i + j + 1) % N);
      }
    }
  }
};

void check_same_results(const std::vector<pair_t>& lhs, const std::vector<pair_t>& rhs) {
  REQUIRE(lhs.size() == rhs.size());
  for (size_t i = 0; i < lhs.size(); i++) {
    CHECK(lhs[i].second == rhs[i].second);
    CHECK(lhs[i].first == doctest::Approx(rhs[i].first));
  }
}

}  // namespace

TEST_CASE("BeamSearch matches one-thread SwarmSearch traversal") {
  SearchFixture fixture;
  constexpr size_t k = 5;
  constexpr size_t beam_width = 16;
  constexpr size_t max_beam_width = 24;
  constexpr size_t max_steps = 100;
  constexpr size_t max_neighbors = 4;

  BeamSearch beam_search(&fixture.dataset, &fixture.graph);
  beam_search.set_params(k, beam_width, max_steps, max_neighbors, max_beam_width);
  beam_search.enable_profiling();

  SwarmSearch swarm_search(&fixture.dataset, &fixture.graph);
  SwarmSearchParams params;
  params.k = k;
  params.k_top = k;
  params.beam_width = beam_width;
  params.max_beam_width = max_beam_width;
  params.max_steps = max_steps;
  params.max_neighbors = max_neighbors;
  swarm_search.set_search_params(params);
  swarm_search.spawn_threads(1, 1);
  swarm_search.enable_profiling();

  std::vector<const data_t*> queries;
  for (index_t q = 0; q < 12; q++) {
    queries.push_back(fixture.dataset.get_index_data_ptr(q));
  }
  std::vector<std::vector<pair_t>> beam_results;
  std::vector<std::vector<pair_t>> swarm_results;
  std::vector<double> beam_latencies;
  std::vector<double> swarm_latencies;
  beam_search.search_sequential(queries, beam_results, beam_latencies);
  swarm_search.search(queries, swarm_results, swarm_latencies);

  REQUIRE(beam_search.get_query_stats().size() == queries.size());
  REQUIRE(swarm_search.get_thread_profiles().size() == queries.size());
  for (size_t q = 0; q < queries.size(); q++) {
    check_same_results(beam_results[q], swarm_results[q]);
    CHECK(beam_latencies[q] >= 0.0);
    CHECK(beam_search.get_query_stats()[q].distance_computations >= 32);
    CHECK(beam_search.get_query_stats()[q].explored_nodes > 0);
    CHECK(beam_search.get_query_stats()[q].distance_computations ==
          swarm_search.get_thread_profiles()[q].distance_computations);
    CHECK(beam_search.get_query_stats()[q].explored_nodes ==
          swarm_search.get_thread_profiles()[q].explored_nodes);
    CHECK(beam_search.get_query_stats()[q].visited_attempts ==
          swarm_search.get_thread_profiles()[q].visited_attempts);
    CHECK(beam_search.get_query_stats()[q].visited_nodes ==
          swarm_search.get_thread_profiles()[q].visited_nodes);
    CHECK(swarm_search.get_thread_profiles()[q].visited_list_ns > 0);
    CHECK(swarm_search.get_thread_profiles()[q].atomic_ns == 0);
    CHECK(beam_search.get_query_stats()[q].distance_ns > 0);
    CHECK(beam_search.get_query_stats()[q].visited_list_ns > 0);
    CHECK(beam_search.get_query_stats()[q].beam_ns > 0);
    CHECK(beam_search.get_query_stats()[q].query_ns >=
          beam_search.get_query_stats()[q].distance_ns +
              beam_search.get_query_stats()[q].visited_list_ns +
              beam_search.get_query_stats()[q].beam_ns);
  }
}

TEST_CASE("BeamSearch parallel batch matches its sequential results") {
  SearchFixture fixture;
  BeamSearch beam_search(&fixture.dataset, &fixture.graph);
  beam_search.set_params(5, 16, 100, 4, 24);

  std::vector<const data_t*> queries;
  for (index_t q = 0; q < 31; q++) {
    queries.push_back(fixture.dataset.get_index_data_ptr(q));
  }
  std::vector<std::vector<pair_t>> sequential_results;
  std::vector<std::vector<pair_t>> parallel_results;
  std::vector<double> sequential_latencies;
  std::vector<double> parallel_latencies;
  beam_search.search_sequential(queries, sequential_results, sequential_latencies);

  CHECK_NOTHROW(beam_search.spawn_threads(4));
  beam_search.search(queries, parallel_results, parallel_latencies);
  REQUIRE(beam_search.get_query_stats().size() == queries.size());
  for (size_t q = 0; q < queries.size(); q++) {
    check_same_results(sequential_results[q], parallel_results[q]);
    CHECK(parallel_latencies[q] >= 0.0);
    CHECK(beam_search.get_query_stats()[q].distance_computations >= 32);
    CHECK(beam_search.get_query_stats()[q].visited_attempts >=
          beam_search.get_query_stats()[q].visited_nodes);
    CHECK(beam_search.get_query_stats()[q].query_ns == 0);
    CHECK(beam_search.get_query_stats()[q].distance_ns == 0);
    CHECK(beam_search.get_query_stats()[q].visited_list_ns == 0);
    CHECK(beam_search.get_query_stats()[q].beam_ns == 0);
  }
}

// TEST_CASE("BeamSearch ctor/dtor with minimal dataset and graph") {
//   // Minimal dataset: 2 points, dim=1, L2 distance
//   float raw[2] = {0.0f, 1.0f};
//   Dataset ds(raw, /*n=*/2, /*dim=*/1, /*distance=*/DistanceType::L2);

//   // Minimal graph: degree 1 per node, set simple neighbors
//   Graph g(2, 1);
//   g.set_neighbors(0, {1});
//   g.set_neighbors(1, {0});

//   // Construct inside a scope to exercise destructor at scope exit
//   {
//     BeamSearch bs(&ds, &g);
//     // Just ensure it constructed successfully
//     CHECK(true);
//   }

//   CHECK(true);  // If we got here, destruction succeeded without leaks/crash
// }

// TEST_CASE("Testing the spawn/kill thread functionality\n") {
//     // Minimal dataset: 2 points, dim=1, L2 distance
//     float raw[2] = {0.0f, 1.0f};
//     Dataset ds(raw, /*n=*/2, /*dim=*/1, /*distance=*/DistanceType::L2);

//     // Minimal graph: degree 1 per node, set simple neighbors
//     Graph g(2, 1);
//     g.set_neighbors(0, {1});
//     g.set_neighbors(1, {0});

//     BeamSearch searcher(&ds, &g);
//     // We only verify that threads can be created and torn down without errors.
//     CHECK_NOTHROW(searcher.spawn_threads(2));
//     CHECK_NOTHROW(searcher.kill_threads());
//     CHECK_NOTHROW(searcher.spawn_threads(3));
//     CHECK_NOTHROW(searcher.kill_threads());
//     CHECK_NOTHROW(searcher.spawn_threads(4));
//     CHECK_NOTHROW(searcher.kill_threads());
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

//   SUBCASE("Testing single-query search\n") {
//     // we should find it 100% of the time
//     BeamSearch searcher(&dataset, &graph);
//     size_t beam_width = 4;
//     searcher.set_params(1, beam_width);
//     for (index_t x = 0; x < 10; x++) {
//       std::vector<data_t> x_ptr = dataset.get_index_data(x);
//       std::vector<pair_t> res;
//       double latency;

//       searcher.search(x_ptr.data(), res, latency);
//       printf(" x=%u --> %u, %.4f\n", x, res[0].second, res[0].first);

//       // check that we found ourselves
//       CHECK(res[0].second == x);
//     }
//   }

//   // testing the batch query
//   SUBCASE("Testing batch-query search\n") {
//     BeamSearch searcher(&dataset, &graph);
//     size_t beam_width = 4;
//     searcher.set_params(1, beam_width);

//     // setup the batch
//     std::vector<const data_t*> queries(20);
//     for (index_t x = 0; x < 20; x++) {
//       queries[x] = dataset.get_index_data_ptr(x);
//     }
//     std::vector<std::vector<pair_t>> reses;
//     std::vector<double> lats;

//     // batch query search
//     searcher.search(queries, reses, lats);

//     // validate correctness
//     for (index_t x = 0; x < 20; x++) {
//       CHECK(reses[x][0].second == x);
//     }
//   }

//   // testing the batch query
//   SUBCASE("Testing mulithreaded batch-query search\n") {
//     BeamSearch searcher(&dataset, &graph);
//     searcher.spawn_threads(3);

//     // set threads, doing something while threads are idle
//     size_t beam_width = 4;
//     searcher.set_params(1, beam_width);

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

//       // batch query search
//       searcher.search(queries, reses, lats);

//       // validate correctness
//       for (index_t x = 0; x < sz; x++) {
//           index_t val = st + x;
//           CHECK(reses[x][0].second == val);
//       }
//     }
//     searcher.kill_threads();

//     // do another batch
//     searcher.spawn_threads(4);
//     {
//       index_t st = 113;
//       index_t sz = 16;
//       std::vector<const data_t*> queries(sz);
//       for (index_t x = 0; x < sz; x++) {
//           index_t val = st + x;
//           queries[x] = dataset.get_index_data_ptr(val);
//       }
//       std::vector<std::vector<pair_t>> reses;
//       std::vector<double> lats;

//       // batch query search
//       searcher.search(queries, reses, lats);

//       // validate correctness
//       for (index_t x = 0; x < sz; x++) {
//           index_t val = st + x;
//           CHECK(reses[x][0].second == val);
//       }
//     }

//     // kill the threads
//     searcher.kill_threads();
//   }
// }
