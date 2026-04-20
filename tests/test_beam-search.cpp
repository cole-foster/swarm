#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
// Basic construction/destruction test for BeamSearch

#include <swarm/beam-search.hpp>
#include <swarm/dataset.hpp>
#include <doctest.h>
#include <swarm/graph.hpp>

using namespace swarm;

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
