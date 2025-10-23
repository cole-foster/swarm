#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

#include "dataset.hpp"
#include "doctest.h"
#include "graph.hpp"

using namespace swarm;

static Dataset make_small_dataset(size_t n, size_t dim) {
  std::vector<data_t> buf(n * dim);
  for (size_t i = 0; i < n; ++i) {
    for (size_t d = 0; d < dim; ++d) {
      buf[i * dim + d] = static_cast<data_t>(i + d);
    }
  }
  return Dataset(buf.data(), n, dim, std::string("L2"));
}

TEST_CASE("Graph default constructor and destruction") {
  auto ds = make_small_dataset(3, 4);
  {
    Graph g(&ds);
    // clear() should be safe when destructor runs
  }
  CHECK(true);
}

TEST_CASE("Graph init with degree and set/get neighbors") {
  auto ds = make_small_dataset(5, 2);
  Graph g(&ds, 3);

  // set neighbors for node 0
  std::vector<index_t> neigh = {1, 2, 3};
  g.set_neighbors(0, neigh);

  auto got = g.get_neighbors(0);
  CHECK(got.size() == 3);
  CHECK(got[0] == 1);
  CHECK(got[1] == 2);
  CHECK(got[2] == 3);
}

TEST_CASE("set_neighbors truncates to degree when overflow") {
  auto ds = make_small_dataset(10, 2);
  Graph g(&ds, 2);  // degree 2

  std::vector<index_t> many = {5, 6, 7, 8};
  g.set_neighbors(4, many);

  auto got = g.get_neighbors(4);
  CHECK(got.size() == 2);
  CHECK(got[0] == 5);
  CHECK(got[1] == 6);
}

TEST_CASE("get_neighbors returns only valid entries") {
  auto ds = make_small_dataset(10, 2);
  Graph g(&ds, 4);  // degree 4

  // Only set two neighbors
  std::vector<index_t> two = {2, 3};
  g.set_neighbors(7, two);

  auto got = g.get_neighbors(7);
  // Only the two valid ones should be returned (others are INVALID_INDEX)
  CHECK(got.size() == 2);
  CHECK(got[0] == 2);
  CHECK(got[1] == 3);
}

TEST_CASE("save and load graph roundtrip") {
  auto ds = make_small_dataset(6, 3);

  // Build and populate graph
  Graph g(&ds, 3);
  g.set_neighbors(0, {1, 2, 3});
  g.set_neighbors(1, {0, 2, 3});

  // Save to a temp file
  std::string path = std::string("/tmp/test_graph_") + std::to_string(::getpid()) + ".u32bin";
  g.save(path);

  // Load
  Graph g2(&ds, std::string(""), path);  // empty graph_name means raw file per graph.cpp

  auto n0 = g2.get_neighbors(0);
  auto n1 = g2.get_neighbors(1);

  CHECK(n0.size() == 3);
  CHECK(n1.size() == 3);
  CHECK(n0[0] == 1);
  CHECK(n0[1] == 2);
  CHECK(n0[2] == 3);

  CHECK(n1[0] == 0);
  CHECK(n1[1] == 2);
  CHECK(n1[2] == 3);

  // Clean up
  std::error_code ec;
  (void)ec;
  std::filesystem::remove(path, ec);
}
