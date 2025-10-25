#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

// Cole Foster
// written with help of GPT-5

#include "dataset.hpp"
#include "doctest.h"
#include "graph.hpp"

using namespace swarm;


TEST_CASE("Graph default constructor and destruction") {
  {
    Graph g;
    // clear() should be safe when destructor runs
  }
  CHECK(true);
}

TEST_CASE("Graph init with degree and set/get neighbors") {
  Graph g(6, 3); // N=6, d=3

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
  Graph g(9, 2);  // N=5, d=2

  std::vector<index_t> many = {5, 6, 7, 8};
  g.set_neighbors(4, many);

  auto got = g.get_neighbors(4);
  CHECK(got.size() == 2);
  CHECK(got[0] == 5);
  CHECK(got[1] == 6);
}

TEST_CASE("get_neighbors returns only valid entries") {
  Graph g(10, 4);  // degree 4

  // Only set two neighbors
  std::vector<index_t> two = {2, 3};
  g.set_neighbors(7, two);

  auto got = g.get_neighbors(7);
  // Only the two valid ones should be returned
  CHECK(got.size() == 2);
  CHECK(got[0] == 2);
  CHECK(got[1] == 3);
}

TEST_CASE("save and load graph roundtrip") {

  // Build and populate graph
  Graph g(6, 3);
  g.set_neighbors(0, {1, 2, 3});
  g.set_neighbors(1, {0, 2, 3});

  // Save to a temp file
  std::string path = std::string("/tmp/test_graph_") + std::to_string(::getpid()) + ".u32bin";
  g.save(path);

  // Load
  Graph g2(std::string(""), path);  // empty graph_name means raw file per graph.cpp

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
