// Unit tests for SearchBeam (vector-backed ordered beam)
#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN

#include <swarm/common.hpp>
#include <doctest.h>
#include <swarm/queue.hpp>

using namespace swarm;

TEST_CASE("SearchBeam preserves ascending order and max-size eviction") {
  SearchBeam b;

  CHECK(b.empty());

  // Insert three candidates
  CHECK(b.insert_bounded(10, 5.0f, 3) == true);
  CHECK(b.insert_bounded(11, 2.0f, 3) == true);
  CHECK(b.insert_bounded(12, 3.0f, 3) == true);

  CHECK(b.size() == 3);

  // Sorted ascending by distance: 11(2.0), 12(3.0), 10(5.0)
  const Candidate* c0 = b.at(0);
  const Candidate* c1 = b.at(1);
  const Candidate* c2 = b.at(2);
  REQUIRE(c0 != nullptr);
  REQUIRE(c1 != nullptr);
  REQUIRE(c2 != nullptr);
  CHECK(c0->id == static_cast<index_t>(11));
  CHECK(c1->id == static_cast<index_t>(12));
  CHECK(c2->id == static_cast<index_t>(10));

  // Insert a better candidate that should evict the worst (5.0)
  CHECK(b.insert_bounded(13, 4.0f, 3) == true);
  CHECK(b.size() == 3);
  // Now should be 11(2.0),12(3.0),13(4.0)
  CHECK(b.at(0)->id == static_cast<index_t>(11));
  CHECK(b.at(1)->id == static_cast<index_t>(12));
  CHECK(b.at(2)->id == static_cast<index_t>(13));

  // Out-of-range returns nullptr
  CHECK(b.at(10) == nullptr);
}

TEST_CASE("SearchBeam get_next_and_mark advances through the beam") {
  SearchBeam b;
  b.insert(1, 1.0f);
  b.insert(2, 2.0f);
  b.insert(3, 3.0f);

  CHECK(b.get_next_and_mark() == 0);
  CHECK(b.get_next_and_mark() == 1);
  CHECK(b.get_next_and_mark() == 2);
  CHECK(b.get_next_and_mark() == b.size());

  // clear resets state
  b.clear();
  CHECK(b.empty());
}

TEST_CASE("SearchBeam returns newly inserted closer candidates without rescanning from zero") {
  SearchBeam beam;
  beam.insert(1, 1.0f);
  beam.insert(2, 2.0f);
  beam.insert(3, 3.0f);

  size_t position = beam.get_next_and_mark();
  REQUIRE(position < beam.size());
  CHECK(beam.at(position)->id == 1);

  CHECK(beam.insert(4, 0.5f));
  position = beam.get_next_and_mark();
  REQUIRE(position < beam.size());
  CHECK(beam.at(position)->id == 4);

  // Candidate 1 moved to position 1 and remains marked, so candidate 2 is next.
  position = beam.get_next_and_mark();
  REQUIRE(position < beam.size());
  CHECK(beam.at(position)->id == 2);
}

TEST_CASE("SearchBeam relies on the search visited list for uniqueness") {
  SearchBeam beam;
  CHECK(beam.insert(7, 2.0f));
  CHECK(beam.insert(7, 1.0f));
  CHECK(beam.size() == 2);
  CHECK(beam.at(0)->id == 7);
  CHECK(beam.at(1)->id == 7);
}

TEST_CASE("SearchBeam unbounded insertion and kth-distance lookup") {
  SearchBeam beam;
  for (index_t id = 0; id < 8; ++id) {
    CHECK(beam.insert(id, static_cast<float>(8 - id)));
  }

  CHECK(beam.size() == 8);
  CHECK(beam.get_distance_at(0) == doctest::Approx(1.0f));
  CHECK(beam.get_distance_at(7) == doctest::Approx(8.0f));
  CHECK(beam.get_distance_at(8) == MAX_FLOAT);
}

TEST_CASE("SearchBeam prune removes only candidates beyond the threshold") {
  SearchBeam beam;
  beam.insert(1, 1.0f);
  beam.insert(2, 2.0f);
  beam.insert(3, 2.0f);
  beam.insert(4, 3.0f);

  CHECK(beam.get_next_and_mark() == 0);
  beam.prune(2.0f);

  REQUIRE(beam.size() == 3);
  CHECK(beam.at(0)->id == 1);
  CHECK(beam.at(1)->id == 2);
  CHECK(beam.at(2)->id == 3);
  CHECK(beam.get_next_and_mark() == 1);

  beam.truncate(2);
  CHECK(beam.size() == 2);
  CHECK(beam.get_next_and_mark() == beam.size());
}

TEST_CASE("SearchBeam pruning can preserve a minimum ranked prefix") {
  SearchBeam beam;
  for (index_t id = 1; id <= 6; ++id) {
    beam.insert(id, static_cast<float>(id));
  }

  beam.prune(2.0f, 4);
  REQUIRE(beam.size() == 4);
  CHECK(beam.get_distance_at(0) == doctest::Approx(1.0f));
  CHECK(beam.get_distance_at(3) == doctest::Approx(4.0f));

  // A threshold retaining more than the minimum remains authoritative.
  beam.clear();
  for (index_t id = 1; id <= 6; ++id) {
    beam.insert(id, static_cast<float>(id));
  }
  beam.prune(5.0f, 4);
  REQUIRE(beam.size() == 5);
  CHECK(beam.get_distance_at(4) == doctest::Approx(5.0f));
}

TEST_CASE("SearchBeam stealing protects top k and claims the closest eligible candidate") {
  SearchBeam beam;
  for (index_t id = 1; id <= 6; ++id) {
    beam.insert(id, static_cast<float>(id));
  }

  Candidate first = beam.claim_for_steal(3);
  REQUIRE(first.valid());
  CHECK(first.id == 4);
  CHECK(first.flag);

  Candidate second = beam.claim_for_steal(3);
  REQUIRE(second.valid());
  CHECK(second.id == 5);

  CHECK(beam.get_next_and_mark() == 0);
  CHECK(beam.get_next_and_mark() == 1);
  CHECK(beam.get_next_and_mark() == 2);
  CHECK(beam.get_next_and_mark() == 5);

  Candidate last = beam.claim_for_steal(3);
  CHECK_FALSE(last.valid());
  CHECK(last.id == INVALID_INDEX);
}

TEST_CASE("SearchBeam stealing returns invalid when only protected candidates remain") {
  SearchBeam beam;
  beam.insert(1, 1.0f);
  beam.insert(2, 2.0f);

  const Candidate candidate = beam.claim_for_steal(2);
  CHECK_FALSE(candidate.valid());
  CHECK(candidate.dist == MAX_FLOAT);
}

TEST_CASE("SearchBeam threshold rejection does not mark victim work") {
  SearchBeam beam;
  for (index_t id = 1; id <= 5; ++id) {
    beam.insert(id, static_cast<float>(id));
  }

  const Candidate rejected = beam.claim_for_steal(2, 2.5f);
  CHECK_FALSE(rejected.valid());

  // The first candidate after the protected prefix must still be available.
  const Candidate claimed = beam.claim_for_steal(2, 3.0f);
  REQUIRE(claimed.valid());
  CHECK(claimed.id == 3);
}
