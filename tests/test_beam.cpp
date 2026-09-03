// Unit tests for Beam (vector-backed ordered beam)
#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN

#include <swarm/common.hpp>
#include <doctest.h>
#include <swarm/queue.hpp>

using namespace swarm;

TEST_CASE("Beam preserves ascending order, uniqueness and max-size eviction") {
  Beam b(3);

  CHECK(b.empty());

  // Insert three candidates
  CHECK(b.insert(10, 5.0f) == true);
  CHECK(b.insert(11, 2.0f) == true);
  CHECK(b.insert(12, 3.0f) == true);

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

  // Duplicate id should be rejected
  CHECK(b.insert(12, 1.0f) == false);

  // Insert a better candidate that should evict the worst (5.0)
  CHECK(b.insert(13, 4.0f) == true);
  CHECK(b.size() == 3);
  // Now should be 11(2.0),12(3.0),13(4.0)
  CHECK(b.at(0)->id == static_cast<index_t>(11));
  CHECK(b.at(1)->id == static_cast<index_t>(12));
  CHECK(b.at(2)->id == static_cast<index_t>(13));

  // Out-of-range returns nullptr
  CHECK(b.at(10) == nullptr);
}

TEST_CASE("Beam mark and get_next_pos behavior") {
  Beam b(4);
  b.insert(1, 1.0f);
  b.insert(2, 2.0f);
  b.insert(3, 3.0f);

  // initial next pos should be 0
  CHECK(b.get_next() == 0);

  // mark position 0 -> next should be 1
  CHECK(b.mark(0) == true);
  CHECK(b.get_next() == 1);

  // mark remaining
  CHECK(b.mark(1) == true);
  CHECK(b.mark(2) == true);
  // no unmarked entries -> should return size()
  CHECK(b.get_next() == b.size());

  // clear resets state
  b.clear();
  CHECK(b.empty());
}

TEST_CASE("Beam queue runtime names parse and round trip") {
  for (const BeamQueueType type : {BeamQueueType::Baseline, BeamQueueType::Cursor,
                                   BeamQueueType::Search, BeamQueueType::Batch}) {
    CHECK(beam_queue_type_from_string(to_string(type)) == type);
  }
  CHECK_THROWS_AS(beam_queue_type_from_string("unknown"), std::invalid_argument);
}

TEST_CASE("CursorBeam returns newly inserted closer candidates without rescanning from zero") {
  CursorBeam beam(5);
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
  CHECK_FALSE(beam.insert(2, 0.25f));
}

TEST_CASE("CursorBeam is behaviorally equivalent to the baseline") {
  for (const size_t width : {size_t{1}, size_t{4}, size_t{17}, size_t{100}}) {
    Beam baseline(width);
    CursorBeam cursor(width);
    uint32_t state = 0x12345678U;

    for (size_t operation = 0; operation < 2000; ++operation) {
      state = state * 1664525U + 1013904223U;
      if ((state & 3U) != 0U) {
        const index_t id = (state >> 8U) % 300U;
        const float distance = static_cast<float>((state >> 1U) % 10000U);
        CHECK(cursor.insert(id, distance) == baseline.insert(id, distance));
      } else {
        CHECK(cursor.get_next_and_mark() == baseline.get_next_and_mark());
      }

      REQUIRE(cursor.size() == baseline.size());
      for (size_t i = 0; i < baseline.size(); ++i) {
        CHECK(cursor.at(i)->id == baseline.at(i)->id);
        CHECK(cursor.at(i)->dist == baseline.at(i)->dist);
        CHECK(cursor.at(i)->flag == baseline.at(i)->flag);
      }
    }
  }
}

TEST_CASE("SearchBeam relies on the search visited list for uniqueness") {
  SearchBeam beam(4);
  CHECK(beam.insert(7, 2.0f));
  CHECK(beam.insert(7, 1.0f));
  CHECK(beam.size() == 2);
  CHECK(beam.at(0)->id == 7);
  CHECK(beam.at(1)->id == 7);
}

TEST_CASE("BatchBeam matches sequential SearchBeam after one expansion") {
  SearchBeam sequential(5);
  BatchBeam batched(5);
  for (const Candidate candidate : {Candidate(1, 1.0f), Candidate(2, 2.0f), Candidate(3, 3.0f)}) {
    sequential.insert(candidate);
    batched.insert(candidate);
  }

  CHECK(sequential.get_next_and_mark() == 0);
  CHECK(batched.get_next_and_mark() == 0);

  sequential.begin_batch();
  batched.begin_batch();
  for (const Candidate candidate : {Candidate(4, 0.5f), Candidate(5, 2.5f), Candidate(6, 10.0f)}) {
    sequential.insert(candidate);
    batched.insert(candidate);
  }
  sequential.end_batch();
  batched.end_batch();

  REQUIRE(batched.size() == sequential.size());
  for (size_t i = 0; i < sequential.size(); i++) {
    CHECK(batched.at(i)->id == sequential.at(i)->id);
    CHECK(batched.at(i)->dist == sequential.at(i)->dist);
    CHECK(batched.at(i)->flag == sequential.at(i)->flag);
  }

  const size_t sequential_next = sequential.get_next_and_mark();
  const size_t batched_next = batched.get_next_and_mark();
  REQUIRE(sequential_next < sequential.size());
  REQUIRE(batched_next < batched.size());
  CHECK(batched.at(batched_next)->id == sequential.at(sequential_next)->id);
}
