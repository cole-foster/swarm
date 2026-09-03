#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN

#include <swarm/merge.hpp>

#include <doctest.h>

#include <algorithm>
#include <unordered_set>

using namespace swarm;

namespace {

SearchBeam make_beam(std::initializer_list<Candidate> candidates) {
  SearchBeam beam(std::max<size_t>(1, candidates.size()));
  for (const Candidate& candidate : candidates) beam.insert(candidate);
  return beam;
}

void check_sorted_and_unique(const std::vector<pair_t>& results) {
  CHECK(std::is_sorted(results.begin(), results.end()));
  std::unordered_set<index_t> ids;
  for (const pair_t& result : results) CHECK(ids.insert(result.second).second);
}

}  // namespace

TEST_CASE("Beam merge produces a sorted unique union") {
  SearchBeam first = make_beam({Candidate(10, 1.0f), Candidate(20, 4.0f), Candidate(30, 7.0f)});
  SearchBeam second = make_beam({Candidate(11, 1.0f), Candidate(20, 4.0f), Candidate(40, 6.0f)});
  SearchBeam third = make_beam({Candidate(12, 2.0f), Candidate(30, 7.0f), Candidate(50, 9.0f)});
  const SearchBeamViews beams = {&first, &second, &third};
  const std::vector<pair_t> expected = {
      {1.0f, 10}, {1.0f, 11}, {2.0f, 12}, {4.0f, 20},
      {6.0f, 40}, {7.0f, 30}, {9.0f, 50},
  };

  BeamMergeWorkspace workspace;
  std::vector<pair_t> results;
  merge_search_beams(beams, expected.size(), workspace, results);
  CHECK(results == expected);
  check_sorted_and_unique(results);
}

TEST_CASE("Beam merge explicitly deduplicates IDs") {
  // Search normally computes the same distance for a repeated ID. Deliberately
  // vary it here to verify that global ordering retains the better occurrence.
  SearchBeam first = make_beam({Candidate(7, 5.0f), Candidate(8, 8.0f)});
  SearchBeam second = make_beam({Candidate(7, 1.0f), Candidate(9, 3.0f)});
  SearchBeam empty(1);
  const SearchBeamViews beams = {&first, &empty, &second};
  const std::vector<pair_t> expected = {{1.0f, 7}, {3.0f, 9}, {8.0f, 8}};

  BeamMergeWorkspace workspace;
  std::vector<pair_t> results;
  merge_search_beams(beams, expected.size(), workspace, results);
  CHECK(results == expected);
}

TEST_CASE("Beam merge returns only the requested nearest neighbors") {
  SearchBeam first = make_beam({Candidate(1, 1.0f), Candidate(3, 3.0f), Candidate(5, 5.0f)});
  SearchBeam second = make_beam({Candidate(2, 2.0f), Candidate(4, 4.0f), Candidate(6, 6.0f)});
  const SearchBeamViews beams = {&first, &second};
  const std::vector<pair_t> expected = {{1.0f, 1}, {2.0f, 2}, {3.0f, 3}};

  BeamMergeWorkspace workspace;
  std::vector<pair_t> results;
  merge_search_beams(beams, 3, workspace, results);
  CHECK(results == expected);
  // Unconsumed cursors demonstrate that the remaining candidates were not read.
  CHECK_FALSE(workspace.heap.empty());
}

TEST_CASE("Single-beam merge remains sorted and unique") {
  SearchBeam beam = make_beam({Candidate(7, 5.0f), Candidate(8, 8.0f),
                               Candidate(7, 1.0f), Candidate(9, 3.0f)});
  const SearchBeamViews beams = {&beam};
  const std::vector<pair_t> expected = {{1.0f, 7}, {3.0f, 9}, {8.0f, 8}};

  BeamMergeWorkspace workspace;
  std::vector<pair_t> results;
  merge_search_beams(beams, 3, workspace, results);
  CHECK(results == expected);
  CHECK(workspace.heap.empty());
  CHECK(workspace.seen.empty());
}

TEST_CASE("Beam merges handle no candidates") {
  SearchBeam first(1);
  SearchBeam second(1);
  const SearchBeamViews beams = {&first, &second};

  BeamMergeWorkspace workspace;
  std::vector<pair_t> results = {{1.0f, 1}};
  merge_search_beams(beams, 2, workspace, results);
  CHECK(results.empty());
}
