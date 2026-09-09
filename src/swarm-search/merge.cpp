#include <swarm/merge.hpp>

#include <algorithm>

namespace swarm {


namespace {
size_t total_candidates(const SearchBeamViews& beams) {
  size_t total = 0;
  for (const SearchBeam* beam : beams) total += beam->size();
  return total;
}

void prepare_unique_output(size_t total, size_t max_results, BeamMergeWorkspace& workspace,
                           std::vector<pair_t>& results) {
  const size_t output_capacity = std::min(total, max_results);
  workspace.seen.clear();
  workspace.seen.reserve(output_capacity);
  results.clear();
  results.reserve(output_capacity);
}
}  // namespace


// merge the beams into a single one
// kway sort: since beams are sorted, only consider the leading elements in each beam at each step
void merge_search_beams(const SearchBeamViews& beams, size_t max_results,
                        BeamMergeWorkspace& workspace, std::vector<pair_t>& results) {
  workspace.heap.clear();
  workspace.seen.clear();
  results.clear();
  if (max_results == 0 || beams.empty()) return;

  // single worker merge: just ensure uniqueness
  if (beams.size() == 1) {
    const SearchBeam& beam = *beams.front();
    results.reserve(std::min(beam.size(), max_results));
    for (size_t position = 0;
         position < beam.size() && results.size() < max_results; ++position) {
      const Candidate& candidate = *beam.at(position);
      const bool duplicate = std::any_of(results.begin(), results.end(),
                                         [&candidate](const pair_t& result) {
                                           return result.second == candidate.id;
                                         });
      if (!duplicate) results.emplace_back(candidate.dist, candidate.id);
    }
    return;
  }

  // prepare the output
  const size_t total = total_candidates(beams);
  prepare_unique_output(total, max_results, workspace, results);
  workspace.heap.reserve(beams.size());

  auto farther = [&beams](const BeamMergeCursor& lhs, const BeamMergeCursor& rhs) {
    const Candidate& left = *beams[lhs.beam]->at(lhs.position);
    const Candidate& right = *beams[rhs.beam]->at(rhs.position);
    if (left.dist != right.dist) return left.dist > right.dist;
    if (left.id != right.id) return left.id > right.id;
    return lhs.beam > rhs.beam;
  };

  for (size_t b = 0; b < beams.size(); ++b) {
    if (!beams[b]->empty()) {
      workspace.heap.push_back({b, 0});
    }
  }
  std::make_heap(workspace.heap.begin(), workspace.heap.end(), farther);

  while (!workspace.heap.empty() && results.size() < max_results) {
    std::pop_heap(workspace.heap.begin(), workspace.heap.end(), farther);
    BeamMergeCursor cursor = workspace.heap.back();
    workspace.heap.pop_back();

    const Candidate& candidate = *beams[cursor.beam]->at(cursor.position);
    if (workspace.seen.insert(candidate.id).second) {
      results.emplace_back(candidate.dist, candidate.id);
    }

    ++cursor.position;
    if (cursor.position < beams[cursor.beam]->size()) {
      workspace.heap.push_back(cursor);
      std::push_heap(workspace.heap.begin(), workspace.heap.end(), farther);
    }
  }
}

}  // namespace swarm
