#pragma once

#include <cstddef>
#include <unordered_set>
#include <vector>

#include <swarm/common.hpp>
#include <swarm/queue.hpp>

namespace swarm {

struct BeamMergeCursor {
  size_t beam{0};
  size_t position{0};
};

// Per-team storage retained across queries by the thread pool
struct BeamMergeWorkspace {
  std::vector<BeamMergeCursor> heap{};
  std::unordered_set<index_t> seen{};
};

using SearchBeamViews = std::vector<const SearchBeam*>;

void merge_search_beams(const SearchBeamViews& beams, size_t max_results,
                        BeamMergeWorkspace& workspace, std::vector<pair_t>& results);

}  // namespace swarm
