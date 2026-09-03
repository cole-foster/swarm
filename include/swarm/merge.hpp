#pragma once

#include <cstddef>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

#include <swarm/common.hpp>
#include <swarm/queue.hpp>

namespace swarm {

enum class BeamMergeType {
  Locked,
  Leader,
  Sort,
  KWay,
};

inline const char* to_string(BeamMergeType type) {
  switch (type) {
    case BeamMergeType::Locked:
      return "locked";
    case BeamMergeType::Leader:
      return "leader";
    case BeamMergeType::Sort:
      return "sort";
    case BeamMergeType::KWay:
      return "kway";
  }
  throw std::invalid_argument("unknown beam-merge type");
}

inline BeamMergeType beam_merge_type_from_string(const std::string& name) {
  if (name == "locked") return BeamMergeType::Locked;
  if (name == "leader") return BeamMergeType::Leader;
  if (name == "sort") return BeamMergeType::Sort;
  if (name == "kway") return BeamMergeType::KWay;
  throw std::invalid_argument("unknown beam-merge type '" + name +
                              "' (expected locked, leader, sort, or kway)");
}

struct BeamMergeCursor {
  size_t beam{0};
  size_t position{0};
};

// Per-team storage retained across queries by the thread pool.
struct BeamMergeWorkspace {
  std::vector<Candidate> candidates{};
  std::vector<BeamMergeCursor> heap{};
  std::unordered_set<index_t> seen{};
};

using SearchBeamViews = std::vector<const SearchBeam*>;

void merge_search_beams_incremental(const SearchBeamViews& beams, size_t max_size,
                                    Beam& merged_beam);

void merge_search_beams_sort(const SearchBeamViews& beams, size_t max_results,
                             BeamMergeWorkspace& workspace, std::vector<pair_t>& results);

void merge_search_beams_kway(const SearchBeamViews& beams, size_t max_results,
                             BeamMergeWorkspace& workspace, std::vector<pair_t>& results);

}  // namespace swarm
