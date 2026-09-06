#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN

#include <doctest.h>

#include <sched.h>
#include <unistd.h>

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <graphs.hpp>

namespace {

class TemporaryFile {
 public:
  explicit TemporaryFile(const std::string& suffix) {
    static std::atomic<size_t> next_id{0};
    path_ = std::filesystem::temp_directory_path() /
            ("swarm-graphs-" + std::to_string(::getpid()) + "-" +
             std::to_string(next_id.fetch_add(1)) + suffix);
  }

  ~TemporaryFile() {
    std::error_code error;
    std::filesystem::remove(path_, error);
  }

  TemporaryFile(const TemporaryFile&) = delete;
  TemporaryFile& operator=(const TemporaryFile&) = delete;

  std::string string() const { return path_.string(); }

 private:
  std::filesystem::path path_;
};

graphs::GraphLoadOptions test_options(size_t threads = 1,
                                      size_t block_bytes = 64) {
  graphs::GraphLoadOptions options;
  options.num_threads = threads;
  options.block_bytes = block_bytes;
  options.pin_threads = false;
  return options;
}

void write_fixed_graph(const std::string& path, uint32_t rows, uint32_t columns,
                       const std::vector<uint32_t>& values) {
  std::ofstream output(path, std::ios::binary | std::ios::trunc);
  if (!output) throw std::runtime_error("Unable to create fixed graph fixture");
  output.write(reinterpret_cast<const char*>(&rows), sizeof(rows));
  output.write(reinterpret_cast<const char*>(&columns), sizeof(columns));
  output.write(reinterpret_cast<const char*>(values.data()),
               static_cast<std::streamsize>(values.size() *
                                            sizeof(uint32_t)));
  if (!output) throw std::runtime_error("Unable to write fixed graph fixture");
}

void write_vamana_graph(
    const std::string& path, uint32_t rows, uint32_t maximum_degree,
    const std::vector<uint32_t>& degrees,
    const std::vector<std::vector<uint32_t>>& neighbors) {
  std::ofstream output(path, std::ios::binary | std::ios::trunc);
  if (!output) throw std::runtime_error("Unable to create Vamana fixture");
  output.write(reinterpret_cast<const char*>(&rows), sizeof(rows));
  output.write(reinterpret_cast<const char*>(&maximum_degree),
               sizeof(maximum_degree));
  output.write(reinterpret_cast<const char*>(degrees.data()),
               static_cast<std::streamsize>(degrees.size() *
                                            sizeof(uint32_t)));
  for (const auto& row : neighbors) {
    output.write(reinterpret_cast<const char*>(row.data()),
                 static_cast<std::streamsize>(row.size() *
                                              sizeof(uint32_t)));
  }
  if (!output) throw std::runtime_error("Unable to write Vamana fixture");
}

void write_hnsw_graph(const std::string& path) {
  constexpr size_t rows = 3;
  constexpr size_t maximum_degree = 2;
  constexpr size_t link_bytes =
      (maximum_degree + 1) * sizeof(uint32_t);
  constexpr size_t row_bytes = link_bytes + sizeof(size_t);

  std::ofstream output(path, std::ios::binary | std::ios::trunc);
  if (!output) throw std::runtime_error("Unable to create HNSW fixture");

  const size_t offset_level_zero = 0;
  const size_t maximum_elements = rows;
  const size_t current_elements = rows;
  const size_t label_offset = link_bytes;
  const size_t data_offset = link_bytes;
  const int maximum_level = 0;
  const uint32_t entry_point = 0;
  const size_t maximum_upper_degree = maximum_degree;
  const size_t upper_degree = maximum_degree;
  const double level_multiplier = 1.0;
  const size_t construction_beam_width = 10;

  output.write(reinterpret_cast<const char*>(&offset_level_zero),
               sizeof(offset_level_zero));
  output.write(reinterpret_cast<const char*>(&maximum_elements),
               sizeof(maximum_elements));
  output.write(reinterpret_cast<const char*>(&current_elements),
               sizeof(current_elements));
  output.write(reinterpret_cast<const char*>(&row_bytes), sizeof(row_bytes));
  output.write(reinterpret_cast<const char*>(&label_offset),
               sizeof(label_offset));
  output.write(reinterpret_cast<const char*>(&data_offset),
               sizeof(data_offset));
  output.write(reinterpret_cast<const char*>(&maximum_level),
               sizeof(maximum_level));
  output.write(reinterpret_cast<const char*>(&entry_point),
               sizeof(entry_point));
  output.write(reinterpret_cast<const char*>(&maximum_upper_degree),
               sizeof(maximum_upper_degree));
  output.write(reinterpret_cast<const char*>(&maximum_degree),
               sizeof(maximum_degree));
  output.write(reinterpret_cast<const char*>(&upper_degree),
               sizeof(upper_degree));
  output.write(reinterpret_cast<const char*>(&level_multiplier),
               sizeof(level_multiplier));
  output.write(reinterpret_cast<const char*>(&construction_beam_width),
               sizeof(construction_beam_width));

  const uint32_t links[rows][maximum_degree + 1] = {
      {2, 1, 2}, {1, 0, 0}, {1, 1, 0}};
  const size_t labels[rows] = {2, 0, 1};
  for (size_t row = 0; row < rows; ++row) {
    output.write(reinterpret_cast<const char*>(links[row]), link_bytes);
    output.write(reinterpret_cast<const char*>(&labels[row]),
                 sizeof(labels[row]));
  }
  if (!output) throw std::runtime_error("Unable to write HNSW fixture");
}

}  // namespace

static_assert(!std::is_copy_constructible_v<graphs::Graph>);
static_assert(!std::is_copy_assignable_v<graphs::Graph>);
static_assert(std::is_move_constructible_v<graphs::Graph>);
static_assert(std::is_move_assignable_v<graphs::Graph>);

TEST_CASE("fixed-degree graph loads directly through parallel blocks") {
  TemporaryFile file("-fixed.bin");
  constexpr uint32_t rows = 8;
  constexpr uint32_t columns = 4;
  std::vector<uint32_t> values(rows * columns);
  for (uint32_t row = 0; row < rows; ++row) {
    values[row * columns] = 3;
    values[row * columns + 1] = (row + 1) % rows;
    values[row * columns + 2] = (row + 2) % rows;
    values[row * columns + 3] = (row + 3) % rows;
  }
  write_fixed_graph(file.string(), rows, columns, values);

  graphs::Graph graph;
  graph.load(file.string(), graphs::GraphName::NONE, test_options(4, 16));

  CHECK(graph.get_dataset_size() == rows);
  CHECK(graph.get_max_degree() == columns - 1);
  for (uint32_t row = 0; row < rows; ++row) {
    uint32_t degree = 0;
    const uint32_t* neighbors = graph.get_neighbors(row, degree);
    REQUIRE(degree == 3);
    CHECK(neighbors[0] == (row + 1) % rows);
    CHECK(neighbors[2] == (row + 3) % rows);
  }

  graphs::Graph moved = std::move(graph);
  CHECK(moved.get_dataset_size() == rows);
  CHECK(graph.get_graph() == nullptr);
}

TEST_CASE("Vamana decoding preserves the first-touched dense layout") {
  TemporaryFile file("-vamana.bin");
  const std::vector<uint32_t> degrees = {2, 1, 3, 0};
  const std::vector<std::vector<uint32_t>> neighbors = {
      {1, 2}, {2}, {0, 1, 3}, {}};
  write_vamana_graph(file.string(), 4, 3, degrees, neighbors);

  graphs::Graph graph;
  graph.load(file.string(), graphs::GraphName::VAMANA,
             test_options(3, 8));

  CHECK(graph.get_dataset_size() == 4);
  CHECK(graph.get_max_degree() == 3);
  for (uint32_t row = 0; row < 4; ++row) {
    uint32_t degree = 0;
    const uint32_t* loaded = graph.get_neighbors(row, degree);
    REQUIRE(degree == degrees[row]);
    for (uint32_t index = 0; index < degree; ++index) {
      CHECK(loaded[index] == neighbors[row][index]);
    }
    for (uint32_t index = degree; index < 3; ++index) {
      CHECK(loaded[index] == 0);
    }
  }
}

TEST_CASE("HNSW decoding preserves external-label row mapping") {
  TemporaryFile file("-hnsw.bin");
  write_hnsw_graph(file.string());

  graphs::Graph graph;
  graph.load(file.string(), graphs::GraphName::HNSW, test_options(3, 8));

  CHECK(graph.get_dataset_size() == 3);
  CHECK(graph.get_max_degree() == 2);

  uint32_t degree = 0;
  const uint32_t* row_zero = graph.get_neighbors(0, degree);
  REQUIRE(degree == 1);
  CHECK(row_zero[0] == 2);

  const uint32_t* row_one = graph.get_neighbors(1, degree);
  REQUIRE(degree == 1);
  CHECK(row_one[0] == 0);

  const uint32_t* row_two = graph.get_neighbors(2, degree);
  REQUIRE(degree == 2);
  CHECK(row_two[0] == 0);
  CHECK(row_two[1] == 1);
}

TEST_CASE("pinned graph loading follows the thread ID to CPU ID convention") {
  cpu_set_t allowed_cpus;
  CPU_ZERO(&allowed_cpus);
  if (::sched_getaffinity(0, sizeof(allowed_cpus), &allowed_cpus) != 0 ||
      !CPU_ISSET(0, &allowed_cpus) || !CPU_ISSET(1, &allowed_cpus)) {
    return;
  }

  TemporaryFile file("-pinned.bin");
  std::vector<uint32_t> values(64);
  for (uint32_t index = 0; index < values.size(); ++index) {
    values[index] = index;
  }
  write_fixed_graph(file.string(), 16, 4, values);

  auto options = test_options(2, 16);
  options.pin_threads = true;
  graphs::Graph graph;
  graph.load(file.string(), graphs::GraphName::NONE, options);
  for (uint32_t index = 0; index < values.size(); ++index) {
    CHECK(graph.get_graph()[index] == values[index]);
  }
}

TEST_CASE("graph loaders reject malformed input and removed formats") {
  CHECK_THROWS_AS(graphs::to_GraphName("DEG"), std::invalid_argument);

  SUBCASE("fixed graph payload is truncated") {
    TemporaryFile file("-short-fixed.bin");
    write_fixed_graph(file.string(), 2, 3, {1, 1, 0});
    graphs::Graph graph;
    CHECK_THROWS_AS(
        graph.load(file.string(), graphs::GraphName::NONE, test_options()),
        std::runtime_error);
  }

  SUBCASE("Vamana neighbor is out of range") {
    TemporaryFile file("-bad-vamana.bin");
    write_vamana_graph(file.string(), 2, 1, {1, 1}, {{1}, {2}});
    graphs::Graph graph;
    CHECK_THROWS_AS(
        graph.load(file.string(), graphs::GraphName::VAMANA, test_options()),
        std::runtime_error);
  }

  SUBCASE("zero block size is rejected") {
    TemporaryFile file("-block-size.bin");
    write_fixed_graph(file.string(), 1, 1, {0});
    auto options = test_options();
    options.block_bytes = 0;
    graphs::Graph graph;
    CHECK_THROWS_AS(
        graph.load(file.string(), graphs::GraphName::NONE, options),
        std::invalid_argument);
  }
}
