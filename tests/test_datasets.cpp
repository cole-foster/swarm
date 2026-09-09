#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN

#include <doctest.h>

#include <unistd.h>

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <datasets.hpp>

namespace {

class TemporaryFile {
 public:
  explicit TemporaryFile(const std::string& suffix) {
    static std::atomic<size_t> next_id{0};
    path_ = std::filesystem::temp_directory_path() /
            ("swarm-datasets-" + std::to_string(::getpid()) + "-" +
             std::to_string(next_id.fetch_add(1)) + suffix);
  }

  ~TemporaryFile() {
    std::error_code error;
    std::filesystem::remove(path_, error);
  }

  TemporaryFile(const TemporaryFile&) = delete;
  TemporaryFile& operator=(const TemporaryFile&) = delete;

  const std::string string() const { return path_.string(); }

 private:
  std::filesystem::path path_;
};

template <typename T>
void write_matrix(const std::string& path, uint32_t rows, uint32_t dimensions,
                  const std::vector<T>& values) {
  std::ofstream output(path, std::ios::binary | std::ios::trunc);
  if (!output) throw std::runtime_error("Unable to create test matrix");
  output.write(reinterpret_cast<const char*>(&rows), sizeof(rows));
  output.write(reinterpret_cast<const char*>(&dimensions), sizeof(dimensions));
  output.write(reinterpret_cast<const char*>(values.data()),
               static_cast<std::streamsize>(values.size() * sizeof(T)));
  if (!output) throw std::runtime_error("Unable to write test matrix");
}

void write_ground_truth(const std::string& path, uint32_t rows, uint32_t width,
                        const std::vector<uint32_t>& neighbors,
                        const std::vector<float>& distances) {
  std::ofstream output(path, std::ios::binary | std::ios::trunc);
  if (!output) throw std::runtime_error("Unable to create test ground truth");
  output.write(reinterpret_cast<const char*>(&rows), sizeof(rows));
  output.write(reinterpret_cast<const char*>(&width), sizeof(width));
  output.write(reinterpret_cast<const char*>(neighbors.data()),
               static_cast<std::streamsize>(neighbors.size() *
                                            sizeof(uint32_t)));
  output.write(reinterpret_cast<const char*>(distances.data()),
               static_cast<std::streamsize>(distances.size() * sizeof(float)));
  if (!output) throw std::runtime_error("Unable to write test ground truth");
}

datasets::MatrixLoadOptions test_options(size_t threads = 1,
                                         size_t block_bytes = 64) {
  datasets::MatrixLoadOptions options;
  options.num_threads = threads;
  options.block_bytes = block_bytes;
  options.pin_threads = false;
  return options;
}

}  // namespace

static_assert(!std::is_copy_constructible_v<datasets::Matrix>);
static_assert(!std::is_copy_assignable_v<datasets::Matrix>);
static_assert(std::is_move_constructible_v<datasets::Matrix>);
static_assert(!std::is_copy_constructible_v<datasets::GroundTruth>);
static_assert(std::is_move_constructible_v<datasets::GroundTruth>);

TEST_CASE("Data type names are parsed without dataset knowledge") {
  CHECK(datasets::to_data_type("float") == datasets::DataType::Float);
  CHECK(datasets::to_data_type("FLOAT32") == datasets::DataType::Float);
  CHECK(datasets::to_data_type("int8_t") == datasets::DataType::Int8);
  CHECK(datasets::to_data_type("UINT8") == datasets::DataType::UInt8);
  CHECK_THROWS_AS(datasets::to_data_type("double"), std::invalid_argument);
}

TEST_CASE("Float matrices load directly and may select an initial row range") {
  TemporaryFile file(".fbin");
  const std::vector<float> values = {
      1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f,
      7.0f, 8.0f, 9.0f, 10.0f, 11.0f, 12.0f};
  write_matrix(file.string(), 4, 3, values);

  auto options = test_options(2, 12);
  options.maximum_rows = 3;
  datasets::Matrix matrix =
      datasets::Matrix::load(file.string(), datasets::DataType::Float,
                             options);

  CHECK(matrix.rows() == 3);
  CHECK(matrix.dimension() == 3);
  CHECK(matrix.size_bytes() == 9 * sizeof(float));
  for (size_t i = 0; i < 9; ++i) CHECK(matrix.data()[i] == values[i]);
  CHECK(matrix.row(2)[1] == doctest::Approx(8.0f));

  const auto pointers = matrix.row_pointers(2);
  REQUIRE(pointers.size() == 2);
  CHECK(pointers[0] == matrix.row(0));
  CHECK(pointers[1] == matrix.row(1));
  CHECK_THROWS_AS(matrix.row(3), std::out_of_range);
}

TEST_CASE("Signed byte matrices convert into tightly packed floats") {
  TemporaryFile file(".i8bin");
  const std::vector<int8_t> values = {-128, -1, 0, 1, 42, 127};
  write_matrix(file.string(), 2, 3, values);

  const datasets::Matrix matrix = datasets::Matrix::load(
      file.string(), datasets::DataType::Int8, test_options(2, 3));

  REQUIRE(matrix.rows() == 2);
  REQUIRE(matrix.dimension() == 3);
  for (size_t i = 0; i < values.size(); ++i) {
    CHECK(matrix.data()[i] == static_cast<float>(values[i]));
  }
}

TEST_CASE("Unsigned byte matrices convert into tightly packed floats") {
  TemporaryFile file(".u8bin");
  const std::vector<uint8_t> values = {0, 1, 127, 128, 254, 255};
  write_matrix(file.string(), 3, 2, values);

  const datasets::Matrix matrix = datasets::Matrix::load(
      file.string(), datasets::DataType::UInt8, test_options(3, 2));

  REQUIRE(matrix.rows() == 3);
  REQUIRE(matrix.dimension() == 2);
  for (size_t i = 0; i < values.size(); ++i) {
    CHECK(matrix.data()[i] == static_cast<float>(values[i]));
  }
}

TEST_CASE("Base and query matrices have independent move-only ownership") {
  TemporaryFile base_file("-base.fbin");
  TemporaryFile query_file("-query.fbin");
  write_matrix<float>(base_file.string(), 2, 2, {1, 2, 3, 4});
  write_matrix<float>(query_file.string(), 1, 2, {9, 10});

  datasets::Matrix base = datasets::Matrix::load(
      base_file.string(), datasets::DataType::Float, test_options());
  datasets::Matrix queries = datasets::Matrix::load(
      query_file.string(), datasets::DataType::Float, test_options());

  REQUIRE(base.data() != queries.data());
  datasets::Matrix moved_base = std::move(base);
  CHECK(moved_base.row(1)[1] == doctest::Approx(4.0f));
  CHECK(queries.row(0)[1] == doctest::Approx(10.0f));
}

TEST_CASE("Parallel loading handles many independently read chunks") {
  TemporaryFile file("-parallel.fbin");
  std::vector<float> values(96);
  for (size_t i = 0; i < values.size(); ++i) {
    values[i] = static_cast<float>(i) - 20.0f;
  }
  write_matrix(file.string(), 32, 3, values);

  const datasets::Matrix matrix = datasets::Matrix::load(
      file.string(), datasets::DataType::Float, test_options(4, 1));
  for (size_t i = 0; i < values.size(); ++i) {
    CHECK(matrix.data()[i] == values[i]);
  }
}

TEST_CASE("Pinned loading follows the thread ID to CPU ID convention") {
  cpu_set_t allowed_cpus;
  CPU_ZERO(&allowed_cpus);
  if (::sched_getaffinity(0, sizeof(allowed_cpus), &allowed_cpus) != 0 ||
      !CPU_ISSET(0, &allowed_cpus) || !CPU_ISSET(1, &allowed_cpus)) {
    return;
  }

  TemporaryFile file("-pinned.i8bin");
  std::vector<int8_t> values(64);
  for (size_t i = 0; i < values.size(); ++i) {
    values[i] = static_cast<int8_t>(i - 32);
  }
  write_matrix(file.string(), 32, 2, values);

  auto options = test_options(2, 2);
  options.pin_threads = true;
  const datasets::Matrix matrix = datasets::Matrix::load(
      file.string(), datasets::DataType::Int8, options);
  for (size_t i = 0; i < values.size(); ++i) {
    CHECK(matrix.data()[i] == static_cast<float>(values[i]));
  }
}

TEST_CASE("Ground truth owns flat IDs and computes recall") {
  TemporaryFile file(".gtbin");
  const std::vector<uint32_t> neighbors = {1, 2, 3, 4, 5, 6};
  const std::vector<float> distances = {0, 1, 2, 0, 1, 2};
  write_ground_truth(file.string(), 2, 3, neighbors, distances);

  datasets::GroundTruth ground_truth =
      datasets::GroundTruth::load(file.string());
  CHECK(ground_truth.rows() == 2);
  CHECK(ground_truth.neighbors_per_query() == 3);
  CHECK(ground_truth.row(0)[2] == 3);
  CHECK(ground_truth.row(1)[0] == 4);
  CHECK(ground_truth.distance_row(0)[2] == 2.0f);
  CHECK(ground_truth.distance_row(1)[1] == 1.0f);

  const std::vector<std::vector<std::pair<float, uint32_t>>> results = {
      {{0.0f, 1}, {0.1f, 1}, {0.2f, 2}},
      {{0.0f, 4}, {0.1f, 5}, {0.2f, 6}}};
  CHECK(ground_truth.compute_recall(results, 3) ==
        doctest::Approx(5.0 / 6.0));
  CHECK_THROWS_AS(ground_truth.compute_recall(results, 4),
                  std::invalid_argument);
  CHECK_THROWS_AS(ground_truth.row(2), std::out_of_range);
  CHECK_THROWS_AS(ground_truth.distance_row(2), std::out_of_range);
}

TEST_CASE("Ground truth accepts estimated neighbors within the kth distance") {
  TemporaryFile file(".gtbin");
  write_ground_truth(file.string(), 1, 3, {10, 20, 30},
                     {1.0f, 2.0f, 3.0f});

  datasets::GroundTruth ground_truth =
      datasets::GroundTruth::load(file.string());

  const std::vector<std::vector<std::pair<float, uint32_t>>> results = {
      {{100.0f, 10}, {3.0f, 40}, {3.01f, 50}}};
  CHECK(ground_truth.compute_recall(results, 3) ==
        doctest::Approx(2.0 / 3.0));

  const std::vector<std::vector<std::pair<float, uint32_t>>> duplicates = {
      {{1.0f, 10}, {2.0f, 10}, {3.0f, 40}}};
  CHECK(ground_truth.compute_recall(duplicates, 3) ==
        doctest::Approx(2.0 / 3.0));
}

TEST_CASE("Malformed matrix files are rejected before allocation") {
  SUBCASE("partial header") {
    TemporaryFile file("-header.fbin");
    std::ofstream output(file.string(), std::ios::binary);
    const uint32_t rows = 3;
    output.write(reinterpret_cast<const char*>(&rows), sizeof(rows));
    output.close();
    CHECK_THROWS_AS(datasets::Matrix::load(
                        file.string(), datasets::DataType::Float,
                        test_options()),
                    std::runtime_error);
  }

  SUBCASE("zero dimension") {
    TemporaryFile file("-zero.fbin");
    write_matrix<float>(file.string(), 2, 0, {});
    CHECK_THROWS_AS(datasets::Matrix::load(
                        file.string(), datasets::DataType::Float,
                        test_options()),
                    std::runtime_error);
  }

  SUBCASE("truncated payload") {
    TemporaryFile file("-short.fbin");
    write_matrix<float>(file.string(), 2, 2, {1, 2, 3});
    CHECK_THROWS_AS(datasets::Matrix::load(
                        file.string(), datasets::DataType::Float,
                        test_options()),
                    std::runtime_error);
  }

  SUBCASE("trailing data") {
    TemporaryFile file("-long.i8bin");
    write_matrix<int8_t>(file.string(), 1, 2, {1, 2, 3});
    CHECK_THROWS_AS(datasets::Matrix::load(
                        file.string(), datasets::DataType::Int8,
                        test_options()),
                    std::runtime_error);
  }

  SUBCASE("incorrect source type") {
    TemporaryFile file("-type.fbin");
    write_matrix<float>(file.string(), 1, 2, {1, 2});
    CHECK_THROWS_AS(datasets::Matrix::load(
                        file.string(), datasets::DataType::UInt8,
                        test_options()),
                    std::runtime_error);
  }

  SUBCASE("overflow-sized header") {
    TemporaryFile file("-overflow.fbin");
    write_matrix<float>(file.string(), std::numeric_limits<uint32_t>::max(),
                        std::numeric_limits<uint32_t>::max(), {});
    CHECK_THROWS_AS(datasets::Matrix::load(
                        file.string(), datasets::DataType::Float,
                        test_options()),
                    std::runtime_error);
  }
}

TEST_CASE("Ground truth requires both ID and distance payloads") {
  TemporaryFile file("-short.gtbin");
  write_ground_truth(file.string(), 1, 2, {3, 4}, {0.1f});
  CHECK_THROWS_AS(datasets::GroundTruth::load(file.string()),
                  std::runtime_error);
}
