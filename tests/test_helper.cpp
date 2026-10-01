#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN

#include <doctest.h>

#include "../scripts/helper.hpp"

TEST_CASE("gamma optimization returns the smallest feasible upper bound") {
  std::vector<float> evaluated;
  const auto result = helper::optimize_gamma(
      [&evaluated](float gamma) {
        evaluated.push_back(gamma);
        return static_cast<double>(gamma);
      },
      0.6, 0.2f);

  REQUIRE(result.has_value());
  CHECK(result->gamma >= 0.6f);
  CHECK(result->gamma - 0.6f <= 0.001f);
  CHECK(result->recall >= 0.6);
  CHECK(evaluated.front() == doctest::Approx(0.0f));
  CHECK(evaluated[1] == doctest::Approx(0.2f));
  CHECK(evaluated[2] == doctest::Approx(0.4f));
  CHECK(evaluated[3] == doctest::Approx(0.8f));
  CHECK(std::find(evaluated.begin(), evaluated.end(), 1.0f) == evaluated.end());
  CHECK(evaluated.back() == doctest::Approx(result->gamma));
}

TEST_CASE("gamma optimization handles both search boundaries") {
  size_t evaluations = 0;
  const auto zero = helper::optimize_gamma(
      [&evaluations](float) {
        ++evaluations;
        return 0.9;
      },
      0.8, 0.2f);
  REQUIRE(zero.has_value());
  CHECK(zero->gamma == doctest::Approx(0.0f));
  CHECK(evaluations == 1);

  evaluations = 0;
  const auto unreachable = helper::optimize_gamma(
      [&evaluations](float gamma) {
        ++evaluations;
        return 0.4 * static_cast<double>(gamma);
      },
      0.5, 0.2f);
  CHECK_FALSE(unreachable.has_value());
  CHECK(evaluations == 5);
}

TEST_CASE("gamma optimization validates its tolerance") {
  CHECK_THROWS_AS(helper::optimize_gamma([](float) { return 1.0; }, 0.5, 0.2f, 0.0f),
                  std::invalid_argument);
  CHECK_THROWS_AS(helper::optimize_gamma([](float) { return 1.0; }, 0.5, 0.0f),
                  std::invalid_argument);
  CHECK_THROWS_AS(helper::optimize_gamma([](float) { return 1.0; }, 0.5, 1.1f),
                  std::invalid_argument);
}

TEST_CASE("results use the active search parameter as the CSV column") {
  const std::string path = "/tmp/swarm-helper-results-test.csv";
  helper::Results results;
  results.file_path = path;
  results.search_parameter_name = "gamma";
  CHECK(results.init_results_file().find("threads_per_query,gamma,recall") !=
        std::string::npos);

  results.search_parameter_value = 0.25;
  results.latencies = {1.0};
  results.compute_latency_percentiles();
  CHECK(results.save_results_row("adaptive").find(",0.250000,") !=
        std::string::npos);

  results.search_parameter_name = "beam_width";
  CHECK(results.init_results_file().find("threads_per_query,beam_width,recall") !=
        std::string::npos);
  std::filesystem::remove(path);
}
