#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN

#include <cmath>
#include <cstddef>
#include <vector>

#include <doctest.h>
#include <swarm/distances.hpp>

using namespace swarm;

namespace {

float reference_l2(const float* first, const float* second, size_t dimension) {
  float result = 0.0f;
  for (size_t index = 0; index < dimension; ++index) {
    const float difference = first[index] - second[index];
    result += difference * difference;
  }
  return result;
}

float reference_ip(const float* first, const float* second, size_t dimension) {
  float inner_product = 0.0f;
  for (size_t index = 0; index < dimension; ++index) {
    inner_product += first[index] * second[index];
  }
  return 1.0f - inner_product;
}

}  // namespace

TEST_CASE("typed distance kernels match scalar references across SIMD tails") {
  const std::vector<size_t> dimensions = {
      1, 3, 15, 16, 17, 31, 32, 33, 96, 100, 200, 768};

  for (const size_t dimension : dimensions) {
    CAPTURE(dimension);
    std::vector<float> first(dimension);
    std::vector<float> second(dimension);
    for (size_t index = 0; index < dimension; ++index) {
      first[index] = std::sin(static_cast<float>(index) * 0.17f) + 0.25f;
      second[index] = std::cos(static_cast<float>(index) * 0.11f) - 0.5f;
    }

    const float l2 = distances::distance<DistanceType::L2>(
        first.data(), second.data(), dimension);
    const float ip = distances::distance<DistanceType::IP>(
        first.data(), second.data(), dimension);

    CHECK(l2 == doctest::Approx(reference_l2(first.data(), second.data(), dimension))
                    .epsilon(1e-5));
    CHECK(ip == doctest::Approx(reference_ip(first.data(), second.data(), dimension))
                    .epsilon(1e-5));
  }
}

TEST_CASE("distance type parsing is case insensitive") {
  CHECK(to_DistanceType("L2") == DistanceType::L2);
  CHECK(to_DistanceType("l2") == DistanceType::L2);
  CHECK(to_DistanceType("IP") == DistanceType::IP);
  CHECK(to_DistanceType("ip") == DistanceType::IP);
  CHECK(to_DistanceType("cosine") == DistanceType::invalid);
  CHECK(to_string(DistanceType::L2) == "L2");
  CHECK(to_string(DistanceType::IP) == "IP");
}
