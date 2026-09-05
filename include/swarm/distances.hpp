#pragma once

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <stdexcept>
#include <string>

#if defined(__AVX512F__)
#include <immintrin.h>
#endif

namespace swarm {

enum struct DistanceType { invalid, L2, IP };

inline std::string to_string(DistanceType value) {
  switch (value) {
    case DistanceType::L2:
      return "L2";
    case DistanceType::IP:
      return "IP";
    default:
      return "invalid";
  }
}

inline DistanceType to_DistanceType(std::string value) {
  std::transform(value.begin(), value.end(), value.begin(),
                 [](unsigned char character) {
                   return static_cast<char>(std::toupper(character));
                 });
  if (value == "L2") return DistanceType::L2;
  if (value == "IP") return DistanceType::IP;
  return DistanceType::invalid;
}

namespace distances {

#if defined(__GNUC__) || defined(__clang__)
#define SWARM_DISTANCE_INLINE inline __attribute__((always_inline))
#else
#define SWARM_DISTANCE_INLINE inline
#endif

// Squared L2 or 1-minus-inner-product distance. The metric is a compile-time
// parameter so the search traversal can inline this body into its neighbor loop.
template <DistanceType Metric>
SWARM_DISTANCE_INLINE float distance(const float* first, const float* second,
                                     size_t dimension) noexcept {
  static_assert(Metric == DistanceType::L2 || Metric == DistanceType::IP,
                "Unsupported distance metric");

#if defined(__AVX512F__)
  const size_t vectorized_dimension = dimension - dimension % 16;
  __m512 sum = _mm512_setzero_ps();

  size_t index = 0;
  for (; index < vectorized_dimension; index += 16) {
    const __m512 left = _mm512_loadu_ps(first + index);
    const __m512 right = _mm512_loadu_ps(second + index);
    if constexpr (Metric == DistanceType::L2) {
      const __m512 difference = _mm512_sub_ps(left, right);
#if defined(__FMA__)
      sum = _mm512_fmadd_ps(difference, difference, sum);
#else
      sum = _mm512_add_ps(sum, _mm512_mul_ps(difference, difference));
#endif
    } else {
#if defined(__FMA__)
      sum = _mm512_fmadd_ps(left, right, sum);
#else
      sum = _mm512_add_ps(sum, _mm512_mul_ps(left, right));
#endif
    }
  }

  float result = _mm512_reduce_add_ps(sum);
  for (; index < dimension; ++index) {
    if constexpr (Metric == DistanceType::L2) {
      const float difference = first[index] - second[index];
      result += difference * difference;
    } else {
      result += first[index] * second[index];
    }
  }
#else
  float result = 0.0f;
  for (size_t index = 0; index < dimension; ++index) {
    if constexpr (Metric == DistanceType::L2) {
      const float difference = first[index] - second[index];
      result += difference * difference;
    } else {
      result += first[index] * second[index];
    }
  }
#endif

  if constexpr (Metric == DistanceType::IP) return 1.0f - result;
  return result;
}

#undef SWARM_DISTANCE_INLINE

}  // namespace distances
}  // namespace swarm
