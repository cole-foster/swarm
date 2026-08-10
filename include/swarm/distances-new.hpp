#pragma once

#include <cstddef>
#include <string>

#if defined(__AVX512F__)
  #include <immintrin.h>
#endif

namespace swarm {
namespace distances {

// Squared L2 distance between two float vectors.
inline float distance_L2(const float* a, const float* b, size_t dim) {
#if defined(__AVX512F__)
  size_t simd_dim = (dim / 16) * 16;
  __m512 sum = _mm512_setzero_ps();

  size_t i = 0;
  for (; i < simd_dim; i += 16) {
    __m512 va = _mm512_loadu_ps(a + i);
    __m512 vb = _mm512_loadu_ps(b + i);
    __m512 diff = _mm512_sub_ps(va, vb);
    sum = _mm512_fmadd_ps(diff, diff, sum);
  }

  float result = _mm512_reduce_add_ps(sum);

  for (; i < dim; ++i) {
    float diff = a[i] - b[i];
    result += diff * diff;
  }

  return result;
#else
  float result = 0.0f;
  for (size_t i = 0; i < dim; ++i) {
    float diff = a[i] - b[i];
    result += diff * diff;
  }
  return result;
#endif
}

// Inner-product distance = 1 - dot(a, b).
inline float distance_IP(const float* a, const float* b, size_t dim) {
#if defined(__AVX512F__)
  size_t simd_dim = (dim / 16) * 16;
  __m512 sum = _mm512_setzero_ps();

  size_t i = 0;
  for (; i < simd_dim; i += 16) {
    __m512 va = _mm512_loadu_ps(a + i);
    __m512 vb = _mm512_loadu_ps(b + i);
    sum = _mm512_fmadd_ps(va, vb, sum);
  }

  float dot = _mm512_reduce_add_ps(sum);

  for (; i < dim; ++i) {
    dot += a[i] * b[i];
  }

  return 1.0f - dot;
#else
  float dot = 0.0f;
  for (size_t i = 0; i < dim; ++i) {
    dot += a[i] * b[i];
  }
  return 1.0f - dot;
#endif
}

}  // namespace distances
}  // namespace swarm