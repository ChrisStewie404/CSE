// Implementation of kernels.h, moved out of reference/engine.cc and shared
// by all three engines.
#include "nanoinfer/kernels.h"

#include <algorithm>
#include <cmath>

#include "nanoinfer/model.h"   // bf16_to_f32

#if defined(__ARM_NEON)
#include <arm_neon.h>
#elif defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#endif

namespace nanoinfer {

/// RMSNorm: out[i] = x[i] / sqrt(mean(x^2) + eps) * w[i], all in fp32.
/// out may alias x (QK-Norm is done in place): the sum of squares is
/// finished before any write, and each index is read before it is written.
void rms_norm(std::span<float> out, std::span<const float> x,
              std::span<const uint16_t> w, float eps) {
  float sum_sq = 0.0f;
  for (const float v : x) sum_sq += v * v;
  const float scale = 1.0f / std::sqrt(sum_sq / float(x.size()) + eps);
  for (size_t i = 0; i < x.size(); ++i) out[i] = x[i] * scale * bf16_to_f32(w[i]);
}

/// Computes y[r0, r1) = W[r0, r1) . x, where W is row-major [rows, cols]
/// bf16 (the NIM1 layout). The summation order within a row does not depend
/// on how rows are split, which is why splitting rows across threads keeps
/// the result bit-exact.
///
/// bf16->f32 is "shift left 16 and reinterpret", so the vector widening
/// (NEON vshll_n_u16 / AVX2 cvtepu16 + slli) costs no conversion.
///
/// Measured (Apple M5 / Release / lm_head 151936x1024): scalar 4.7 GFLOP/s,
/// NEON 43.5. Extra scalar accumulators are slower (3.2): the bottleneck is
/// the unused vector unit, not the FP dependency chain.
void matvec_rows(float* y, const uint16_t* W, const float* x, size_t r0,
                 size_t r1, size_t cols) {
  for (size_t r = r0; r < r1; ++r) {
    const uint16_t* row = W + r * cols;
    float acc = 0.0f;
    size_t c = 0;
#if defined(__ARM_NEON)
    float32x4_t a0 = vdupq_n_f32(0), a1 = vdupq_n_f32(0);
    float32x4_t a2 = vdupq_n_f32(0), a3 = vdupq_n_f32(0);
    for (; c + 16 <= cols; c += 16) {
      const uint16x8_t w0 = vld1q_u16(row + c);
      const uint16x8_t w1 = vld1q_u16(row + c + 8);
      a0 = vfmaq_f32(a0, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(w0), 16)),
                     vld1q_f32(x + c));
      a1 = vfmaq_f32(a1, vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(w0), 16)),
                     vld1q_f32(x + c + 4));
      a2 = vfmaq_f32(a2, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(w1), 16)),
                     vld1q_f32(x + c + 8));
      a3 = vfmaq_f32(a3, vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(w1), 16)),
                     vld1q_f32(x + c + 12));
    }
    acc = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
#elif defined(__AVX2__) && defined(__FMA__)
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    for (; c + 16 <= cols; c += 16) {
      const __m128i w0 =
          _mm_loadu_si128(reinterpret_cast<const __m128i*>(row + c));
      const __m128i w1 =
          _mm_loadu_si128(reinterpret_cast<const __m128i*>(row + c + 8));
      a0 = _mm256_fmadd_ps(
          _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(w0), 16)),
          _mm256_loadu_ps(x + c), a0);
      a1 = _mm256_fmadd_ps(
          _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(w1), 16)),
          _mm256_loadu_ps(x + c + 8), a1);
    }
    const __m256 s = _mm256_add_ps(a0, a1);
    __m128 h = _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps(s, 1));
    h = _mm_add_ps(h, _mm_movehl_ps(h, h));
    h = _mm_add_ss(h, _mm_shuffle_ps(h, h, 1));
    acc = _mm_cvtss_f32(h);
#endif
    // Scalar fallback: all columns without a vector path, only the tail with one.
    for (; c < cols; ++c) acc += bf16_to_f32(row[c]) * x[c];
    y[r] = acc;
  }
}

/// Applies RoPE in place to one head of head_dim values at absolute
/// position pos.
///
/// Uses HF's rotate_half convention: i pairs with i + head_dim/2, not with
/// the adjacent 2i / 2i+1 (llama2.c's interleaved form). The wrong pairing
/// raises no error; it just makes every output wrong.
void rope_in_place(std::span<float> head, size_t pos, float theta) {
  const size_t half = head.size() / 2;
  for (size_t i = 0; i < half; ++i) {
    // 1/theta^e rather than theta^(-e): that is how HF computes it; the two
    // differ by about 1 ULP.
    const float inv_freq =
        1.0f / std::pow(theta, float(2 * i) / float(head.size()));
    const float angle = float(pos) * inv_freq;
    const float cos_a = std::cos(angle);
    const float sin_a = std::sin(angle);
    const float lo = head[i];
    const float hi = head[i + half];
    head[i] = lo * cos_a - hi * sin_a;
    head[i + half] = hi * cos_a + lo * sin_a;
  }
}

/// In-place softmax. Subtracts the max before exp to avoid overflow.
void softmax_in_place(std::span<float> x) {
  const float max_v = *std::max_element(x.begin(), x.end());
  float sum = 0.0f;
  for (float& v : x) {
    v = std::exp(v - max_v);
    sum += v;
  }
  for (float& v : x) v /= sum;
}

/// SiLU (Qwen3's hidden_act): x * sigmoid(x).
float silu(float x) { return x / (1.0f + std::exp(-x)); }

}  // namespace nanoinfer
