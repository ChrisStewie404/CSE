// Primitives needed by the engine. Each has a fixed summation order, so the
// result does not depend on how the work is split across threads.
#pragma once
#include <cstddef>
#include <cstdint>
#include <span>

namespace nanoinfer {

/// RMSNorm: out[i] = x[i] / sqrt(mean(x^2) + eps) * w[i], in fp32 throughout.
/// out and x may be the same data (in place).
void rms_norm(std::span<float> out, std::span<const float> x,
              std::span<const uint16_t> w, float eps);

/// y[r0, r1) = W[r0, r1) · x, where W is a row-major [rows, cols] bf16 weight;
/// only that slice of y is written. Safe to split rows across threads:
///
///   #pragma omp parallel for
///   for (size_t r = 0; r < rows; ++r)
///     matvec_rows(y, W, x, r, r + 1, cols);
void matvec_rows(float* y, const uint16_t* W, const float* x, size_t r0,
                 size_t r1, size_t cols);

/// RoPE in place over one head's head_dim values at absolute position pos.
/// Pairs i with i + head_dim/2 (Hugging Face's rotate_half convention), not
/// adjacent 2i / 2i+1.
void rope_in_place(std::span<float> head, size_t pos, float theta);

/// In-place softmax; subtracts the max first so exp cannot overflow.
void softmax_in_place(std::span<float> x);

/// SiLU (Qwen3's hidden_act): x * sigmoid(x).
float silu(float x);

}  // namespace nanoinfer
