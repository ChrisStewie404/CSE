// Self-containment and numeric checks for the kernels module. Includes only
// kernels.h and links no engine: the primitives are independent of any engine,
// so all three engines can build on them.
#include <cmath>
#include <cstdint>
#include <cstring>
#include <span>
#include <vector>

#include <gtest/gtest.h>

#include "nanoinfer/kernels.h"

namespace {

/// Truncates f32 to bf16 (upper 16 bits); for building weights.
uint16_t f32_to_bf16(float v) {
  uint32_t bits;
  std::memcpy(&bits, &v, sizeof(bits));
  return uint16_t(bits >> 16);
}

}  // namespace

TEST(ProvidedKernels, MatvecRowsMatchesHandComputedDotProduct) {
  // W = [[1, 2], [3, 4]], x = [5, 6] -> y = [17, 39]
  const std::vector<uint16_t> w{f32_to_bf16(1.0f), f32_to_bf16(2.0f),
                                f32_to_bf16(3.0f), f32_to_bf16(4.0f)};
  const std::vector<float> x{5.0f, 6.0f};
  std::vector<float> y(2, 0.0f);
  nanoinfer::matvec_rows(y.data(), w.data(), x.data(), 0, 2, 2);
  EXPECT_FLOAT_EQ(y[0], 17.0f);
  EXPECT_FLOAT_EQ(y[1], 39.0f);
}

TEST(ProvidedKernels, SoftmaxInPlaceSumsToOne) {
  std::vector<float> x{1.0f, 2.0f, 3.0f};
  nanoinfer::softmax_in_place(x);
  EXPECT_NEAR(x[0] + x[1] + x[2], 1.0f, 1e-6f);
  EXPECT_LT(x[0], x[1]);
  EXPECT_LT(x[1], x[2]);
}

TEST(ProvidedKernels, SiluIsXTimesSigmoid) {
  EXPECT_NEAR(nanoinfer::silu(0.0f), 0.0f, 1e-6f);
  EXPECT_NEAR(nanoinfer::silu(1.0f), 1.0f / (1.0f + std::exp(-1.0f)), 1e-6f);
}
