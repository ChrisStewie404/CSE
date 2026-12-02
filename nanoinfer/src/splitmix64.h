// Deterministic PRNG for generating the tiny model and tiny tokenizer.
// splitmix64 is pure 64-bit integer arithmetic, so one seed gives the same
// bits on every platform and compiler; that is what lets the repo hold zero
// bytes of weights.
#pragma once
#include <cstdint>

namespace nanoinfer {

struct SplitMix64 {
  uint64_t state;

  uint64_t next() {
    uint64_t z = (state += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
  }

  /// Uniform on [0,1) from the top 53 bits.
  double uniform() { return double(next() >> 11) * 0x1.0p-53; }

  /// Uniform integer on [0, n). n must be > 0.
  uint64_t below(uint64_t n) { return next() % n; }
};

}  // namespace nanoinfer
