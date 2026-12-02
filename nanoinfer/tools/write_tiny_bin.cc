// Writes the seed-generated tiny weights as a NIM1 .bin for the offline
// Python tools (oracle.py / make_engine_oracle.py).
//
// tiny weights are generated on the C++ side by a fixed-seed PRNG (no weight
// bytes in the repo). For Python to get bit-identical weights, either the
// PRNG is reimplemented (a second copy that can drift) or C++ writes them
// out. This tool is the latter.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>

#include "nanoinfer/model.h"

int main(int argc, char** argv) {
  if (argc != 3) {
    std::fprintf(stderr, "usage: write_tiny_bin <seed> <out.bin>\n");
    return 2;
  }
  const uint64_t seed = std::strtoull(argv[1], nullptr, 10);
  const nanoinfer::Result<void> r =
      nanoinfer::write_model_bin(nanoinfer::make_tiny_weights(seed), argv[2]);
  if (!r) {
    std::fprintf(stderr, "write_tiny_bin: failed to write %s\n", argv[2]);
    return 1;
  }
  return 0;
}
