// nanoinfer's own weight format — "NIM1" is NanoInfer Model v1, not a standard
// you can look up.
//
// Why not GGUF or safetensors: the one file you write in this lab is an engine,
// and either container would put a few hundred lines of index and metadata
// parsing in front of your first forward pass. NIM1 is the table below and
// nothing else; src/model_loader.cc reads it in 150 lines.
//
// The shape is then chosen so that loading does no work at all:
//   - Tensor order is fixed and every size follows from the header's
//     dimensions, so offsets are computable and no index is needed. The 1.2 GB
//     real model is one mmap plus a handful of spans — constant time, and the
//     weights never enter the heap.
//   - bf16, row-major [out, in] is already how matvec_rows walks a weight
//     matrix, so nothing is transposed or converted on the way in.
//   - The seed-generated tiny model is written in this same format, so tests,
//     tools/oracle.py and the server all reach weights through one path.
//
// Layout (little-endian, all tensors bf16, row-major [out, in]):
//
//   0   char magic[4] = "NIM1"
//   4   u32  version  = 1
//   8   u32  n_layers, dim, n_heads, n_kv_heads,
//            head_dim, hidden_dim, vocab_size, max_seq_len
//   40  f32  rms_norm_eps, rope_theta
//   48  u32  flags            bit0 = tied_embeddings
//   52  u32  n_eos
//   56  u32  eos_ids[n_eos]
//   ..  zero padding up to 256
//   256 the tensors, in a fixed order and with no gaps:
//         embed [vocab_size, dim]
//         per layer: input_norm[dim], q[n_heads*head_dim, dim],
//               k[n_kv_heads*head_dim, dim], v[n_kv_heads*head_dim, dim],
//               q_norm[head_dim], k_norm[head_dim], o[dim, n_heads*head_dim],
//               post_attn_norm[dim], gate[hidden_dim, dim],
//               up[hidden_dim, dim], down[dim, hidden_dim]
//         final_norm[dim]
//         lm_head[vocab_size, dim]   — only when flags bit0 == 0
#pragma once
#include <cstdint>
#include <cstring>
#include <memory>
#include <span>
#include <string>
#include <vector>
#include "nanoinfer/result.h"

namespace nanoinfer {

/// bf16 -> f32: bf16 is just the upper 16 bits of an f32, so shift back up.
inline float bf16_to_f32(uint16_t h) {
  uint32_t bits = uint32_t(h) << 16;
  float out;
  std::memcpy(&out, &bits, 4);
  return out;
}

/// f32 -> bf16, round-to-nearest-even. Only used to build weights and in
/// tests.
inline uint16_t f32_to_bf16(float x) {
  uint32_t bits;
  std::memcpy(&bits, &x, 4);
  uint32_t rounding = 0x7fffu + ((bits >> 16) & 1u);
  return uint16_t((bits + rounding) >> 16);
}

/// Architecture parameters of one Qwen3-family model. head_dim is a field of
/// its own, not dim / n_heads (for Qwen3-0.6B those differ: 64 vs 128).
struct ModelConfig {
  uint32_t n_layers = 0;
  uint32_t dim = 0;
  uint32_t n_heads = 0;
  uint32_t n_kv_heads = 0;
  uint32_t head_dim = 0;
  uint32_t hidden_dim = 0;
  uint32_t vocab_size = 0;
  uint32_t max_seq_len = 0;
  float rms_norm_eps = 1e-6f;
  float rope_theta = 1e6f;
  bool tied_embeddings = true;
  std::vector<uint32_t> eos_ids;  // generation stops on any one of them
};

/// Weight views of one layer; all point into ModelWeights::owner and own
/// nothing themselves.
struct LayerWeights {
  std::span<const uint16_t> input_norm, q, k, v, q_norm, k_norm, o,
      post_attn_norm, gate, up, down;
};

/// Weight views of the whole model plus its config. Free to copy: every span
/// points into the one block owner holds, freed when the last copy dies.
struct ModelWeights {
  ModelConfig cfg;
  std::span<const uint16_t> embed;       // [vocab_size, dim]
  std::span<const uint16_t> final_norm;  // [dim]
  std::span<const uint16_t> lm_head;     // when tied, points at embed
  std::vector<LayerWeights> layers;
  std::shared_ptr<void> owner;
};

/// The tiny architecture: structurally identical to Qwen3, only smaller.
ModelConfig tiny_config();

/// Generates the tiny weights from a fixed-seed PRNG — the repository stores
/// no weight files. Same seed, same machine, same weights.
ModelWeights make_tiny_weights(uint64_t seed);

/// Writes ModelWeights to path in the "NIM1" format. BadModelFile on failure.
Result<void> write_model_bin(const ModelWeights& w, const std::string& path);

/// mmaps a "NIM1" file into ModelWeights (owner keeps it mapped); any magic /
/// version / length mismatch returns BadModelFile.
Result<ModelWeights> load_model(const std::string& path);

}  // namespace nanoinfer
