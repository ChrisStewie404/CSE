// In-memory generation of the tiny model and its "NIM1" serialisation.
#include "nanoinfer/model.h"

#include <cmath>
#include <cstdio>
#include <numbers>

#include "splitmix64.h"

namespace nanoinfer {
namespace {

/// Box-Muller: two uniforms to one standard normal (the second output is
/// dropped for simplicity). The lower clamp avoids log(0).
double normal(SplitMix64& rng) {
  double u1 = rng.uniform();
  if (u1 < 1e-300) u1 = 1e-300;
  double u2 = rng.uniform();
  return std::sqrt(-2.0 * std::log(u1)) *
         std::cos(2.0 * std::numbers::pi * u2);
}

/// Appends n bf16 values drawn from N(0, stddev) to out.
void fill_normal(std::vector<uint16_t>& out, size_t n, double stddev,
                 SplitMix64& rng) {
  for (size_t i = 0; i < n; ++i)
    out.push_back(f32_to_bf16(float(normal(rng) * stddev)));
}

/// Appends n bf16 1.0 values to out, the HF initial value of RMSNorm weights.
void fill_ones(std::vector<uint16_t>& out, size_t n) {
  for (size_t i = 0; i < n; ++i) out.push_back(f32_to_bf16(1.0f));
}

}  // namespace

ModelConfig tiny_config() {
  ModelConfig c;
  c.n_layers = 4;
  // A scaled-down Qwen3-0.6B: head_dim 128 and GQA 3:1 as in the real model,
  // so head_dim != dim / n_heads (384 / 6 = 64) here too. Sized so every
  // per-layer matvec (smallest: k/v, 256x384) is large enough that opening an
  // OpenMP region always pays; the earlier 128-wide tiny needed a work
  // threshold to avoid parallel slowdowns.
  c.dim = 384;
  c.n_heads = 6;
  c.n_kv_heads = 2;
  c.head_dim = 128;
  c.hidden_dim = 1024;
  c.vocab_size = 2048;
  c.max_seq_len = 4096;
  c.rms_norm_eps = 1e-6f;
  c.rope_theta = 1e6f;
  c.tied_embeddings = true;
  c.eos_ids = {2047};  // tiny has one stop token, the last in the vocab
  return c;
}

ModelWeights make_tiny_weights(uint64_t seed) {
  ModelConfig c = tiny_config();
  SplitMix64 rng{seed};

  // One contiguous buffer in "NIM1" tensor order, so write_model_bin can
  // write it out whole.
  auto buf = std::make_shared<std::vector<uint16_t>>();
  buf->reserve(size_t(c.vocab_size) * c.dim +
               size_t(c.n_layers) * (2 * c.dim + 2 * c.head_dim +
                                     size_t(c.n_heads) * c.head_dim * c.dim * 2 +
                                     size_t(c.n_kv_heads) * c.head_dim * c.dim * 2 +
                                     size_t(c.hidden_dim) * c.dim * 3) +
               c.dim);

  // HF's initializer_range is 0.02, tuned for the 28-layer real model. With
  // 4 layers, tied embeddings and all-ones norms, 0.02 lets the embedding
  // dominate the residual stream and the model repeats one token (0/40
  // random prompts usable). At 0.2 the same prompts yield 16-32 distinct
  // tokens.
  const double kInit = 0.2;
  const size_t q_out = size_t(c.n_heads) * c.head_dim;
  const size_t kv_out = size_t(c.n_kv_heads) * c.head_dim;

  // Record each tensor's [offset, length] in buf and make spans at the end:
  // the vector relocates as it grows, invalidating earlier pointers.
  struct Slice { size_t off, len; };
  auto emit_normal = [&](size_t n) {
    Slice s{buf->size(), n};
    fill_normal(*buf, n, kInit, rng);
    return s;
  };
  auto emit_ones = [&](size_t n) {
    Slice s{buf->size(), n};
    fill_ones(*buf, n);
    return s;
  };

  Slice embed = emit_normal(size_t(c.vocab_size) * c.dim);
  struct LayerSlices {
    Slice input_norm, q, k, v, q_norm, k_norm, o, post_attn_norm, gate, up, down;
  };
  std::vector<LayerSlices> ls;
  ls.reserve(c.n_layers);
  for (uint32_t i = 0; i < c.n_layers; ++i) {
    LayerSlices s;
    s.input_norm = emit_ones(c.dim);
    s.q = emit_normal(q_out * c.dim);
    s.k = emit_normal(kv_out * c.dim);
    s.v = emit_normal(kv_out * c.dim);
    s.q_norm = emit_ones(c.head_dim);
    s.k_norm = emit_ones(c.head_dim);
    s.o = emit_normal(size_t(c.dim) * q_out);
    s.post_attn_norm = emit_ones(c.dim);
    s.gate = emit_normal(size_t(c.hidden_dim) * c.dim);
    s.up = emit_normal(size_t(c.hidden_dim) * c.dim);
    s.down = emit_normal(size_t(c.dim) * c.hidden_dim);
    ls.push_back(s);
  }
  Slice final_norm = emit_ones(c.dim);

  const uint16_t* base = buf->data();
  auto view = [&](Slice s) { return std::span<const uint16_t>(base + s.off, s.len); };

  ModelWeights w;
  w.cfg = c;
  w.owner = buf;  // shared_ptr<vector<uint16_t>> converts to shared_ptr<void>
  w.embed = view(embed);
  w.lm_head = w.embed;  // tied
  w.final_norm = view(final_norm);
  w.layers.reserve(c.n_layers);
  for (const LayerSlices& s : ls) {
    LayerWeights l;
    l.input_norm = view(s.input_norm);
    l.q = view(s.q);
    l.k = view(s.k);
    l.v = view(s.v);
    l.q_norm = view(s.q_norm);
    l.k_norm = view(s.k_norm);
    l.o = view(s.o);
    l.post_attn_norm = view(s.post_attn_norm);
    l.gate = view(s.gate);
    l.up = view(s.up);
    l.down = view(s.down);
    w.layers.push_back(l);
  }
  return w;
}

Result<void> write_model_bin(const ModelWeights& w, const std::string& path) {
  // unique_ptr with a custom deleter: no error path leaks the FILE*.
  std::unique_ptr<std::FILE, int (*)(std::FILE*)> f(
      std::fopen(path.c_str(), "wb"), &std::fclose);
  if (!f) return std::unexpected(InferError::BadModelFile);

  std::vector<uint8_t> header(256, 0);
  auto put_u32 = [&](size_t off, uint32_t v) {
    std::memcpy(header.data() + off, &v, 4);
  };
  auto put_f32 = [&](size_t off, float v) {
    std::memcpy(header.data() + off, &v, 4);
  };
  std::memcpy(header.data(), "NIM1", 4);
  put_u32(4, 1);
  const ModelConfig& c = w.cfg;
  const uint32_t dims[8] = {c.n_layers,   c.dim,        c.n_heads,
                            c.n_kv_heads, c.head_dim,   c.hidden_dim,
                            c.vocab_size, c.max_seq_len};
  for (int i = 0; i < 8; ++i) put_u32(8 + 4 * i, dims[i]);
  put_f32(40, c.rms_norm_eps);
  put_f32(44, c.rope_theta);
  put_u32(48, c.tied_embeddings ? 1u : 0u);
  put_u32(52, uint32_t(c.eos_ids.size()));
  for (size_t i = 0; i < c.eos_ids.size(); ++i)
    put_u32(56 + 4 * i, c.eos_ids[i]);
  if (std::fwrite(header.data(), 1, 256, f.get()) != 256)
    return std::unexpected(InferError::BadModelFile);

  // Write in the fixed "NIM1" order. lm_head is omitted when tied.
  auto put = [&](std::span<const uint16_t> t) {
    return std::fwrite(t.data(), sizeof(uint16_t), t.size(), f.get()) == t.size();
  };
  if (!put(w.embed)) return std::unexpected(InferError::BadModelFile);
  for (const LayerWeights& l : w.layers) {
    for (std::span<const uint16_t> t :
         {l.input_norm, l.q, l.k, l.v, l.q_norm, l.k_norm, l.o,
          l.post_attn_norm, l.gate, l.up, l.down})
      if (!put(t)) return std::unexpected(InferError::BadModelFile);
  }
  if (!put(w.final_norm)) return std::unexpected(InferError::BadModelFile);
  if (!c.tied_embeddings && !put(w.lm_head))
    return std::unexpected(InferError::BadModelFile);
  return {};
}

}  // namespace nanoinfer
