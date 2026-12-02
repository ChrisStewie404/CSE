// Reference engine: fp32 Qwen3 forward pass, single-threaded.
//
// One generate call runs start to finish on the calling thread, and
// EngineConfig::n_threads is ignored -- when you parallelize, read it
// (engine.h). student/engine.cc starts as a verbatim copy of this file; the
// student copy is the one you edit (lab4-tasks.md §2).
//
// The kernels are already vectorized (src/kernels.cc ships an AVX2 / NEON
// matvec); what the lab adds is parallelism across and inside them.
//
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <span>
#include <vector>

#include "nanoinfer/engine.h"
#include "nanoinfer/kernels.h"
#include "nanoinfer/model.h"
#include "nanoinfer/profile.h"
#include "nanoinfer/result.h"

namespace nanoinfer {
namespace {

/// y = W·x for the whole [rows, cols] bf16 weight matrix.
///   [rows] = [rows × cols] @ [cols]
void matvec(std::span<float> y, std::span<const uint16_t> W,
            std::span<const float> x, size_t rows, size_t cols) {
  // TODO 1: parallelize the below implementation!
  matvec_rows(y.data(), W.data(), x.data(), 0, rows, cols);
}

/// Scratch buffers for one forward pass, sized once and reused for every
/// token of the request.
struct Activations {
  /// max_pos is the number of positions this request may use; it sizes the
  /// per-head attention score buffers.
  Activations(const ModelConfig& c, size_t max_pos)
      : x(c.dim),
        x_norm(c.dim),
        proj_out(c.dim),
        q(size_t(c.n_heads) * c.head_dim),
        attn_out(size_t(c.n_heads) * c.head_dim),
        // One score buffer per Q head rather than one shared buffer. Heads
        // are the natural unit to parallelize attention over, and giving
        // each its own buffer means doing so needs no extra allocation and
        // no write conflicts. On the real model this is 16 × max_pos × 4B,
        // a few hundred KB even for long contexts.
        att(size_t(c.n_heads) * max_pos),
        gate(c.hidden_dim),
        up(c.hidden_dim),
        logits(c.vocab_size) {}

  std::vector<float> x;         // [dim] residual stream; each block accumulates into it
  std::vector<float> x_norm;    // [dim] RMSNorm(x), the input of every projection
  std::vector<float> proj_out;  // [dim] o_proj / down_proj output, added back into x
  std::vector<float> q;         // [n_heads * head_dim] Q for all heads
  std::vector<float> attn_out;  // [n_heads * head_dim] per-head attention output, o_proj's input
  std::vector<float> att;       // [n_heads * max_pos] one score buffer per head
  std::vector<float> gate;      // [hidden_dim] gate_proj output; SwiGLU overwrites it in place
  std::vector<float> up;        // [hidden_dim] up_proj output
  std::vector<float> logits;    // [vocab_size]
};

/// A request's K/V cache, laid out [layer][position][kv_head][head_dim].
///
/// The accessors keep the index arithmetic in one place: a wrong offset
/// usually is still in the array, which corrupts the generation without notice.
class KVCache {
 public:
  KVCache(const ModelConfig& c, size_t max_pos)
      : head_dim_(c.head_dim),
        kv_dim_(size_t(c.n_kv_heads) * c.head_dim),
        max_pos_(max_pos),
        k_(size_t(c.n_layers) * max_pos * kv_dim_),
        v_(size_t(c.n_layers) * max_pos * kv_dim_) {}

  /// All KV heads' K at one (layer, position): kv_dim contiguous floats.
  /// This is the slot the K projection writes in a single matvec.
  std::span<float> k_row(size_t layer, size_t pos) {
    return {k_.data() + row_offset(layer, pos), kv_dim_};
  }
  std::span<float> v_row(size_t layer, size_t pos) {
    return {v_.data() + row_offset(layer, pos), kv_dim_};
  }

  /// One KV head's K at one (layer, position): head_dim floats.
  std::span<float> k(size_t layer, size_t pos, size_t kv_head) {
    return k_row(layer, pos).subspan(kv_head * head_dim_, head_dim_);
  }
  std::span<float> v(size_t layer, size_t pos, size_t kv_head) {
    return v_row(layer, pos).subspan(kv_head * head_dim_, head_dim_);
  }

 private:
  size_t row_offset(size_t layer, size_t pos) const {
    return (layer * max_pos_ + pos) * kv_dim_;
  }

  size_t head_dim_, kv_dim_, max_pos_;
  std::vector<float> k_, v_;
};

/// The forward pass of one Qwen3 model.
/// Every step is written the way the PyTorch model reads — `h = op(x)` — so
/// each intermediate has a name and a shape you can line up with Hugging
/// Face's modeling_qwen3.py. The returned spans are views into Activations
/// (or the KV cache), so "returning" costs nothing and the buffers are
/// allocated once per request.
class Qwen3 {
 public:
  /// max_pos is the number of positions this request may use — prompt length
  /// plus however many tokens it may still generate. It sizes the KV cache,
  /// so forward must never be called with pos >= max_pos.
  Qwen3(const ModelWeights& w, size_t max_pos)
      : w_(w),
        c_(w.cfg),
        head_dim_(c_.head_dim),
        q_dim_(size_t(c_.n_heads) * c_.head_dim),
        kv_dim_(size_t(c_.n_kv_heads) * c_.head_dim),
        heads_per_kv_(c_.n_heads / c_.n_kv_heads),  // GQA group size
        attn_scale_(1.0f / std::sqrt(float(c_.head_dim))),
        max_pos_(max_pos),
        act_(c_, max_pos),
        kv_(c_, max_pos) {}

  /// Runs one full forward pass for token at position pos and returns the
  /// logits (a view into this object's buffers, valid until the next call).
  /// Side effect: this position's K/V are filled in the KVCache.
  /// Precondition: pos < max_pos, and slots 0..pos-1 were filled by earlier
  /// calls.
  ///
  /// During prefill, only the last position needs logits.
  /// If !want_logits, skip lm_head and return an empty span.
  ///
  /// Mirrors Qwen3Model.forward + Qwen3DecoderLayer.forward, one token at a
  /// time (no batch or sequence dimension).
  std::span<const float> forward(Token token, size_t pos, bool want_logits) {
    std::span<float> x = embed(token);                                // [dim]  inputs_embeds
    for (size_t l = 0; l < c_.n_layers; ++l) {
      const LayerWeights& lw = w_.layers[l];
      std::span<const float> h;
      h = attention(l, rms_norm(x, lw.input_norm), pos);              // [dim]  self_attn(input_layernorm(x))
      add_in_place(x, h);                                             //        residual
      h = mlp(l, rms_norm(x, lw.post_attn_norm));                     // [dim]  mlp(post_attention_layernorm(x))
      add_in_place(x, h);                                             //        residual
    }
    if (!want_logits) return {};
    return lm_head(rms_norm(x, w_.final_norm));                       // [vocab_size]
  }

 private:
  /// Loads the token's embedding row into x and returns it. embed is
  /// [vocab_size, dim], row-major.
  ///   [dim] = [vocab_size × dim][token]
  std::span<float> embed(Token token) {
    for (size_t i = 0; i < c_.dim; ++i)
      act_.x[i] = bf16_to_f32(w_.embed[size_t(token) * c_.dim + i]);
    return act_.x;
  }

  /// x_norm = RMSNorm(x) * w. Every projection group (attention, mlp,
  /// lm_head) reads its input from this one buffer.
  ///   [dim] = norm([dim]) * [dim]
  std::span<const float> rms_norm(std::span<const float> x,
                                  std::span<const uint16_t> w) {
    nanoinfer::rms_norm(act_.x_norm, x, w, c_.rms_norm_eps);
    return act_.x_norm;
  }

  /// x += h, the residual connection.
  ///   [dim] += [dim]
  void add_in_place(std::span<float> x, std::span<const float> h) {
    for (size_t i = 0; i < x.size(); ++i) x[i] += h[i];
  }

  // ---- attention block -----------------------------------------------------

  /// One attention block at position pos. Mirrors Qwen3Attention.forward:
  ///   [dim] = attention([dim]), the block is shape-preserving
  ///
  ///   q = q_norm(q_proj(x));  k = k_norm(k_proj(x));  v = v_proj(x)
  ///   q, k = apply_rotary_pos_emb(q, k, pos)
  ///   k, v = past_key_values.update(k, v)        <- k_proj/v_proj write the cache directly
  ///   attn_out = eager_attention_forward(q, k, v)
  ///   return o_proj(attn_out)
  ///
  /// Returns the [dim] o_proj output; the caller adds it into x.
  /// Side effect: writes this position's K/V into the cache.
  std::span<const float> attention(size_t layer, std::span<const float> x_norm,
                                   size_t pos) {
    const LayerWeights& lw = w_.layers[layer];
    std::span<float> q, k, v;
    {
      NANOINFER_PROFILE_SCOPE("qkv_proj");
      q = q_proj(lw, x_norm);             // [n_heads * head_dim]
      k = k_proj(lw, x_norm, layer, pos); // [n_kv_heads * head_dim], lives in the KV cache
      v = v_proj(lw, x_norm, layer, pos); // [n_kv_heads * head_dim], lives in the KV cache
    }
    {
      NANOINFER_PROFILE_SCOPE("qk_norm_rope");
      qk_norm(q, lw.q_norm);
      qk_norm(k, lw.k_norm);
      rope(q, pos);
      rope(k, pos);
    }
    std::span<const float> attn_out;
    {
      NANOINFER_PROFILE_SCOPE("attention");
      attn_out = gqa_attention(layer, pos);  // [n_heads * head_dim]
    }
    NANOINFER_PROFILE_SCOPE("o_proj");
    return o_proj(lw, attn_out);  // [dim]
  }

  /// q = Wq · x_norm, all Q heads side by side.
  ///   [n_heads*head_dim] = [n_heads*head_dim × dim] @ [dim]
  std::span<float> q_proj(const LayerWeights& lw, std::span<const float> x_norm) {
    matvec(act_.q, lw.q, x_norm, q_dim_, c_.dim);
    return act_.q;
  }

  /// k = Wk · x_norm for all KV heads.
  ///   [n_kv_heads*head_dim] = [n_kv_heads*head_dim × dim] @ [dim]
  std::span<float> k_proj(const LayerWeights& lw, std::span<const float> x_norm,
                          size_t layer, size_t pos) {
    const std::span<float> k = kv_.k_row(layer, pos);
    matvec(k, lw.k, x_norm, kv_dim_, c_.dim);
    return k;
  }

  /// v = Wv · x_norm for all KV heads, written into the cache like k_proj.
  ///   [n_kv_heads*head_dim] = [n_kv_heads*head_dim × dim] @ [dim]
  std::span<float> v_proj(const LayerWeights& lw, std::span<const float> x_norm,
                          size_t layer, size_t pos) {
    const std::span<float> v = kv_.v_row(layer, pos);
    matvec(v, lw.v, x_norm, kv_dim_, c_.dim);
    return v;
  }

  /// QK-Norm, in place, per head:
  ///   [head_dim] = norm([head_dim]) * [head_dim]
  /// This is the main structural difference between Qwen3 and llama2. One
  /// RMSNorm per head over its head_dim elements; the weight has only
  /// head_dim elements and is shared by all heads. The order is fixed: after
  /// the QKV projections, before RoPE.
  void qk_norm(std::span<float> heads, std::span<const uint16_t> w) {
    for (size_t off = 0; off < heads.size(); off += head_dim_) {
      const std::span<float> head = heads.subspan(off, head_dim_);
      nanoinfer::rms_norm(head, head, w, c_.rms_norm_eps);
    }
  }

  /// RoPE, in place, on every head in the span (apply_rotary_pos_emb).
  ///   [head_dim] = rotate([head_dim], pos), per head
  void rope(std::span<float> heads, size_t pos) {
    for (size_t off = 0; off < heads.size(); off += head_dim_)
      rope_in_place(heads.subspan(off, head_dim_), pos, c_.rope_theta);
  }

  /// Attention over all heads (eager_attention_forward):
  ///   [n_heads*head_dim] = the n_heads per-head [head_dim] side by side
  /// Each Q head reads its group's cached K/V and writes its own head_dim
  /// segment of the result, so the loop body is independent across heads.
  /// Returns [n_heads * head_dim], o_proj's input.
  std::span<const float> gqa_attention(size_t layer, size_t pos) {
    // TODO 2: the heads are independent, so this loop is the second place.
    for (size_t h = 0; h < c_.n_heads; ++h) attend_head(layer, pos, h);
    return act_.attn_out;
  }

  /// Attention for one Q head. Full attention — each position sees 0..pos
  ///   scores [pos+1]   = K [pos+1 × head_dim] @ q [head_dim], then softmax
  ///   out    [head_dim] = V [pos+1 × head_dim]ᵀ @ scores [pos+1]
  ///
  /// GQA: every heads_per_kv Q heads share one KV head. A head reads only
  /// shared inputs and writes only its own score buffer and its own segment
  /// of attn_out, so heads are independent by construction.
  void attend_head(size_t layer, size_t pos, size_t head) {
    const size_t kv_head = head / heads_per_kv_;
    const std::span<float> scores = qk_scores(layer, pos, head, kv_head);  // [pos + 1]  q @ kᵀ * scale
    softmax_in_place(scores);                                            //            softmax
    weighted_sum_v(layer, pos, kv_head, scores, attn_out_head(head));    // [head_dim] scores @ v
  }

  /// scores[t] = q_head · k[t] * scale for t in 0..pos.
  ///   [pos+1] = [pos+1 × head_dim] @ [head_dim]
  /// Scalar on purpose: the reference vectorizes matvec only. TODO
  /// (optional): vectorize. llm.c's CPU implementation makes the same
  /// tradeoff.
  std::span<float> qk_scores(size_t layer, size_t pos, size_t head,
                             size_t kv_head) {
    const std::span<const float> q = q_head(head);
    const std::span<float> att = scores(head).subspan(0, pos + 1);
    for (size_t t = 0; t <= pos; ++t) {
      const std::span<const float> k = kv_.k(layer, t, kv_head);
      float dot = 0.0f;
      for (size_t i = 0; i < head_dim_; ++i) dot += q[i] * k[i];
      att[t] = dot * attn_scale_;
    }
    return att;
  }

  /// out = Σ_t scores[t] · v[t] over t in 0..pos.
  ///   [head_dim] = [pos+1 × head_dim]ᵀ @ [pos+1]
  /// Scalar like qk_scores.
  void weighted_sum_v(size_t layer, size_t pos, size_t kv_head,
                      std::span<const float> scores, std::span<float> out) {
    std::fill(out.begin(), out.end(), 0.0f);
    for (size_t t = 0; t <= pos; ++t) {
      const std::span<const float> v = kv_.v(layer, t, kv_head);
      const float weight = scores[t];
      for (size_t i = 0; i < head_dim_; ++i) out[i] += weight * v[i];
    }
  }

  /// o_proj projects down:
  ///   [dim] = [dim × n_heads*head_dim] @ [n_heads*head_dim]
  /// The weight is 1024×2048 on Qwen3-0.6B. Implementations that infer
  /// head_dim as dim/n_heads silently compute the wrong result here.
  std::span<const float> o_proj(const LayerWeights& lw,
                                std::span<const float> attn_out) {
    matvec(act_.proj_out, lw.o, attn_out, c_.dim, q_dim_);
    return act_.proj_out;
  }

  // ---- MLP block ----------------------------------------------------------

  /// One MLP block. Mirrors Qwen3MLP.forward:
  ///   down_proj(act_fn(gate_proj(x)) * up_proj(x))
  ///   [dim] = [dim × hidden_dim] @ ([hidden_dim] * [hidden_dim])
  /// Returns the [dim] down_proj output; the caller adds it into x.
  std::span<const float> mlp(size_t layer, std::span<const float> x_norm) {
    const LayerWeights& lw = w_.layers[layer];
    NANOINFER_PROFILE_SCOPE("mlp");
    const std::span<float> gate = gate_proj(lw, x_norm);  // [hidden_dim]
    const std::span<float> up = up_proj(lw, x_norm);      // [hidden_dim]
    swiglu_in_place(gate, up);                            // gate = silu(gate) * up
    return down_proj(lw, gate);                           // [dim]
  }

  /// gate = Wgate · x_norm.
  ///   [hidden_dim] = [hidden_dim × dim] @ [dim]
  std::span<float> gate_proj(const LayerWeights& lw, std::span<const float> x_norm) {
    matvec(act_.gate, lw.gate, x_norm, c_.hidden_dim, c_.dim);
    return act_.gate;
  }

  /// up = Wup · x_norm.
  ///   [hidden_dim] = [hidden_dim × dim] @ [dim]
  std::span<float> up_proj(const LayerWeights& lw, std::span<const float> x_norm) {
    matvec(act_.up, lw.up, x_norm, c_.hidden_dim, c_.dim);
    return act_.up;
  }

  /// gate[i] = silu(gate[i]) * up[i] (SwiGLU), overwriting gate.
  ///   [hidden_dim] = silu([hidden_dim]) * [hidden_dim]
  void swiglu_in_place(std::span<float> gate, std::span<const float> up) {
    for (size_t i = 0; i < gate.size(); ++i) gate[i] = silu(gate[i]) * up[i];
  }

  /// down = Wdown · hidden.
  ///   [dim] = [dim × hidden_dim] @ [hidden_dim]
  std::span<const float> down_proj(const LayerWeights& lw,
                                   std::span<const float> hidden) {
    matvec(act_.proj_out, lw.down, hidden, c_.dim, c_.hidden_dim);
    return act_.proj_out;
  }

  // ---- output ---------------------------------------------------------------

  /// The output projection: one score per vocabulary entry. Takes the
  /// final-normed x (the caller applies final_norm, as HF's Qwen3Model does).
  ///   [vocab_size] = [vocab_size × dim] @ [dim]
  std::span<const float> lm_head(std::span<const float> x_norm) {
    NANOINFER_PROFILE_SCOPE("lm_head");
    matvec(act_.logits, w_.lm_head, x_norm, c_.vocab_size, c_.dim);
    return act_.logits;
  }

  /// Head-sized views into the per-head buffers:
  ///   [head_dim] = q [n_heads*head_dim] and attn_out [n_heads*head_dim],
  ///   sliced at head
  std::span<float> q_head(size_t head) {
    return {act_.q.data() + head * head_dim_, head_dim_};
  }
  std::span<float> attn_out_head(size_t head) {
    return {act_.attn_out.data() + head * head_dim_, head_dim_};
  }
  /// Head's score buffer: one slot per position this request may use.
  ///   [max_pos] = att [n_heads*max_pos], sliced at head
  std::span<float> scores(size_t head) {
    return {act_.att.data() + head * max_pos_, max_pos_};
  }

  const ModelWeights& w_;
  const ModelConfig& c_;
  // Derived once here rather than recomputed in every block.
  const size_t head_dim_, q_dim_, kv_dim_, heads_per_kv_;
  const float attn_scale_;
  const size_t max_pos_;
  Activations act_;
  KVCache kv_;
};

/// Greedy sampling: the token with the highest score; ties go to the lowest
/// index (matching torch.argmax).
Token argmax_token(std::span<const float> logits) {
  size_t best = 0;
  for (size_t i = 1; i < logits.size(); ++i)
    if (logits[i] > logits[best]) best = i;
  return Token(best);
}

bool is_stop_token(const ModelConfig& c, Token t) {
  return std::find(c.eos_ids.begin(), c.eos_ids.end(), t) != c.eos_ids.end();
}

/// The reference implementation: correctness and readability
/// first, with fast kernels and naive scheduling (see the file header).
class ReferenceEngine final : public Engine {
 public:
  /// EngineConfig is ignored in full: n_threads because this engine is
  /// single-threaded by design, kv_budget_bytes because it keeps no cache
  /// between requests and so can never exceed a budget.
  ReferenceEngine(ModelWeights weights, EngineConfig /*cfg*/)
      : w_(std::move(weights)) {}

  Result<void> generate(SessionId /*session*/, std::span<const Token> prompt,
                        GenOptions opts, TokenSink& sink) override {
    const ModelConfig& c = w_.cfg;
    if (!opts.greedy) return std::unexpected(InferError::Unsupported);
    if (prompt.empty()) return std::unexpected(InferError::InvalidArgument);
    if (prompt.size() >= c.max_seq_len)
      return std::unexpected(InferError::InvalidArgument);
    for (const Token t : prompt)
      if (t >= c.vocab_size) return std::unexpected(InferError::InvalidArgument);

    // A single mutex serializes all requests: it satisfies the contract's
    // requirement that different sessions may call concurrently, but yields
    // no parallelism. TODO (optional): request-level scheduling.
    const std::lock_guard<std::mutex> lock(mu_);

    // max_tokens is a caller-supplied size_t with no upper bound; adding it
    // to prompt.size() directly can wrap around, making max_pos smaller than
    // prompt.size() so prefill writes the cache out of bounds. Saturate
    // instead: clamp the number of tokens to generate to the remaining room,
    // then add.
    const size_t room = size_t(c.max_seq_len) - prompt.size();
    const size_t max_pos = prompt.size() + std::min(opts.max_tokens, room);
    Qwen3 model(w_, max_pos);

    // prefill: each token goes through the same GEMV path as decode;
    // no batching.
    size_t pos = 0;
    std::span<const float> logits;
    {
      NANOINFER_PROFILE_SCOPE("phase.prefill");
      for (; pos < prompt.size(); ++pos)
        logits = model.forward(prompt[pos], pos,
                               pos + 1 == prompt.size());  // only the last position needs logits
    }

    NANOINFER_PROFILE_SCOPE("phase.decode");
    for (size_t n = 0; n < opts.max_tokens; ++n) {
      // pos is the position the next generated token would occupy; once it
      // reaches max_pos there is no valid slot left. This check must come
      // before the token is selected and emitted: placed after the emit, it
      // would only block the next forward call, after one token with no
      // valid position has already been emitted.
      if (pos >= max_pos) break;  // hit max_seq_len; treat as budget exhausted
      const Token next = argmax_token(logits);
      if (is_stop_token(c, next)) break;
      if (!sink.on_token(next)) break;
      if (n + 1 == opts.max_tokens) break;  // no forward needed after the last token
      logits = model.forward(next, pos, true);
      ++pos;
    }
    return {};
  }

 private:
  ModelWeights w_;
  std::mutex mu_;
};

}  // namespace

std::unique_ptr<Engine> make_engine(ModelWeights weights, EngineConfig cfg) {
  return std::make_unique<ReferenceEngine>(std::move(weights), cfg);
}

}  // namespace nanoinfer
