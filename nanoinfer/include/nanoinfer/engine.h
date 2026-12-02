#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>

#include "nanoinfer/model.h"
#include "nanoinfer/result.h"

namespace nanoinfer {

using SessionId = uint64_t;
using Token = uint32_t;

/// Sampling settings for one generate() call. Only greedy is supported.
struct GenOptions {
  size_t max_tokens = 512;
  bool greedy = true;      // false -> generate() returns Unsupported
  float temperature = 0.0f;
  uint64_t seed = 0;
};


/// n_threads: how many threads generate() may use. Prefer an explicit clause
/// on every parallel region: e.g., `#pragma omp parallel for num_threads(n_threads)`.
struct EngineConfig {
  size_t n_threads = 1;
  size_t kv_budget_bytes = 0;
};

/// Receives generated tokens one by one. Return false to stop generation.
/// Example:
///
///   class CollectSink : public TokenSink {
///    public:
///     bool on_token(Token t) override { tokens.push_back(t); return true; }
///     std::vector<Token> tokens;
///   };
class TokenSink {
 public:
  virtual ~TokenSink() = default;
  virtual bool on_token(Token t) = 0;
};


/// Generates tokens from a prompt. Must match Hugging Face's Qwen3 token for
/// token.
class Engine {
 public:
  virtual ~Engine() = default;

  /// Continues prompt, handing each new token to sink. Stops (with ok) at an
  /// eos id, at max_tokens, at max_seq_len, or when on_token returns false;
  /// the eos token itself is not handed over. Ties go to the smallest token id.
  ///
  /// prompt is the whole conversation so far. session is only a hint that
  /// calls may share a prefix; it must not change the output.
  ///
  /// Errors (no token handed over): Unsupported if !opts.greedy;
  /// InvalidArgument if prompt is empty, has an id >= vocab_size, or is
  /// already max_seq_len long.
  virtual Result<void> generate(SessionId session,
                                std::span<const Token> prompt,
                                GenOptions opts,
                                TokenSink& sink) = 0;
};

/// Builds an engine. ModelWeights is cheap to copy (spans over shared
/// storage); the engine keeps the weights alive.
std::unique_ptr<Engine> make_engine(ModelWeights weights, EngineConfig cfg);

}  // namespace nanoinfer
