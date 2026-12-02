// Engine checks: the greedy token stream must match the oracle
// (test/data/engine_oracle.txt) token for token. The expected answers there
// were produced by Hugging Face's official Qwen3 implementation -- the
// `transformers` Python library -- via tools/make_engine_oracle.py. Every
// step in the oracle has a top1-top2 logit gap >= 0.01, so a float accumulation-
// order difference (typically ~1e-5) can hardly flip a token.

#include <gtest/gtest.h>

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

#include "nanoinfer/engine.h"
#include "nanoinfer/model.h"

using namespace nanoinfer;

namespace {

std::filesystem::path data_dir() { return std::filesystem::path(NANOINFER_TEST_DATA_DIR); }

/// One line of engine_oracle.txt: model id + prompt + expected tokens.
struct OracleCase {
  std::string model;
  std::vector<Token> prompt;
  std::vector<Token> expected;
};

/// Splits space-separated decimal integers into a token list.
std::vector<Token> parse_ids(const std::string& field) {
  std::vector<Token> out;
  std::istringstream in(field);
  uint32_t v;
  while (in >> v) out.push_back(v);
  return out;
}

/// Reads engine_oracle.txt. Skips blank lines and # comments; each line is
/// TAB-split into <model> <prompt> <expected> <gap>; the fourth column is
/// evidence for humans and is not parsed.
std::vector<OracleCase> load_oracle_cases() {
  std::ifstream in(data_dir() / "engine_oracle.txt");
  EXPECT_TRUE(in.is_open()) << "missing test/data/engine_oracle.txt";
  std::vector<OracleCase> cases;
  std::string line;
  while (std::getline(in, line)) {
    if (line.empty() || line[0] == '#') continue;
    const size_t t1 = line.find('\t');
    const size_t t2 = line.find('\t', t1 + 1);
    const size_t t3 = line.find('\t', t2 + 1);
    // ASSERT_* only works in void functions; record with ADD_FAILURE and skip.
    if (t2 == std::string::npos) {
      ADD_FAILURE() << "malformed line: " << line;
      continue;
    }
    cases.push_back({line.substr(0, t1),
                     parse_ids(line.substr(t1 + 1, t2 - t1 - 1)),
                     parse_ids(line.substr(t2 + 1, t3 - t2 - 1))});
  }
  return cases;
}

/// Turns the oracle's first column into weights. "tiny:<seed>" is generated
/// on the spot; anything else is a .bin file name under test/data, and a
/// missing file returns nullopt (the row is skipped, not failed).
std::optional<ModelWeights> weights_for(const std::string& model) {
  if (model.starts_with("tiny:"))
    return make_tiny_weights(std::stoull(model.substr(5)));
  const std::filesystem::path p = data_dir() / model;
  if (!std::filesystem::exists(p)) return std::nullopt;
  Result<ModelWeights> w = load_model(p.string());
  EXPECT_TRUE(w.has_value()) << "load failed: " << p.string();
  if (!w) return std::nullopt;
  return std::move(*w);
}

/// Collects tokens into a vector; returns false once limit is reached, to test
/// the sink asking for an early stop.
class CollectSink : public TokenSink {
 public:
  explicit CollectSink(size_t limit = SIZE_MAX) : limit_(limit) {}
  bool on_token(Token t) override {
    tokens.push_back(t);
    return tokens.size() < limit_;
  }
  std::vector<Token> tokens;

 private:
  size_t limit_;
};

}  // namespace

// Engine::generate: the greedy token stream matches the oracle token for
// token. tiny rows always run; real-model rows SKIP, not FAIL, when the .bin
// is missing: a checkout without the exported model must still pass.
TEST(Provided, GenerateMatchesOracle) {
  const std::vector<OracleCase> cases = load_oracle_cases();
  ASSERT_GE(cases.size(), 3u) << "oracle has fewer than 3 rows";
  int ran = 0;
  for (const OracleCase& c : cases) {
    std::optional<ModelWeights> w = weights_for(c.model);
    if (!w) continue;  // real model not exported
    std::unique_ptr<Engine> engine = make_engine(*std::move(w), EngineConfig{});
    GenOptions opts;
    opts.max_tokens = c.expected.size();
    CollectSink sink;
    const Result<void> r = engine->generate(1, c.prompt, opts, sink);
    ASSERT_TRUE(r.has_value()) << c.model;
    EXPECT_EQ(sink.tokens, c.expected) << c.model << " prompt[0]=" << c.prompt[0];
    ++ran;
  }
  EXPECT_GE(ran, 3) << "no row ran";
}

// Engine::generate: SessionId takes no part in the computation -- a brand-new
// id must give identical output.
TEST(Provided, GenerateIgnoresSessionId) {
  std::unique_ptr<Engine> engine =
      make_engine(make_tiny_weights(20260832), EngineConfig{});
  const std::vector<Token> prompt{3, 17, 99, 4};
  GenOptions opts;
  opts.max_tokens = 8;

  CollectSink a, b;
  ASSERT_TRUE(engine->generate(1, prompt, opts, a).has_value());
  ASSERT_TRUE(engine->generate(999999, prompt, opts, b).has_value());
  EXPECT_EQ(a.tokens, b.tokens);
  EXPECT_EQ(a.tokens.size(), 8u);
}

// Engine::generate: changing EngineConfig::n_threads must not change a single
// token for this prompt. Equal tokens do not imply bit-identical floating-point
// results: rounding differences may leave the greedy argmax unchanged.
TEST(Provided, GenerateIsThreadCountInvariant) {
  const std::vector<Token> prompt{3, 17, 99, 4};
  GenOptions opts;
  opts.max_tokens = 32;

  std::vector<Token> baseline;
  for (const size_t n_threads : {size_t(1), size_t(2), size_t(4), size_t(10)}) {
    EngineConfig cfg;
    cfg.n_threads = n_threads;
    std::unique_ptr<Engine> engine = make_engine(make_tiny_weights(20260832), cfg);
    CollectSink sink;
    ASSERT_TRUE(engine->generate(1, prompt, opts, sink).has_value()) << n_threads;
    if (baseline.empty()) {
      baseline = sink.tokens;
      ASSERT_EQ(baseline.size(), 32u);
    } else {
      EXPECT_EQ(sink.tokens, baseline) << "n_threads=" << n_threads << " changed the output";
    }
  }
}

// Engine::generate: a sink returning false stops the engine's generation loop
// right there, and generate still returns ok.
TEST(Provided, GenerateStopsWhenSinkRefuses) {
  std::unique_ptr<Engine> engine =
      make_engine(make_tiny_weights(20260832), EngineConfig{});
  const std::vector<Token> prompt{3, 17, 99, 4};
  GenOptions opts;
  opts.max_tokens = 32;
  CollectSink sink(3);
  EXPECT_TRUE(engine->generate(1, prompt, opts, sink).has_value());
  EXPECT_EQ(sink.tokens.size(), 3u);
}

// Engine::generate: hitting max_seq_len mid-generation is treated like
// max_tokens running out -- stop, and generate still returns ok.
TEST(Provided, GenerateStopsAtMaxSeqLen) {
  ModelWeights w = make_tiny_weights(20260832);
  w.cfg.max_seq_len = 12;  // only 12 positions
  const std::vector<Token> prompt{3, 17, 99, 4, 5, 6, 7, 8, 9, 10};  // uses 10
  GenOptions opts;
  opts.max_tokens = 8;  // wants 8, but only 2 positions remain

  CollectSink sink;
  EXPECT_TRUE(make_engine(w, EngineConfig{})->generate(1, prompt, opts, sink)
                  .has_value());
  EXPECT_EQ(sink.tokens.size(), 2u);
}

// Engine::generate: stops on an id in eos_ids, and the eos itself does not
// reach the sink. Random tiny weights almost never emit eos on their own, so
// it is done backwards: the first token they are bound to pick is declared
// eos, and a correct engine then hands over nothing.
TEST(Provided, GenerateStopsAtEosWithoutEmittingIt) {
  const std::vector<Token> prompt{3, 17, 99, 4};
  GenOptions opts;
  opts.max_tokens = 8;

  ModelWeights w = make_tiny_weights(20260832);
  CollectSink first;
  ASSERT_TRUE(make_engine(w, EngineConfig{})->generate(1, prompt, opts, first)
                  .has_value());
  ASSERT_FALSE(first.tokens.empty());

  w.cfg.eos_ids = {first.tokens[0]};
  CollectSink sink;
  EXPECT_TRUE(make_engine(w, EngineConfig{})->generate(1, prompt, opts, sink)
                  .has_value());
  EXPECT_TRUE(sink.tokens.empty());
}

// Engine::generate: invalid input returns InvalidArgument and no token
// reaches the sink.
TEST(Provided, GenerateRejectsInvalidInput) {
  std::unique_ptr<Engine> engine =
      make_engine(make_tiny_weights(20260832), EngineConfig{});
  GenOptions opts;
  opts.max_tokens = 4;

  // empty prompt is treated as invalid here
  CollectSink empty_sink;
  const std::vector<Token> empty;
  const Result<void> empty_r = engine->generate(1, empty, opts, empty_sink);
  ASSERT_FALSE(empty_r.has_value());
  EXPECT_EQ(empty_r.error(), InferError::InvalidArgument);
  EXPECT_TRUE(empty_sink.tokens.empty());

  CollectSink oor_sink;
  const std::vector<Token> out_of_range{3, 2048};  // vocab size mismatches: tiny vocab_size == 2048
  const Result<void> oor_r = engine->generate(1, out_of_range, opts, oor_sink);
  ASSERT_FALSE(oor_r.has_value());
  EXPECT_EQ(oor_r.error(), InferError::InvalidArgument);
  EXPECT_TRUE(oor_sink.tokens.empty());

  CollectSink long_sink;
  const std::vector<Token> too_long(tiny_config().max_seq_len, 3);
  const Result<void> long_r = engine->generate(1, too_long, opts, long_sink);
  ASSERT_FALSE(long_r.has_value());
  EXPECT_EQ(long_r.error(), InferError::InvalidArgument);
  EXPECT_TRUE(long_sink.tokens.empty());
}

// Engine::generate: this lab requires greedy only; sampling is explicitly
// Unsupported rather than silently falling back to greedy.
TEST(Provided, GenerateRejectsSampling) {
  std::unique_ptr<Engine> engine =
      make_engine(make_tiny_weights(20260832), EngineConfig{});
  GenOptions opts;
  opts.greedy = false;
  CollectSink sink;
  const std::vector<Token> prompt{3, 17};
  const Result<void> r = engine->generate(1, prompt, opts, sink);
  ASSERT_FALSE(r.has_value());
  EXPECT_EQ(r.error(), InferError::Unsupported);
}
