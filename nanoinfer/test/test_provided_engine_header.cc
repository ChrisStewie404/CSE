// Self-containment check for engine.h: including only the contract header is
// enough to write a complete Engine and hand it to a caller. student/engine.cc
// is in the same position; anything the contract lacks
// fails to compile here first.
#include <gtest/gtest.h>

#include <memory>
#include <vector>

#include "nanoinfer/engine.h"

using namespace nanoinfer;

namespace {

/// An Engine that computes nothing; proves the contract suffices to implement one.
class NullEngine final : public Engine {
 public:
  Result<void> generate(SessionId, std::span<const Token>, GenOptions,
                        TokenSink& sink) override {
    sink.on_token(Token{7});
    return {};
  }
};

class FirstTokenSink : public TokenSink {
 public:
  bool on_token(Token t) override {
    seen.push_back(t);
    return false;
  }
  std::vector<Token> seen;
};

}  // namespace

// engine.h: the contract header alone suffices to implement Engine, build
// GenOptions/EngineConfig, and call generate.
TEST(Provided, EngineHeaderIsSelfContained) {
  std::unique_ptr<Engine> e = std::make_unique<NullEngine>();
  FirstTokenSink sink;
  const std::vector<Token> prompt{1, 2, 3};
  EXPECT_TRUE(e->generate(SessionId{42}, prompt, GenOptions{}, sink).has_value());
  ASSERT_EQ(sink.seen.size(), 1u);
  EXPECT_EQ(sink.seen[0], Token{7});

  const EngineConfig cfg{};
  EXPECT_EQ(cfg.n_threads, 1u);
  EXPECT_EQ(cfg.kv_budget_bytes, 0u);
}
