// Runs one scenario and prints each session's token stream to stdout in a
// fixed order. Built for reference, student, and solution engines; ctest diffs
// each tested engine's output against reference.
//
// The output format is what the diff compares, so changing it changes the test:
//   # scenario=<name> model=tiny:<seed>
//   session=<id> call=<index> status=<ok|invalid_argument|unsupported> tokens=<space separated>
//
// Every case runs the tiny model, and each one's minimum top1/top2 gap was checked
// offline to be >= 0.01 (tools/pick_seed.py) -- so the check can be plain
// token-for-token equality.
//
// The engine gets n_threads=4, the same count grading uses (bench --threads
// 4). The diff checks statuses and tokens at that count, not floating-point
// bit identity. GenerateIsThreadCountInvariant separately compares tokens
// across several thread counts.
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "nanoinfer/engine.h"
#include "nanoinfer/model.h"

namespace {

using namespace nanoinfer;

constexpr uint64_t kTinySeed = 20260832;

/// Collects the tokens generate hands over into a vector; never asks to stop.
class CollectSink final : public TokenSink {
 public:
  bool on_token(Token t) override {
    tokens.push_back(t);
    return true;
  }
  std::vector<Token> tokens;
};

/// Result of one generate call: exactly enough for one output line.
struct CallResult {
  SessionId session = 0;
  size_t call = 0;
  std::string status;
  std::vector<Token> tokens;
};

/// Maps a Result<void> to the status field of the output.
std::string status_text(const Result<void>& r) {
  if (r.has_value()) return "ok";
  switch (r.error()) {
    case InferError::InvalidArgument:
      return "invalid_argument";
    case InferError::Unsupported:
      return "unsupported";
    default:
      return "error";
  }
}

/// Runs generate once and packs the outcome into a CallResult.
/// prompt is passed in full every time -- that is the engine.h contract
/// (session is only a hint that calls may share a prefix).
CallResult run_call(Engine& engine, SessionId session, size_t call,
                    std::span<const Token> prompt, size_t max_tokens) {
  CollectSink sink;
  GenOptions opts;
  opts.max_tokens = max_tokens;
  const Result<void> r = engine.generate(session, prompt, opts, sink);
  return {session, call, status_text(r), std::move(sink.tokens)};
}

/// Prints one line in the contract format.
void print_call(const CallResult& r) {
  std::printf("session=%llu call=%zu status=%s tokens=",
              static_cast<unsigned long long>(r.session), r.call,
              r.status.c_str());
  for (size_t i = 0; i < r.tokens.size(); ++i)
    std::printf("%s%u", i == 0 ? "" : " ", r.tokens[i]);
  std::printf("\n");
}

/// Builds an engine on the tiny weights. Each scenario builds its own; no
/// state is shared. No --threads flag: that knob belongs to bench; here the
/// count is part of the contract.
std::unique_ptr<Engine> make_tiny_engine() {
  EngineConfig cfg;
  cfg.n_threads = 4;
  return make_engine(make_tiny_weights(kTinySeed), cfg);
}

/// Builds a long prompt: i % 2047 avoids tiny's eos (2047) and stays below
/// vocab_size (2048).
std::vector<Token> long_prompt(size_t len) {
  std::vector<Token> p(len);
  for (size_t i = 0; i < len; ++i) p[i] = Token(i % 2047);
  return p;
}

// ---- The four scenarios. Each returns CallResults in a fixed order.

/// SingleTurn: one session, one call. Catches a plain wrong forward pass.
std::vector<CallResult> scenario_single_turn() {
  auto engine = make_tiny_engine();
  const std::vector<Token> prompt{500, 1, 999, 2};
  return {run_call(*engine, 1, 0, prompt, 16)};
}

/// LongSequence: long sequences and the max_seq_len boundary. Catches
/// out-of-bounds and misaligned writes across block/window boundaries.
///
/// The three calls are deliberate: a 1024-token prompt crosses every common
/// block boundary; a 4093-token prompt leaves exactly 3 positions, so
/// max_tokens=8 must generate exactly 3; a 4096-token prompt has no room for
/// a new token and must return invalid_argument with no token handed over.
std::vector<CallResult> scenario_long_sequence() {
  auto engine = make_tiny_engine();
  std::vector<CallResult> out;
  out.push_back(run_call(*engine, 1, 0, long_prompt(1024), 16));
  out.push_back(run_call(*engine, 1, 1, long_prompt(4093), 8));
  out.push_back(run_call(*engine, 1, 2, long_prompt(4096), 8));
  return out;
}

/// MultiTurn: three consecutive calls on one session id, the prompt growing
/// each turn (previous prompt + previous output + new "user tokens"). Catches
/// cross-request prefix reuse attaching old KV at the wrong position -- a
/// quiet failure: no crash, no error, just different output.
std::vector<CallResult> scenario_multi_turn() {
  auto engine = make_tiny_engine();
  const std::vector<std::vector<Token>> appends{{123, 456}, {789}};
  std::vector<Token> prompt{500, 1, 999, 2};
  std::vector<CallResult> out;
  for (size_t turn = 0; turn <= appends.size(); ++turn) {
    out.push_back(run_call(*engine, 1, turn, prompt, 8));
    if (turn < appends.size()) {
      const std::vector<Token>& gen = out.back().tokens;
      prompt.insert(prompt.end(), gen.begin(), gen.end());
      prompt.insert(prompt.end(), appends[turn].begin(), appends[turn].end());
    }
  }
  return out;
}

/// InterleavedSessions: two sessions called A,B,A,B. Catches cross-session
/// leaks -- A's KV read by B or vice versa. Output is ordered "A's two calls,
/// then B's two", independent of call order, so it does not depend on the
/// engine's internal scheduling.
std::vector<CallResult> scenario_interleaved_sessions() {
  auto engine = make_tiny_engine();
  std::vector<Token> a{7};
  std::vector<Token> b{1234};
  std::vector<CallResult> out_a, out_b;

  out_a.push_back(run_call(*engine, 1, 0, a, 8));
  out_b.push_back(run_call(*engine, 2, 0, b, 8));

  a.insert(a.end(), out_a[0].tokens.begin(), out_a[0].tokens.end());
  a.push_back(600);
  b.insert(b.end(), out_b[0].tokens.begin(), out_b[0].tokens.end());
  b.push_back(654);

  out_a.push_back(run_call(*engine, 1, 1, a, 8));
  out_b.push_back(run_call(*engine, 2, 1, b, 8));

  out_a.insert(out_a.end(), out_b.begin(), out_b.end());
  return out_a;
}

struct Scenario {
  std::string_view name;
  std::vector<CallResult> (*run)();
};

constexpr std::string_view kUsage =
    "usage: scenario_runner --scenario "
    "<SingleTurn|LongSequence|MultiTurn|InterleavedSessions>\n";

}  // namespace

int main(int argc, char** argv) {
  const Scenario scenarios[] = {
      {"SingleTurn", scenario_single_turn},
      {"LongSequence", scenario_long_sequence},
      {"MultiTurn", scenario_multi_turn},
      {"InterleavedSessions", scenario_interleaved_sessions},
  };

  if (argc != 3 || std::strcmp(argv[1], "--scenario") != 0) {
    std::fputs(kUsage.data(), stderr);
    return 2;
  }
  const auto* it =
      std::find_if(std::begin(scenarios), std::end(scenarios),
                   [&](const Scenario& s) { return s.name == argv[2]; });
  if (it == std::end(scenarios)) {
    std::fprintf(stderr, "unknown scenario: %s\n", argv[2]);
    std::fputs(kUsage.data(), stderr);
    return 2;
  }

  std::printf("# scenario=%s model=tiny:%llu\n", argv[2],
              static_cast<unsigned long long>(kTinySeed));
  for (const CallResult& r : it->run()) print_call(r);
  return 0;
}
