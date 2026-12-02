// Tests load_agent_trace, the parser for the conversation the agent bench
// scenario replays (bench/traces/agent8.json).
//
// Run the binary directly and it also prints what that trace looks like, one
// line per turn -- the same numbers appear on a failure, so a broken trace
// shows what was actually read:
//
//   ./build/nanoinfer/test_provided_bench_trace
#include <gtest/gtest.h>

#include <cstdio>
#include <fstream>
#include <string>

#include "../bench/agent_trace.h"
#include "nanoinfer/tokenizer.h"

using nanoinfer::Tokenizer;
using nanoinfer::bench::AgentTrace;
using nanoinfer::bench::load_agent_trace;

namespace {

}  // namespace

// The recorded trace, as bench reads it: 8 turns, each turn ending two
// messages later (assistant + tool), history growing monotonically.
TEST(LoadAgentTrace, ReadsTheRecordedTrace) {
  const nanoinfer::Result<AgentTrace> trace = load_agent_trace(NANOINFER_BENCH_TRACE);
  ASSERT_TRUE(trace.has_value()) << "cannot read " << NANOINFER_BENCH_TRACE;

  EXPECT_EQ(trace->turn_ends.size(), 8u);
  EXPECT_EQ(trace->contents.size(), 16u);

  const nanoinfer::Result<Tokenizer> tok = Tokenizer::make_tiny();
  ASSERT_TRUE(tok.has_value()) << "nanoinfer/data/tiny-tokenizer.bin should ship with the repo";
  std::printf("turn  messages  bytes  tokens\n");
  std::string prev_text;
  size_t prev_tokens = 0;
  for (size_t turn = 0; turn < trace->turn_ends.size(); ++turn) {
    const std::string text = trace->text_upto(turn);
    const size_t tokens = tok->encode(text).size();
    std::printf("%4zu  %8zu  %5zu  %6zu\n", turn, trace->turn_ends[turn],
                text.size(), tokens);
    // Every turn resends the previous history plus new messages, which is what
    // makes the scenario's prefill-reuse accounting meaningful.
    EXPECT_TRUE(text.starts_with(prev_text))
        << "turn " << turn << " is not an extension of the previous turn";
    EXPECT_GT(tokens, prev_tokens);
    prev_text = text;
    prev_tokens = tokens;
  }
  std::printf("(bench truncates each turn to (turn+1)*growth tokens; growth "
              "comes from the model's max_seq_len, see run_agent)\n");
}

// A file that is not this schema is rejected rather than half-read: a partial
// trace would silently charge the agent scenario to a shorter conversation.
TEST(LoadAgentTrace, RejectsAFileWithoutTurnEnds) {
  const std::string path = testing::TempDir() + "no_turn_ends.json";
  std::ofstream(path) << R"({"messages": [{"content": "hi"}]})";

  EXPECT_FALSE(load_agent_trace(path).has_value());
  EXPECT_FALSE(load_agent_trace(testing::TempDir() + "does_not_exist.json").has_value());
}
