// ChatML rendering checks. These strings are exactly what the model sees;
// one wrong newline is a different distribution, so compare byte for byte.
#include <gtest/gtest.h>

#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "nanoinfer/chat_template.h"

using namespace nanoinfer;

namespace {

/// Returns the case named name from test/data/chat_template_oracle.txt.
/// Format (tools/make_chat_template_oracle.py): from `=== case <name>` to
/// `=== end`, the rendered text verbatim; the trailing newline is a separator,
/// not content.
std::string read_oracle_case(std::string_view name) {
  std::ifstream in(std::string(NANOINFER_TEST_DATA_DIR) +
                   "/chat_template_oracle.txt");
  if (!in) return "";
  const std::string header = "=== case " + std::string(name);
  std::string line, body;
  bool inside = false;
  while (std::getline(in, line)) {
    if (!inside) {
      inside = (line == header);
      continue;
    }
    if (line == "=== end") {
      // Drop the newline the generator puts between content and "=== end".
      if (!body.empty() && body.back() == '\n') body.pop_back();
      return body;
    }
    body += line;
    body += '\n';
  }
  return "";
}

}  // namespace

// render_chatml: simplest case, no tools -- system + user, with generation prompt.
TEST(Provided, RenderChatmlPlainConversation) {
  std::vector<ChatMessage> msgs = {{"system", "You are helpful."},
                                   {"user", "hi"}};
  EXPECT_EQ(render_chatml(msgs, /*tools_json=*/"", /*add_generation_prompt=*/true),
            "<|im_start|>system\nYou are helpful.<|im_end|>\n"
            "<|im_start|>user\nhi<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n");
}

// render_chatml: add_generation_prompt=false appends no assistant header --
// used when a recorded history serves as a prefix (bench's agent scenario).
TEST(Provided, RenderChatmlWithoutGenerationPrompt) {
  std::vector<ChatMessage> msgs = {{"user", "hi"}};
  EXPECT_EQ(render_chatml(msgs, "", false),
            "<|im_start|>user\nhi<|im_end|>\n");
}

// render_chatml: with tools it must emit a Hermes-style <tools> block inside
// the system segment -- without it nanoCoder's agent loop cannot run.
TEST(Provided, RenderChatmlEmbedsToolsInSystemBlock) {
  std::vector<ChatMessage> msgs = {{"user", "read foo.py"}};
  const std::string tools = R"([{"type":"function","function":{"name":"read_file"}}])";
  const std::string out = render_chatml(msgs, tools, true);
  EXPECT_NE(out.find("<|im_start|>system\n# Tools"), std::string::npos);
  EXPECT_NE(out.find("<tools>\n{\"type\":\"function\""), std::string::npos);
  EXPECT_NE(out.find("</tools>"), std::string::npos);
  EXPECT_NE(out.find("<tool_call>"), std::string::npos);  // call-format instructions
  EXPECT_EQ(out.rfind("<|im_start|>assistant\n<think>\n\n</think>\n\n"),
            out.size() - std::strlen("<|im_start|>assistant\n<think>\n\n</think>\n\n"));
}

// render_chatml: with both tools and a system message, the system content goes
// into the same synthesised system segment, before "# Tools". This is the
// common server path (agent clients send system prompt and tools together);
// cross-checked against HF apply_chat_template
// (make_tokenizer_oracle.py --check-chat-template).
TEST(Provided, RenderChatmlEmbedsToolsAfterSystemContent) {
  std::vector<ChatMessage> msgs = {{"system", "You are helpful."},
                                    {"user", "read foo.py"}};
  const std::string tools = R"([{"type":"function","function":{"name":"read_file"}}])";
  const std::string out = render_chatml(msgs, tools, true);
  EXPECT_NE(out.find("<|im_start|>system\nYou are helpful.\n\n# Tools"), std::string::npos);
  EXPECT_LT(out.find("You are helpful."), out.find("# Tools"));  // system content before tools
  EXPECT_NE(out.find("<tools>\n{\"type\":\"function\""), std::string::npos);
  EXPECT_NE(out.find("</tools>"), std::string::npos);
  EXPECT_NE(out.find("<tool_call>"), std::string::npos);  // call-format instructions
  EXPECT_EQ(out.rfind("<|im_start|>assistant\n<think>\n\n</think>\n\n"),
            out.size() - std::strlen("<|im_start|>assistant\n<think>\n\n</think>\n\n"));
}

// Rendering an assistant message with tool_calls must match HF byte for byte.
// The oracle is generated with transformers by tools/make_chat_template_oracle.py.
TEST(Provided, RenderChatmlMatchesOracleForAssistantToolCalls) {
  const std::string oracle = read_oracle_case("assistant_tool_calls");
  ASSERT_FALSE(oracle.empty()) << "oracle missing; run make_chat_template_oracle.py first";

  const std::string tools_json =
      R"([{"type": "function", "function": {"name": "read_file", )"
      R"("description": "read a file", "parameters": {"type": "object", )"
      R"("properties": {"path": {"type": "string"}}}}}])";
  const std::vector<ChatMessage> msgs = {
      {"user", "read a.py", {}},
      {"assistant", "", {{"", "read_file", R"({"path": "a.py"})"}}},
      {"tool", "contents", {}},
  };
  EXPECT_EQ(render_chatml(msgs, tools_json, true), oracle);
}

TEST(Provided, RenderChatmlMatchesOracleForTwoToolCalls) {
  const std::string oracle = read_oracle_case("assistant_two_tool_calls");
  ASSERT_FALSE(oracle.empty());
  const std::vector<ChatMessage> msgs = {
      {"user", "do both", {}},
      {"assistant", "", {{"", "a", "{}"}, {"", "b", R"({"k": 1})"}}},
  };
  EXPECT_EQ(render_chatml(msgs, "", true), oracle);
}

TEST(Provided, RenderChatmlMatchesOracleForTextThenToolCall) {
  const std::string oracle = read_oracle_case("assistant_text_then_tool_call");
  ASSERT_FALSE(oracle.empty());
  const std::vector<ChatMessage> msgs = {
      {"user", "hi", {}},
      {"assistant", "let me look.", {{"", "a", "{}"}}},
  };
  EXPECT_EQ(render_chatml(msgs, "", true), oracle);
}

// The production shape: user -> assistant(tool_calls) -> tool ->
// assistant(plain text) -> user (second turn). The first assistant+tool_calls
// message is neither last nor after the last user (no <think> added); same
// for the plain-text assistant in the middle. Also covers two user turns.
TEST(Provided, RenderChatmlMatchesOracleForFullRoundTrip) {
  const std::string oracle = read_oracle_case("full_round_trip");
  ASSERT_FALSE(oracle.empty()) << "oracle missing; run make_chat_template_oracle.py first";

  const std::string tools_json =
      R"([{"type": "function", "function": {"name": "read_file", )"
      R"("description": "read a file", "parameters": {"type": "object", )"
      R"("properties": {"path": {"type": "string"}}}}}])";
  const std::vector<ChatMessage> msgs = {
      {"user", "read a.py", {}},
      {"assistant", "", {{"", "read_file", R"({"path": "a.py"})"}}},
      {"tool", "contents of a.py", {}},
      {"assistant", "a.py just prints hello.", {}},
      {"user", "now read b.py", {}},
  };
  EXPECT_EQ(render_chatml(msgs, tools_json, true), oracle);
}

// user -> assistant(tool_calls) -> tool -> user ->
// assistant(tool_calls, last). Forces last_query_index to pick the second
// (later) user index while the last message is assistant+tool_calls --
// together they check that the "add <think>" decision uses the LAST user index.
TEST(Provided, RenderChatmlMatchesOracleForTwoUserTurnsToolCall) {
  const std::string oracle = read_oracle_case("two_user_turns_tool_call");
  ASSERT_FALSE(oracle.empty()) << "oracle missing; run make_chat_template_oracle.py first";

  const std::string tools_json =
      R"([{"type": "function", "function": {"name": "read_file", )"
      R"("description": "read a file", "parameters": {"type": "object", )"
      R"("properties": {"path": {"type": "string"}}}}}])";
  const std::vector<ChatMessage> msgs = {
      {"user", "read a.py", {}},
      {"assistant", "", {{"", "read_file", R"({"path": "a.py"})"}}},
      {"tool", "contents of a.py", {}},
      {"user", "now read b.py", {}},
      {"assistant", "", {{"", "read_file", R"({"path": "b.py"})"}}},
  };
  EXPECT_EQ(render_chatml(msgs, tools_json, true), oracle);
}
