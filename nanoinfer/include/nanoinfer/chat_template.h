// Renders the Qwen3 ChatML template: conversation messages plus an optional
// tool list -> the exact prompt string the model saw in training, byte for
// byte (one wrong newline is a different token distribution).
#pragma once
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace nanoinfer {

/// One tool call. arguments is the verbatim text of a JSON object, never
/// parsed into a structure.
struct ToolCall {
  std::string id;         ///< OpenAI's call id; unused when rendering
  std::string name;
  std::string arguments;
};

/// One conversation message. role is one of "system" / "user" / "assistant" /
/// "tool"; anything else is silently skipped.
///
/// Invariant: content must not contain a literal `<think>`/`</think>`.
/// render_chatml builds the think section itself from message position alone,
/// and a think tag smuggled in through content renders wrong without any test
/// noticing.
struct ChatMessage {
  std::string role;
  std::string content;
  /// Assistant messages only: the tool calls the model made on that turn.
  /// Dropping one leaves a tool response with no matching call before it.
  std::vector<ToolCall> tool_calls;
};

/// Renders msgs (plus optional tools) per the Qwen3 ChatML rules. A non-empty
/// tools_json is the verbatim text of a JSON array; it is rendered as a
/// Hermes-style `<tools>` block inside the leading system section. When
/// add_generation_prompt is true, appends
/// `<|im_start|>assistant\n<think>\n\n</think>\n\n` — thinking is always off.
std::string render_chatml(std::span<const ChatMessage> msgs,
                           std::string_view tools_json,
                           bool add_generation_prompt);

}  // namespace nanoinfer
