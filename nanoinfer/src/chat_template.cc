// Qwen3 ChatML template: the Jinja template from tokenizer_config.json
// translated into C++ string concatenation. Only the paths we use are
// covered: the four roles system/user/assistant/tool, optional tools,
// thinking disabled, assistant tool_calls. Other branches of the real
// template (reasoning_content, repeated system messages, ...) are omitted.
#include "nanoinfer/chat_template.h"

#include <string>
#include <string_view>
#include <vector>

namespace nanoinfer {

namespace {

/// Strips ASCII whitespace (space/\t/\n/\r) from both ends of s.
std::string_view trim(std::string_view s) {
  size_t b = s.find_first_not_of(" \t\n\r");
  if (b == std::string_view::npos) { return {}; }
  size_t e = s.find_last_not_of(" \t\n\r");
  return s.substr(b, e - b + 1);
}

/// Strips leading '\n' from s. Matches `content.lstrip('\n')` in the real
/// template (assistant branch after the <think> block); newlines only.
std::string_view strip_leading_newlines(std::string_view s) {
  size_t i = 0;
  while (i < s.size() && s[i] == '\n') { ++i; }
  return s.substr(i);
}

/// Splits the text of a JSON array into the text of its top-level elements
/// (no parsing inside elements; top-level commas are found by brace/bracket
/// depth, skipping string contents). Input must look like "[ ... ]"; an
/// empty array or wrong shape returns an empty vector. The caller passes
/// valid JSON; render_chatml does not report malformed input.
std::vector<std::string_view> split_json_array(std::string_view arr) {
  arr = trim(arr);
  if (arr.size() < 2 || arr.front() != '[' || arr.back() != ']') { return {}; }
  std::string_view inner = trim(arr.substr(1, arr.size() - 2));
  if (inner.empty()) { return {}; }

  std::vector<std::string_view> out;
  int depth = 0;
  bool in_string = false;
  size_t start = 0;
  for (size_t i = 0; i < inner.size(); ++i) {
    char c = inner[i];
    if (in_string) {
      if (c == '\\') { ++i; }          // skip the escaped character
      else if (c == '"') { in_string = false; }
      continue;
    }
    if (c == '"') { in_string = true; }
    else if (c == '{' || c == '[') { ++depth; }
    else if (c == '}' || c == ']') { --depth; }
    else if (c == ',' && depth == 0) {
      out.push_back(trim(inner.substr(start, i - start)));
      start = i + 1;
    }
  }
  out.push_back(trim(inner.substr(start)));
  return out;
}

}  // namespace

std::string render_chatml(std::span<const ChatMessage> msgs,
                           std::string_view tools_json,
                           bool add_generation_prompt) {
  const bool has_tools = !tools_json.empty();
  const bool first_is_system = !msgs.empty() && msgs[0].role == "system";

  // The real template uses the last user message to mark the current turn:
  // only the assistant message after it (and last in msgs) gets an empty
  // <think></think> placeholder (meant for reasoning_content, which we do not
  // support, so it is always empty). With no user message it falls back to
  // the last message, matching the default of `ns.last_query_index`.
  size_t last_query_index = msgs.empty() ? 0 : msgs.size() - 1;
  for (size_t i = 0; i < msgs.size(); ++i) {
    if (msgs[i].role == "user") { last_query_index = i; }
  }

  std::string out;

  // With tools, the system block = (first system message, if any) +
  // "# Tools" text + <tools> block (one JSON line per tool) + <tool_call>
  // format instructions.
  if (has_tools) {
    out += "<|im_start|>system\n";
    if (first_is_system) {
      out += msgs[0].content;
      out += "\n\n";
    }
    out +=
        "# Tools\n\nYou may call one or more functions to assist with the "
        "user query.\n\nYou are provided with function signatures within "
        "<tools></tools> XML tags:\n<tools>";
    for (std::string_view tool : split_json_array(tools_json)) {
      out += "\n";
      out += tool;
    }
    out +=
        "\n</tools>\n\nFor each function call, return a json object with "
        "function name and arguments within <tool_call></tool_call> XML "
        "tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": "
        "<args-json-object>}\n</tool_call><|im_end|>\n";
  }

  for (size_t i = 0; i < msgs.size(); ++i) {
    const ChatMessage& msg = msgs[i];
    if (i == 0 && msg.role == "system") {
      if (!has_tools) {
        // Without tools the first system message gets its own block; with
        // tools it is already inside the system block above.
        out += "<|im_start|>system\n";
        out += msg.content;
        out += "<|im_end|>\n";
      }
      continue;
    }
    if (msg.role == "user" || msg.role == "system") {
      out += "<|im_start|>";
      out += msg.role;
      out += "\n";
      out += msg.content;
      out += "<|im_end|>\n";
    } else if (msg.role == "assistant") {
      out += "<|im_start|>assistant\n";
      // Only the last message in msgs that comes after the last user message
      // gets the empty <think></think> block, matching `loop.last and index >
      // last_query_index` in the real template.
      const bool is_last_msg = i == msgs.size() - 1;
      const bool after_last_query = i > last_query_index;
      if (is_last_msg && after_last_query) {
        out += "<think>\n\n</think>\n\n";
        out += strip_leading_newlines(msg.content);
      } else {
        out += msg.content;
      }
      // Tool calls from the previous assistant turn are rendered back as
      // <tool_call> blocks. arguments is inserted verbatim (already JSON
      // text). Newline rule matches `(loop.first and content) or (not
      // loop.first)`: before the first call only if content is non-empty,
      // before every later call.
      for (size_t j = 0; j < msg.tool_calls.size(); ++j) {
        const ToolCall& call = msg.tool_calls[j];
        if (j > 0 || !msg.content.empty()) { out += "\n"; }
        out += "<tool_call>\n{\"name\": \"";
        out += call.name;
        out += "\", \"arguments\": ";
        out += call.arguments;
        out += "}\n</tool_call>";
      }
      out += "<|im_end|>\n";
    } else if (msg.role == "tool") {
      // Consecutive tool messages share one <|im_start|>user ... <|im_end|>
      // block, one <tool_response> each, as in the real template.
      const bool prev_is_tool = i > 0 && msgs[i - 1].role == "tool";
      const bool next_is_tool = i + 1 < msgs.size() && msgs[i + 1].role == "tool";
      if (!prev_is_tool) { out += "<|im_start|>user"; }
      out += "\n<tool_response>\n";
      out += msg.content;
      out += "\n</tool_response>";
      if (!next_is_tool) { out += "<|im_end|>\n"; }
    }
    // Other roles are skipped; the real template has no path for them either.
  }

  if (add_generation_prompt) {
    // Thinking is always off: emit an empty <think> block up front.
    out += "<|im_start|>assistant\n<think>\n\n</think>\n\n";
  }

  return out;
}

}  // namespace nanoinfer
