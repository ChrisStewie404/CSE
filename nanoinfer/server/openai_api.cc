#include "nanoinfer/server/openai_api.h"

namespace nanoinfer {

namespace {

constexpr std::string_view kToolOpen = "<tool_call>";
constexpr std::string_view kToolClose = "</tool_call>";

/// Reads a string field; missing or null yields "". nanoCoder sends
/// `"content": null` on assistant messages that carry tool_calls.
std::string string_or_empty(const nlohmann::ordered_json& obj, const char* key) {
  const auto it = obj.find(key);
  if (it == obj.end() || it->is_null() || !it->is_string()) return "";
  return it->get<std::string>();
}

/// Strips surrounding whitespace (the template puts newlines around tags).
std::string_view trim(std::string_view s) {
  const auto not_space = [](char c) {
    return c != ' ' && c != '\n' && c != '\r' && c != '\t';
  };
  while (!s.empty() && !not_space(s.front())) s.remove_prefix(1);
  while (!s.empty() && !not_space(s.back())) s.remove_suffix(1);
  return s;
}

/// Reads a message's tool_calls array into ToolCall entries; empty if absent.
std::vector<ToolCall> parse_tool_calls(const nlohmann::ordered_json& msg) {
  std::vector<ToolCall> calls;
  const auto it = msg.find("tool_calls");
  if (it == msg.end() || !it->is_array()) return calls;
  for (const auto& tc : *it) {
    if (!tc.is_object()) continue;
    const auto fn = tc.find("function");
    if (fn == tc.end() || !fn->is_object()) continue;
    calls.push_back({string_or_empty(tc, "id"), string_or_empty(*fn, "name"),
                     string_or_empty(*fn, "arguments")});
  }
  return calls;
}

}  // namespace

Result<ChatRequest> parse_chat_request(std::string_view body) {
  // Must be ordered_json: nlohmann::json is std::map-backed and sorts object
  // keys, which changes the bytes fed to the template versus training (same
  // problem as the separator style).
  const auto root =
      nlohmann::ordered_json::parse(body, nullptr, /*allow_exceptions=*/false);
  if (root.is_discarded() || !root.is_object())
    return std::unexpected(InferError::InvalidArgument);

  const auto msgs = root.find("messages");
  if (msgs == root.end() || !msgs->is_array())
    return std::unexpected(InferError::InvalidArgument);

  ChatRequest req;
  req.model = string_or_empty(root, "model");
  const auto stream = root.find("stream");
  req.stream = stream != root.end() && stream->is_boolean() && stream->get<bool>();

  for (const auto& m : *msgs) {
    if (!m.is_object()) continue;
    ChatMessage msg;
    msg.role = string_or_empty(m, "role");
    msg.content = string_or_empty(m, "content");
    msg.tool_calls = parse_tool_calls(m);
    req.messages.push_back(std::move(msg));
  }

  const auto tools = root.find("tools");
  if (tools != root.end() && tools->is_array() && !tools->empty())
    req.tools_json = dump_python_style(*tools);

  return req;
}

std::string dump_python_style(const nlohmann::ordered_json& j) {
  if (j.is_object()) {
    std::string out = "{";
    bool first = true;
    for (const auto& [key, value] : j.items()) {
      if (!first) out += ", ";
      first = false;
      out += nlohmann::ordered_json(key).dump();  // key escaping is the library's job
      out += ": ";
      out += dump_python_style(value);
    }
    return out + "}";
  }
  if (j.is_array()) {
    std::string out = "[";
    bool first = true;
    for (const auto& value : j) {
      if (!first) out += ", ";
      first = false;
      out += dump_python_style(value);
    }
    return out + "]";
  }
  // Scalars (string escaping, null, bool, numbers) go straight to nlohmann.
  return j.dump();
}

AssistantMessage parse_model_output(std::string_view text) {
  AssistantMessage msg;
  std::string content;
  size_t pos = 0;
  while (pos < text.size()) {
    const size_t open = text.find(kToolOpen, pos);
    if (open == std::string_view::npos) {
      content += text.substr(pos);
      break;
    }

    // Text before the tag, with all trailing newlines removed (template
    // formatting; real blank-line paragraphs do not sit right next to a tag,
    // see the "add one newline back" comment below). Stripping all of them
    // rather than one keeps the result the same for 1 or N newlines.
    std::string_view before = text.substr(pos, open - pos);
    size_t before_newlines = 0;
    while (!before.empty() && before.back() == '\n') {
      before.remove_suffix(1);
      ++before_newlines;
    }
    content += before;

    const size_t body = open + kToolOpen.size();
    const size_t close = text.find(kToolClose, body);
    if (close == std::string_view::npos) break;  // unclosed: drop the whole segment

    const std::string_view raw = trim(text.substr(body, close - body));
    // Must be ordered_json, as in parse_chat_request above: plain
    // nlohmann::json sorts the arguments object's keys at parse time and
    // dump_python_style cannot undo it. write_file(path, content) and
    // edit_file(path, old_string, new_string) are not alphabetical.
    const auto j =
        nlohmann::ordered_json::parse(raw, nullptr, /*allow_exceptions=*/false);
    const auto name = j.is_object() ? j.find("name") : j.end();
    // name missing or not a string: the call cannot be executed either way,
    // so drop the segment instead of handing the client a call with name == "".
    if (!j.is_discarded() && name != j.end() && name->is_string()) {
      ToolCall call;
      call.name = name->get<std::string>();
      const auto args = j.find("arguments");
      // arguments keep their text: an object is re-emitted Python style, a
      // string is taken as is; missing yields "" (not "{}") so the caller can
      // test arguments.empty().
      if (args != j.end())
        call.arguments = args->is_string() ? args->get<std::string>()
                                           : dump_python_style(*args);
      msg.tool_calls.push_back(std::move(call));
    }
    pos = close + kToolClose.size();

    // Newlines after the tag are swallowed the same way; if either side had
    // any, add exactly one back so body paragraphs stay separated. Known
    // simplification: a real blank line (>=2 newlines) adjacent to a tag also
    // collapses to that single newline.
    size_t after_newlines = 0;
    while (pos < text.size() && text[pos] == '\n') {
      ++pos;
      ++after_newlines;
    }
    if (before_newlines > 0 || after_newlines > 0) {
      content += '\n';
    }
  }
  msg.content = std::string(trim(content));
  return msg;
}

namespace {

/// One SSE frame: `data: <json>\n\n`.
std::string sse_frame(const nlohmann::json& j) {
  return "data: " + j.dump() + "\n\n";
}

/// Common shell of a chunk frame.
nlohmann::json chunk_skeleton(std::string_view model, std::string_view id,
                              int64_t created) {
  return {{"id", std::string(id)},
          {"object", "chat.completion.chunk"},
          {"created", created},
          {"model", std::string(model)}};
}

/// OpenAI shape of the tool_calls array. arguments must be a string: the
/// client concatenates it as a string (llm.py:139).
nlohmann::json tool_calls_json(const std::vector<ToolCall>& calls,
                               bool with_index) {
  nlohmann::json arr = nlohmann::json::array();
  for (size_t i = 0; i < calls.size(); ++i) {
    nlohmann::json tc = {{"id", calls[i].id},
                         {"type", "function"},
                         {"function", {{"name", calls[i].name},
                                       {"arguments", calls[i].arguments}}}};
    if (with_index) tc["index"] = i;
    arr.push_back(std::move(tc));
  }
  return arr;
}

}  // namespace

std::string chat_completion_json(const AssistantMessage& msg, Usage usage,
                                 std::string_view model, std::string_view id,
                                 int64_t created,
                                 std::string_view finish_reason) {
  nlohmann::json message = {{"role", "assistant"}, {"content", msg.content}};
  if (!msg.tool_calls.empty())
    message["tool_calls"] = tool_calls_json(msg.tool_calls, /*with_index=*/false);

  const nlohmann::json j = {
      {"id", std::string(id)},
      {"object", "chat.completion"},
      {"created", created},
      {"model", std::string(model)},
      {"choices", nlohmann::json::array({nlohmann::json{
          {"index", 0}, {"message", std::move(message)},
          {"finish_reason", std::string(finish_reason)}}})},
      {"usage", {{"prompt_tokens", usage.prompt_tokens},
                 {"completion_tokens", usage.completion_tokens},
                 {"total_tokens", usage.prompt_tokens + usage.completion_tokens}}}};
  return j.dump();
}

std::string sse_content_delta(std::string_view text, std::string_view model,
                              std::string_view id, int64_t created) {
  nlohmann::json j = chunk_skeleton(model, id, created);
  j["choices"] = nlohmann::json::array({nlohmann::json{
      {"index", 0}, {"delta", {{"content", std::string(text)}}},
      {"finish_reason", nullptr}}});
  return sse_frame(j);
}

std::string sse_tool_calls_delta(const std::vector<ToolCall>& calls,
                                 std::string_view model, std::string_view id,
                                 int64_t created) {
  nlohmann::json j = chunk_skeleton(model, id, created);
  j["choices"] = nlohmann::json::array({nlohmann::json{
      {"index", 0},
      {"delta", {{"tool_calls", tool_calls_json(calls, /*with_index=*/true)}}},
      {"finish_reason", nullptr}}});
  return sse_frame(j);
}

std::string sse_final(Usage usage, std::string_view finish_reason,
                      std::string_view model, std::string_view id,
                      int64_t created) {
  nlohmann::json stop = chunk_skeleton(model, id, created);
  stop["choices"] = nlohmann::json::array({nlohmann::json{
      {"index", 0}, {"delta", nlohmann::json::object()},
      {"finish_reason", std::string(finish_reason)}}});

  // usage goes in its own frame with an empty choices array: llm.py:198
  // skips frames without choices but llm.py:195 still records usage.
  nlohmann::json usage_frame = chunk_skeleton(model, id, created);
  usage_frame["choices"] = nlohmann::json::array();
  usage_frame["usage"] = {
      {"prompt_tokens", usage.prompt_tokens},
      {"completion_tokens", usage.completion_tokens},
      {"total_tokens", usage.prompt_tokens + usage.completion_tokens}};

  return sse_frame(stop) + sse_frame(usage_frame) + "data: [DONE]\n\n";
}

std::string sse_error(std::string_view message) {
  const nlohmann::json j = {{"error", {{"message", std::string(message)}}}};
  return sse_frame(j);
}

/// The tail push() holds back (pending_) is not validated when first held:
/// everything from the last `<` to the end is kept, and the next push()
/// decides at its top whether pending_ can still grow into a kToolOpen
/// prefix; if not, it is released.
std::string StreamFilter::push(std::string_view text) {
  std::string out;

  // Check the candidate prefix held by the previous push() before appending
  // new text: if it no longer matches the same-length prefix of kToolOpen,
  // no continuation can make it an open tag, so release it.
  if (!in_tool_mode_ && !pending_.empty() &&
      pending_ != kToolOpen.substr(0, pending_.size())) {
    out += pending_;
    pending_.clear();
  }

  pending_ += std::string(text);

  for (;;) {
    if (in_tool_mode_) {
      // Search the whole collected segment for the close tag, not just the
      // new pending_ chunk; otherwise "</tool_c" + "all>" split across a chunk
      // boundary is never found.
      in_tool_ += pending_;
      pending_.clear();
      const size_t close = in_tool_.find(kToolClose);
      if (close == std::string::npos) return out;  // not closed yet, keep collecting
      tool_text_ += in_tool_.substr(0, close + kToolClose.size());
      pending_ = in_tool_.substr(close + kToolClose.size());  // rest after the tag continues below
      in_tool_.clear();
      in_tool_mode_ = false;
      continue;
    }

    const size_t open = pending_.find(kToolOpen);
    if (open != std::string::npos) {
      out += pending_.substr(0, open);
      in_tool_mode_ = true;
      in_tool_ = kToolOpen;
      pending_.erase(0, open + kToolOpen.size());
      continue;
    }

    // No complete open tag: a tail shorter than the open tag may still be its
    // prefix, so hold it (validated at the top of the next push()); a tail at
    // least as long as the tag cannot be one, so release it now.
    const size_t last_lt = pending_.rfind('<');
    if (last_lt == std::string::npos ||
        pending_.size() - last_lt >= kToolOpen.size()) {
      out += pending_;
      pending_.clear();
      return out;
    }
    out += pending_.substr(0, last_lt);
    pending_.erase(0, last_lt);
    return out;
  }
}

std::string StreamFilter::flush() {
  if (in_tool_mode_) {   // unclosed fragment: drop it, half a JSON cannot run
    in_tool_.clear();
    pending_.clear();
    in_tool_mode_ = false;
    return "";
  }
  std::string out = pending_;   // held tail never became a tag: release it
  pending_.clear();
  return out;
}

std::string Utf8Sanitizer::push(std::string_view piece) {
  pending_ += piece;
  std::string out;
  size_t i = 0;
  while (i < pending_.size()) {
    const size_t len = valid_seq_len(pending_, i);
    if (len == kNeedMore) break;  // incomplete, leave for the next push
    if (len == 0) {               // invalid: bad lead byte, or continuation
      out += kReplacement;        // bytes present but out of range
      ++i;
      continue;
    }
    out += pending_.substr(i, len);
    i += len;
  }
  pending_.erase(0, i);
  return out;
}

std::string Utf8Sanitizer::flush() {
  // Whatever remains in pending_ is one incomplete multi-byte sequence
  // (push() stops at the first kNeedMore), so it is one truncation error and
  // one replacement regardless of byte count.
  if (pending_.empty()) return "";
  pending_.clear();
  return std::string(kReplacement);
}

size_t Utf8Sanitizer::valid_seq_len(std::string_view buf, size_t i) {
  const auto b = [&](size_t k) { return static_cast<unsigned char>(buf[i + k]); };
  const unsigned char b0 = b(0);
  size_t len;
  unsigned char lo2 = 0x80, hi2 = 0xBF;  // valid range of the second byte, default 80..BF
  if (b0 <= 0x7F) return 1;
  else if (b0 >= 0xC2 && b0 <= 0xDF) len = 2;
  else if (b0 == 0xE0) { len = 3; lo2 = 0xA0; }
  else if (b0 >= 0xE1 && b0 <= 0xEC) len = 3;
  else if (b0 == 0xED) { len = 3; hi2 = 0x9F; }
  else if (b0 >= 0xEE && b0 <= 0xEF) len = 3;
  else if (b0 == 0xF0) { len = 4; lo2 = 0x90; }
  else if (b0 >= 0xF1 && b0 <= 0xF3) len = 4;
  else if (b0 == 0xF4) { len = 4; hi2 = 0x8F; }
  else return 0;  // lone 0x80-0xBF / 0xC0-0xC1 / 0xF5-0xFF: invalid

  if (i + len > buf.size()) return kNeedMore;
  if (b(1) < lo2 || b(1) > hi2) return 0;
  for (size_t k = 2; k < len; ++k) {
    if (b(k) < 0x80 || b(k) > 0xBF) return 0;
  }
  return len;
}

}  // namespace nanoinfer
