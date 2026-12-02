// Unit tests for the pure-function core: no socket, no model, no weights.
#include <gtest/gtest.h>

#include <string>

#include "nanoinfer/server/openai_api.h"

using nanoinfer::dump_python_style;

TEST(Provided, DumpPythonStyleUsesHfSeparators) {
  const auto j = nlohmann::ordered_json::parse(R"({"b":1,"a":[1,2]})");
  // Python json.dumps defaults: ", " between items, ": " between key and
  // value; no sorting, insertion order kept.
  EXPECT_EQ(dump_python_style(j), R"({"b": 1, "a": [1, 2]})");
}

TEST(Provided, DumpPythonStyleNestsObjects) {
  const auto j = nlohmann::ordered_json::parse(
      R"({"type":"function","function":{"name":"read_file","parameters":{"x":null}}})");
  EXPECT_EQ(dump_python_style(j),
            R"({"type": "function", "function": {"name": "read_file", )"
            R"("parameters": {"x": null}}})");
}

TEST(Provided, DumpPythonStyleEscapesLikeJson) {
  nlohmann::ordered_json j;
  j["s"] = "a\"b\nc\\d";
  EXPECT_EQ(dump_python_style(j), R"({"s": "a\"b\nc\\d"})");
}

TEST(Provided, DumpPythonStyleKeepsEmptyContainers) {
  EXPECT_EQ(dump_python_style(nlohmann::ordered_json::parse("{}")), "{}");
  EXPECT_EQ(dump_python_style(nlohmann::ordered_json::parse("[]")), "[]");
}

TEST(Provided, DumpPythonStylePreservesToolDefinitionKeyOrder) {
  // The shape real callers send: an array of tool definitions whose key order
  // matches what the HF chat template serialises. Parsed with the std::map
  // backed nlohmann::json, "function" would sort before "type" and
  // "description" before "name".
  const auto j = nlohmann::ordered_json::parse(R"(
    [{"type":"function","function":{"name":"read_file",
      "description":"read a file",
      "parameters":{"type":"object","properties":{"path":{"type":"string"}}}}}]
  )");
  EXPECT_EQ(
      dump_python_style(j),
      R"([{"type": "function", "function": {"name": "read_file", )"
      R"("description": "read a file", "parameters": {"type": "object", )"
      R"("properties": {"path": {"type": "string"}}}}}])");
}

using nanoinfer::parse_chat_request;

TEST(Provided, ParseChatRequestReadsMessagesAndStreamFlag) {
  const auto req = parse_chat_request(
      R"({"model":"m","messages":[{"role":"user","content":"hi"}],"stream":true})");
  ASSERT_TRUE(req.has_value());
  EXPECT_EQ(req->model, "m");
  EXPECT_TRUE(req->stream);
  ASSERT_EQ(req->messages.size(), 1u);
  EXPECT_EQ(req->messages[0].role, "user");
  EXPECT_EQ(req->messages[0].content, "hi");
  EXPECT_TRUE(req->tools_json.empty());
}

TEST(Provided, ParseChatRequestDefaultsStreamToFalse) {
  const auto req = parse_chat_request(
      R"({"model":"m","messages":[{"role":"user","content":"hi"}]})");
  ASSERT_TRUE(req.has_value());
  EXPECT_FALSE(req->stream);
}

TEST(Provided, ParseChatRequestSerializesToolsPythonStyle) {
  const auto req = parse_chat_request(
      R"({"model":"m","messages":[{"role":"user","content":"hi"}],)"
      R"("tools":[{"type":"function","function":{"name":"f"}}]})");
  ASSERT_TRUE(req.has_value());
  // Mind the spaces: these bytes go to render_chatml and must be Python style.
  EXPECT_EQ(req->tools_json,
            R"([{"type": "function", "function": {"name": "f"}}])");
}

TEST(Provided, ParseChatRequestKeepsAssistantToolCalls) {
  // nanoCoder's loop.py:97 puts assistant replies with tool_calls back into history.
  const auto req = parse_chat_request(R"({"model":"m","messages":[
      {"role":"user","content":"hi"},
      {"role":"assistant","content":null,"tool_calls":[
        {"id":"call_0","type":"function",
         "function":{"name":"read_file","arguments":"{\"path\": \"a.py\"}"}}]},
      {"role":"tool","tool_call_id":"call_0","content":"contents"}]})");
  ASSERT_TRUE(req.has_value());
  ASSERT_EQ(req->messages.size(), 3u);
  EXPECT_EQ(req->messages[1].content, "");            // JSON null -> empty string
  ASSERT_EQ(req->messages[1].tool_calls.size(), 1u);
  EXPECT_EQ(req->messages[1].tool_calls[0].id, "call_0");
  EXPECT_EQ(req->messages[1].tool_calls[0].name, "read_file");
  EXPECT_EQ(req->messages[1].tool_calls[0].arguments, R"({"path": "a.py"})");
  EXPECT_EQ(req->messages[2].role, "tool");
  EXPECT_EQ(req->messages[2].content, "contents");
}

TEST(Provided, ParseChatRequestRejectsBadBodies) {
  EXPECT_FALSE(parse_chat_request("not json").has_value());
  EXPECT_FALSE(parse_chat_request(R"({"model":"m"})").has_value());         // no messages
  EXPECT_FALSE(parse_chat_request(R"({"messages":"nope"})").has_value());   // not an array
}

using nanoinfer::parse_model_output;

TEST(Provided, ParseModelOutputPassesPlainTextThrough) {
  const auto msg = parse_model_output("hello world");
  EXPECT_EQ(msg.content, "hello world");
  EXPECT_TRUE(msg.tool_calls.empty());
}

TEST(Provided, ParseModelOutputExtractsOneToolCall) {
  const auto msg = parse_model_output(
      "<tool_call>\n{\"name\": \"read_file\", \"arguments\": {\"path\": \"a.py\"}}\n</tool_call>");
  EXPECT_EQ(msg.content, "");
  ASSERT_EQ(msg.tool_calls.size(), 1u);
  EXPECT_EQ(msg.tool_calls[0].name, "read_file");
  // arguments is the JSON object's original text, passed to the client
  // verbatim, not reformatted.
  EXPECT_EQ(msg.tool_calls[0].arguments, R"({"path": "a.py"})");
}

TEST(Provided, ParseModelOutputExtractsSeveralToolCalls) {
  const auto msg = parse_model_output(
      "<tool_call>\n{\"name\": \"a\", \"arguments\": {}}\n</tool_call>"
      "<tool_call>\n{\"name\": \"b\", \"arguments\": {\"k\": 1}}\n</tool_call>");
  ASSERT_EQ(msg.tool_calls.size(), 2u);
  EXPECT_EQ(msg.tool_calls[0].name, "a");
  EXPECT_EQ(msg.tool_calls[1].name, "b");
  EXPECT_EQ(msg.tool_calls[1].arguments, R"({"k": 1})");
}

TEST(Provided, ParseModelOutputKeepsProseAroundToolCall) {
  const auto msg = parse_model_output(
      "let me look.\n<tool_call>\n{\"name\": \"a\", \"arguments\": {}}\n</tool_call>\ndone");
  EXPECT_EQ(msg.content, "let me look.\ndone");
  ASSERT_EQ(msg.tool_calls.size(), 1u);
}

TEST(Provided, ParseModelOutputDropsUnterminatedToolCall) {
  // max_tokens cut off inside the tag: half a JSON cannot run, drop it.
  const auto msg = parse_model_output("ok\n<tool_call>\n{\"name\": \"a\"");
  EXPECT_EQ(msg.content, "ok");
  EXPECT_TRUE(msg.tool_calls.empty());
}

TEST(Provided, ParseModelOutputSurvivesArgumentsWithQuotesAndNewlines) {
  // Agents sending file contents always hit this: the argument is code with
  // quotes and newlines.
  const auto msg = parse_model_output(
      "<tool_call>\n{\"name\": \"write\", \"arguments\": "
      "{\"body\": \"print(\\\"hi\\\")\\nx = 1\"}}\n</tool_call>");
  ASSERT_EQ(msg.tool_calls.size(), 1u);
  EXPECT_EQ(msg.tool_calls[0].arguments,
            "{\"body\": \"print(\\\"hi\\\")\\nx = 1\"}");
}

TEST(Provided, ParseModelOutputIgnoresMalformedJsonInsideTag) {
  const auto msg = parse_model_output("<tool_call>\nnot json\n</tool_call>after");
  EXPECT_TRUE(msg.tool_calls.empty());
  EXPECT_EQ(msg.content, "after");
}

TEST(Provided, ParseModelOutputPreservesArgumentsKeyOrder) {
  // Parsed with the std::map backed nlohmann::json, "content" would sort
  // before "path" at parse time and dump_python_style could not undo it.
  // write_file(path, content) is not alphabetical; ordered_json keeps it.
  const auto msg = parse_model_output(
      "<tool_call>\n"
      R"({"name": "write_file", "arguments": {"path": "a.py", "content": "x"}})"
      "\n</tool_call>");
  ASSERT_EQ(msg.tool_calls.size(), 1u);
  EXPECT_EQ(msg.tool_calls[0].name, "write_file");
  EXPECT_EQ(msg.tool_calls[0].arguments, R"({"path": "a.py", "content": "x"})");
}

TEST(Provided, ParseModelOutputCollapsesBlankLineParagraphsAroundTag) {
  // Pins the deliberately simple behaviour: newlines adjacent to the tag are
  // treated as decorative formatting and collapsed into one newline in the
  // content; a blank-line paragraph break around the tag is not preserved.
  const auto msg = parse_model_output(
      "para1\n\n<tool_call>\n{\"name\": \"a\", \"arguments\": {}}\n</tool_call>\n\npara2");
  EXPECT_EQ(msg.content, "para1\npara2");
}

TEST(Provided, ParseModelOutputDropsCallWithNonStringName) {
  // name present but not a string (a number here): like a missing name, the
  // call cannot run and must be dropped whole; no name == "" half-call may
  // reach the client.
  const auto msg = parse_model_output(
      "<tool_call>\n{\"name\": 1, \"arguments\": {}}\n</tool_call>after");
  EXPECT_TRUE(msg.tool_calls.empty());
  EXPECT_EQ(msg.content, "after");
}

TEST(Provided, ParseModelOutputDropsCallWithMissingName) {
  const auto msg = parse_model_output(
      "<tool_call>\n{\"arguments\": {}}\n</tool_call>after");
  EXPECT_TRUE(msg.tool_calls.empty());
  EXPECT_EQ(msg.content, "after");
}

TEST(Provided, ParseModelOutputArgumentsAbsentYieldsEmptyString) {
  // arguments absent (not an empty object) yields "", not "{}" -- callers
  // check arguments.empty() without parsing "{}" first.
  const auto msg = parse_model_output(
      "<tool_call>\n{\"name\": \"a\"}\n</tool_call>");
  ASSERT_EQ(msg.tool_calls.size(), 1u);
  EXPECT_EQ(msg.tool_calls[0].arguments, "");
}

TEST(Provided, ParseModelOutputTreatsStrayClosingTagAsPlainText) {
  // </tool_call> with no opening tag: find(kToolOpen) finds no <tool_call>,
  // the whole text is content; must not crash or eat characters.
  const auto msg = parse_model_output("before </tool_call> after");
  EXPECT_TRUE(msg.tool_calls.empty());
  EXPECT_EQ(msg.content, "before </tool_call> after");
}

TEST(Provided, ParseModelOutputIgnoresEmptyTagBody) {
  // Empty tag body: still empty after trim, not valid JSON, parse discards it.
  const auto msg = parse_model_output("<tool_call></tool_call>after");
  EXPECT_TRUE(msg.tool_calls.empty());
  EXPECT_EQ(msg.content, "after");
}

using nanoinfer::AssistantMessage;
using nanoinfer::ToolCall;
using nanoinfer::Usage;

TEST(Provided, ChatCompletionJsonHasChoicesAndUsage) {
  AssistantMessage msg;
  msg.content = "hi";
  const std::string out = nanoinfer::chat_completion_json(
      msg, Usage{7, 3}, "m", "chatcmpl-1", 1700000000, "stop");
  const auto j = nlohmann::json::parse(out);
  EXPECT_EQ(j["object"], "chat.completion");
  EXPECT_EQ(j["choices"][0]["message"]["role"], "assistant");
  EXPECT_EQ(j["choices"][0]["message"]["content"], "hi");
  EXPECT_EQ(j["choices"][0]["finish_reason"], "stop");
  EXPECT_EQ(j["usage"]["prompt_tokens"], 7);
  EXPECT_EQ(j["usage"]["completion_tokens"], 3);
  EXPECT_EQ(j["usage"]["total_tokens"], 10);
}

TEST(Provided, ChatCompletionJsonEmitsToolCallsAndFinishReason) {
  AssistantMessage msg;
  msg.tool_calls = {{"call_0", "read_file", R"({"path": "a.py"})"}};
  const auto j = nlohmann::json::parse(nanoinfer::chat_completion_json(
      msg, Usage{1, 1}, "m", "chatcmpl-1", 1700000000, "tool_calls"));
  EXPECT_EQ(j["choices"][0]["finish_reason"], "tool_calls");
  const auto& tc = j["choices"][0]["message"]["tool_calls"][0];
  EXPECT_EQ(tc["id"], "call_0");
  EXPECT_EQ(tc["type"], "function");
  EXPECT_EQ(tc["function"]["name"], "read_file");
  // arguments must be a string -- llm.py's accumulator concatenates it.
  EXPECT_TRUE(tc["function"]["arguments"].is_string());
  EXPECT_EQ(tc["function"]["arguments"], R"({"path": "a.py"})");
}

TEST(Provided, ChatCompletionJsonPassesThroughLengthFinishReason) {
  // finish_reason is decided by the caller (the non-streaming path can hit
  // max_tokens too); "length" must pass through to the JSON unchanged, not be
  // overridden to stop/tool_calls.
  AssistantMessage msg;
  msg.content = "hi";
  const auto j = nlohmann::json::parse(nanoinfer::chat_completion_json(
      msg, Usage{7, 8}, "m", "chatcmpl-1", 1700000000, "length"));
  EXPECT_EQ(j["choices"][0]["finish_reason"], "length");
}

TEST(Provided, SseContentDeltaIsOneDataFrame) {
  const std::string f = nanoinfer::sse_content_delta("hi", "m", "chatcmpl-1", 1700000000);
  ASSERT_TRUE(f.starts_with("data: "));
  ASSERT_TRUE(f.ends_with("\n\n"));            // an SSE frame ends with a blank line
  const auto j = nlohmann::json::parse(f.substr(6));
  EXPECT_EQ(j["object"], "chat.completion.chunk");
  EXPECT_EQ(j["choices"][0]["delta"]["content"], "hi");
}

TEST(Provided, SseToolCallsDeltaCarriesIndexAndFunction) {
  const std::string f = nanoinfer::sse_tool_calls_delta(
      {{"call_0", "a", "{}"}}, "m", "chatcmpl-1", 1700000000);
  const auto j = nlohmann::json::parse(f.substr(6));
  const auto& tc = j["choices"][0]["delta"]["tool_calls"][0];
  EXPECT_EQ(tc["index"], 0);                   // llm.py accumulates by index
  EXPECT_EQ(tc["id"], "call_0");
  EXPECT_EQ(tc["function"]["name"], "a");
  EXPECT_EQ(tc["function"]["arguments"], "{}");
}

TEST(Provided, SseFinalEmitsUsageFrameThenDone) {
  const std::string f = nanoinfer::sse_final(Usage{2, 5}, "stop", "m",
                                             "chatcmpl-1", 1700000000);
  // Must end with [DONE]; usage is its own frame with empty choices
  // (llm.py:198 skips it).
  EXPECT_NE(f.find(R"("usage")"), std::string::npos);
  EXPECT_NE(f.find(R"("finish_reason":"stop")"), std::string::npos);
  EXPECT_TRUE(f.ends_with("data: [DONE]\n\n"));
}

TEST(Provided, SseErrorMatchesClientShape) {
  const std::string f = nanoinfer::sse_error("boom");
  const auto j = nlohmann::json::parse(f.substr(6));
  EXPECT_EQ(j["error"]["message"], "boom");    // the shape llm.py:192 expects
}

using nanoinfer::StreamFilter;

TEST(Provided, StreamFilterPassesPlainTextStraightThrough) {
  StreamFilter f;
  EXPECT_EQ(f.push("hello "), "hello ");
  EXPECT_EQ(f.push("world"), "world");
  EXPECT_EQ(f.flush(), "");
}

TEST(Provided, StreamFilterHoldsBackPartialOpeningTag) {
  StreamFilter f;
  // "<tool_c" is a prefix of the opening tag and must be held back --
  // otherwise the tag leaks to the client in two halves.
  EXPECT_EQ(f.push("ok<tool_c"), "ok");
  EXPECT_EQ(f.push("all>{\"name\": \"a\", \"arguments\": {}}</tool_call>"), "");
  EXPECT_EQ(f.flush(), "");
}

TEST(Provided, StreamFilterReleasesHeldTextWhenTagDoesNotMaterialize) {
  StreamFilter f;
  EXPECT_EQ(f.push("a<b"), "a");   // "<b" cannot be a prefix of <tool_call>
  EXPECT_EQ(f.push("c"), "<bc");   // so the held part is released
}

TEST(Provided, StreamFilterCollectsToolTextAcrossChunks) {
  StreamFilter f;
  f.push("<tool_call>\n{\"name\": \"a\", ");
  f.push("\"arguments\": {}}\n</tool_call>");
  // The tool segment is not content; it is collected for parse_model_output.
  EXPECT_NE(f.buffered_tool_text().find("\"name\": \"a\""), std::string::npos);
  EXPECT_EQ(f.flush(), "");
}

TEST(Provided, StreamFilterDropsUnterminatedTailOnFlush) {
  StreamFilter f;
  EXPECT_EQ(f.push("ok<tool_call>{\"name\": \"a\""), "ok");
  // Cut off inside the tag: the unterminated fragment is dropped, not sent.
  EXPECT_EQ(f.flush(), "");
}

TEST(Provided, StreamFilterEmitsProseAfterToolCall) {
  StreamFilter f;
  f.push("<tool_call>{\"name\": \"a\", \"arguments\": {}}</tool_call>");
  EXPECT_EQ(f.push("done"), "done");
}

// The cases below cover split points real tokenisation hits that the six
// cases above do not.

TEST(Provided, StreamFilterHandlesOpeningTagSplitAcrossThreeChunks) {
  StreamFilter f;
  // Opening tag split in three: "<to" + "ol_c" + "all>"; no piece alone decides.
  EXPECT_EQ(f.push("x<to"), "x");
  EXPECT_EQ(f.push("ol_c"), "");
  EXPECT_EQ(f.push("all>{\"name\": \"a\", \"arguments\": {}}</tool_call>y"), "y");
}

TEST(Provided, StreamFilterHandlesWholeTagPlusProseOnBothSides) {
  StreamFilter f;
  // Content on both sides of the tag in one chunk -- both sides kept verbatim,
  // the tool segment itself not leaked.
  const std::string out =
      f.push("before <tool_call>{\"name\": \"a\", \"arguments\": {}}</tool_call> after");
  EXPECT_EQ(out, "before  after");
  EXPECT_NE(f.buffered_tool_text().find("\"name\": \"a\""), std::string::npos);
}

TEST(Provided, StreamFilterHandlesClosingTagSplitAcrossChunks) {
  StreamFilter f;
  // Closing tag split: "</tool_c" + "all>", followed directly by content.
  EXPECT_EQ(f.push("<tool_call>{\"name\": \"a\", \"arguments\": {}}</tool_c"), "");
  EXPECT_EQ(f.push("all>tail"), "tail");
  EXPECT_NE(f.buffered_tool_text().find("\"name\": \"a\""), std::string::npos);
}

TEST(Provided, StreamFilterReleasesNonTagRunPromptlyOnceTooLong) {
  StreamFilter f;
  // A run starting with '<' that soon stops matching -- once it is longer
  // than the opening tag it cannot become one; release it at once without
  // waiting for the next chunk.
  EXPECT_EQ(f.push("<this-is-definitely-not-a-tool-call-tag"),
            "<this-is-definitely-not-a-tool-call-tag");
}

TEST(Provided, StreamFilterAccumulatesMultipleToolCalls) {
  // Several tool calls in one stream: all tool segments accumulate in
  // buffered_tool_text(), the content comes through whole with no tag
  // characters leaked, and both still hold when a tag is split at a chunk
  // boundary.
  StreamFilter f;

  std::string visible_output;

  visible_output += f.push("before ");
  // first tool call, whole in one chunk
  visible_output += f.push("<tool_call>\n{\"name\": \"a\", \"arguments\": {}}\n</tool_call>");
  visible_output += f.push(" middle ");
  // second tool call, closing tag split to check cross-chunk handling
  visible_output += f.push("<tool_call>\n{\"name\": \"b\", \"arguments\": {\"k\": 1}}\n</tool_c");
  visible_output += f.push("all> after");
  visible_output += f.flush();

  // visible output is content only, no tag characters
  EXPECT_EQ(visible_output, "before  middle  after");
  EXPECT_EQ(visible_output.find('<'), std::string::npos);
  EXPECT_EQ(visible_output.find('>'), std::string::npos);

  // the buffered tool text holds both complete calls, in order
  const std::string expected_tool_text =
      "<tool_call>\n{\"name\": \"a\", \"arguments\": {}}\n</tool_call>"
      "<tool_call>\n{\"name\": \"b\", \"arguments\": {\"k\": 1}}\n</tool_call>";
  EXPECT_EQ(f.buffered_tool_text(), expected_tool_text);
}

TEST(Provided, Utf8SanitizerPassesAsciiThrough) {
  nanoinfer::Utf8Sanitizer san;
  EXPECT_EQ(san.push("hello"), "hello");
  EXPECT_EQ(san.flush(), "");
}

TEST(Provided, Utf8SanitizerReassemblesCharacterSplitAcrossPushes) {
  // U+4E2D = E4 B8 AD, split by per-token tokenizer.decode() into two
  // push() calls: the first two bytes arrive first (not a whole character,
  // held back), the third completes it.
  nanoinfer::Utf8Sanitizer san;
  EXPECT_EQ(san.push("\xE4\xB8"), "");
  EXPECT_EQ(san.push("\xAD"), "\xE4\xB8\xAD");
  EXPECT_EQ(san.flush(), "");
}

TEST(Provided, Utf8SanitizerReplacesIllegalByteMidStream) {
  // 0xFF is never a UTF-8 lead byte; always illegal (not "needs more bytes").
  nanoinfer::Utf8Sanitizer san;
  EXPECT_EQ(san.push("a\xFF" "b"), "a\xEF\xBF\xBD" "b");
  EXPECT_EQ(san.flush(), "");
}

TEST(Provided, Utf8SanitizerFlushEmitsOneReplacementForTruncatedTail) {
  // E4 B8 is the first two bytes of a 3-byte sequence and the third never
  // comes (generation ended). One truncated sequence is one U+FFFD, not one
  // per leftover byte -- same as Python
  // b'\xe4\xb8'.decode('utf-8', 'replace').
  nanoinfer::Utf8Sanitizer san;
  EXPECT_EQ(san.push("\xE4\xB8"), "");
  EXPECT_EQ(san.flush(), "\xEF\xBF\xBD");
}
