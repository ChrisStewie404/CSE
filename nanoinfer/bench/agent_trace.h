#pragma once
// The trace the agent scenario replays (bench/traces/agent8.json, recorded by
// bench/traces/record_agent8.py). Split out of bench/main.cc so the parser can
// be tested on its own: test/test_provided_bench_trace.cc.
#include <fstream>
#include <string>
#include <vector>

#include "nanoinfer/result.h"
#include "nlohmann/json.hpp"

namespace nanoinfer::bench {

/// A recorded trace: flat message contents plus the message count at the end
/// of each turn. Only what bench needs; role and tool_calls do not affect the
/// prompt length shape.
struct AgentTrace {
  std::vector<std::string> contents;  // content of each message, in order
  std::vector<size_t> turn_ends;      // turn_ends[k] = message count of turn k

  /// Full history text of turn `turn` (all message contents concatenated).
  /// Precondition: turn < turn_ends.size().
  std::string text_upto(size_t turn) const {
    std::string out;
    for (size_t i = 0; i < turn_ends[turn]; ++i) out += contents[i];
    return out;
  }
};

/// Reads agent8.json: {"turn_ends": [int...], "messages": [{"content": str|null, ...}...]}.
/// Any other shape is an error rather than a half-read trace: a partial trace
/// would charge the agent scenario to a conversation that does not exist.
inline Result<AgentTrace> load_agent_trace(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) return std::unexpected(InferError::InvalidArgument);
  const nlohmann::json j = nlohmann::json::parse(in, nullptr, /*allow_exceptions=*/false);
  if (j.is_discarded() || !j.is_object()) return std::unexpected(InferError::InvalidArgument);

  const auto te = j.find("turn_ends");
  const auto ms = j.find("messages");
  if (te == j.end() || !te->is_array() || ms == j.end() || !ms->is_array())
    return std::unexpected(InferError::InvalidArgument);

  AgentTrace t;
  for (const auto& e : *te) {
    if (!e.is_number_unsigned()) return std::unexpected(InferError::InvalidArgument);
    t.turn_ends.push_back(e.get<size_t>());
  }
  for (const auto& m : *ms) {
    if (!m.is_object()) return std::unexpected(InferError::InvalidArgument);
    const auto c = m.find("content");
    // Non-string content (e.g. null) counts as an empty message, keeping indices aligned.
    t.contents.push_back(c != m.end() && c->is_string() ? c->get<std::string>() : std::string());
  }

  if (t.turn_ends.empty() || t.contents.empty())
    return std::unexpected(InferError::InvalidArgument);
  for (size_t i = 0; i < t.turn_ends.size(); ++i) {
    if (t.turn_ends[i] > t.contents.size())
      return std::unexpected(InferError::InvalidArgument);
    if (i > 0 && t.turn_ends[i] <= t.turn_ends[i - 1])
      return std::unexpected(InferError::InvalidArgument);  // must be strictly increasing
  }
  return t;
}

}  // namespace nanoinfer::bench
