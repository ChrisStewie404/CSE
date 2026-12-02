// HTTP shell of the OpenAI-compatible server.
//
// This layer does three things: HTTP / SSE I/O, wiring requests to engine.h,
// and producing SessionIds. All string transforms live in
// server/openai_api.{h,cc}, which is unit-testable.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>

#include "httplib.h"
#include "nanoinfer/chat_template.h"
#include "nanoinfer/engine.h"
#include "nanoinfer/model.h"
#include "nanoinfer/server/openai_api.h"
#include "nanoinfer/tokenizer.h"

namespace {

using namespace nanoinfer;

/// Hands each generated token to a callback; a false return stops generation.
class CallbackSink : public TokenSink {
 public:
  explicit CallbackSink(std::function<bool(Token)> on) : on_(std::move(on)) {}
  bool on_token(Token t) override { return on_(t); }

 private:
  std::function<bool(Token)> on_;
};

/// SessionId: hash of the first user message. Stable across turns of one
/// conversation (history only grows), different across conversations. Only a
/// hint in the engine.h generate() sense: reference ignores it, and a student engine
/// reusing prefixes across requests should still address by content.
SessionId session_id_for(const std::vector<ChatMessage>& msgs) {
  for (const ChatMessage& m : msgs) {
    if (m.role != "user") continue;
    return SessionId(std::hash<std::string>{}(m.content));
  }
  return 0;
}

int64_t now_seconds() {
  return std::chrono::duration_cast<std::chrono::seconds>(
             std::chrono::system_clock::now().time_since_epoch())
      .count();
}

/// Monotonic clock in milliseconds, for durations only. The wall clock in
/// now_seconds() can be adjusted and yield negative differences.
int64_t now_ms() {
  return std::chrono::duration_cast<std::chrono::milliseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

/// printf-style log line to stderr, newline appended, written with one fputs.
///
/// stderr because stdout carries only the `listening host:port` line the
/// smoke test reads for the port. One write because httplib handles requests
/// on a thread pool and split writes interleave. stderr is unbuffered, so no
/// fflush. Lines over kMax are truncated.
template <class... Args>
void log_line(const char* fmt, Args... args) {
  constexpr size_t kMax = 512;
  char buf[kMax];
  const int n = std::snprintf(buf, kMax - 1, fmt, args...);
  if (n < 0) return;
  size_t len = static_cast<size_t>(n);
  if (len > kMax - 2) len = kMax - 2;
  buf[len] = '\n';
  buf[len + 1] = '\0';
  std::fputs(buf, stderr);
}

/// Timing of one generation: start, first token, end.
///
/// ttft and decode rate are reported separately: prefill and decode have
/// different bottlenecks (see the time breakdown from --profile) and a single
/// average tok/s hides the half being optimised.
struct GenTiming {
  int64_t start_ms = now_ms();
  int64_t first_token_ms = 0;  ///< 0 means no token was generated
  int64_t end_ms = 0;

  void mark_first_token() {
    if (first_token_ms == 0) first_token_ms = now_ms();
  }
  int64_t ttft_ms() const {
    return first_token_ms == 0 ? 0 : first_token_ms - start_ms;
  }
  int64_t total_ms() const { return end_ms - start_ms; }
  /// Decode rate after the first token (tok/s). Returns 0 with fewer than two
  /// tokens or under 1ms of span; such a sample is noise.
  double decode_tok_s(size_t generated) const {
    const int64_t span = end_ms - first_token_ms;
    if (first_token_ms == 0 || generated < 2 || span <= 0) return 0.0;
    return static_cast<double>(generated - 1) * 1000.0 / static_cast<double>(span);
  }
};

/// Two generate calls on the same session must not run concurrently;
/// engine.h gives no guarantee, so the caller must prevent it. cpp-httplib
/// serves requests on a thread pool (default max(8, hardware_concurrency()-1))
/// and session_id_for() hashes only the first user message, so unrelated
/// conversations that start alike ("hi", a shared greeting, a load test
/// replaying one request) collide on a SessionId. reference holds a global
/// lock and ignores SessionId, but a student engine reusing prefixes across
/// requests would hit real UB. A per-session mutex enforces the contract in
/// the shell so the engine need not.
class SessionLocks {
 public:
  /// Returns (creating if needed) the shared_ptr mutex for session. The map
  /// itself is locked because request threads call this concurrently; the
  /// per-session critical sections (generate calls) do not block each other.
  std::shared_ptr<std::mutex> get(SessionId session) {
    std::lock_guard<std::mutex> guard(map_mu_);
    auto& slot = locks_[session];
    if (!slot) slot = std::make_shared<std::mutex>();
    return slot;
  }

 private:
  std::mutex map_mu_;
  std::unordered_map<SessionId, std::shared_ptr<std::mutex>> locks_;
};

}  // namespace

int main(int argc, char** argv) {
  std::string model_path, host = "127.0.0.1", tokenizer_path;
  int port = 8080;
  size_t n_threads = 1, max_tokens = 512;

  for (int i = 1; i < argc; ++i) {
    const std::string flag = argv[i];
    if (i + 1 < argc && flag == "--model") model_path = argv[++i];
    else if (i + 1 < argc && flag == "--tokenizer") tokenizer_path = argv[++i];
    else if (i + 1 < argc && flag == "--port") port = std::atoi(argv[++i]);
    else if (i + 1 < argc && flag == "--host") host = argv[++i];
    else if (i + 1 < argc && flag == "--threads") n_threads = std::atoi(argv[++i]);
    else if (i + 1 < argc && flag == "--max-tokens") max_tokens = std::atoi(argv[++i]);
    else {
      std::fprintf(stderr,
                   "usage: nanoinferd --model <tiny:SEED|path.bin> "
                   "[--tokenizer path.bin] [--host H] [--port N] "
                   "[--threads N] [--max-tokens N]\n");
      return 2;
    }
  }
  if (model_path.empty()) {
    std::fprintf(stderr, "nanoinferd: --model is required\n");
    return 2;
  }

  // tiny:SEED is generated on the spot; otherwise load a NIM1 file. Same for
  // the tokenizer.
  const int64_t load_start_ms = now_ms();
  ModelWeights weights;
  Tokenizer tokenizer;
  if (model_path.starts_with("tiny:")) {
    const uint64_t seed = std::strtoull(model_path.c_str() + 5, nullptr, 10);
    weights = make_tiny_weights(seed);
    auto tok = Tokenizer::make_tiny();
    if (!tok) {
      std::fprintf(stderr, "nanoinferd: cannot load the tiny tokenizer "
                           "(nanoinfer/data/tiny-tokenizer.bin)\n");
      return 1;
    }
    tokenizer = std::move(*tok);
  } else {
    // Check --tokenizer before reading 1.2GB of weights.
    if (tokenizer_path.empty()) {
      std::fprintf(stderr, "nanoinferd: --tokenizer is required for .bin models\n");
      return 2;
    }
    auto loaded = load_model(model_path);
    if (!loaded) {
      std::fprintf(stderr, "nanoinferd: cannot load model %s\n", model_path.c_str());
      return 1;
    }
    weights = std::move(*loaded);
    auto tok = Tokenizer::load(tokenizer_path);
    if (!tok) {
      std::fprintf(stderr, "nanoinferd: cannot load tokenizer %s\n",
                   tokenizer_path.c_str());
      return 1;
    }
    tokenizer = std::move(*tok);
  }

  EngineConfig cfg;
  cfg.n_threads = n_threads;
  auto engine = make_engine(weights, cfg);
  log_line("nanoinferd: model=%s threads=%zu max_tokens=%zu load=%lldms",
           model_path.c_str(), n_threads, max_tokens,
           static_cast<long long>(now_ms() - load_start_ms));

  std::atomic<uint64_t> req_counter{0};
  SessionLocks session_locks;
  httplib::Server srv;

  srv.Post("/v1/chat/completions", [&](const httplib::Request& http_req,
                                       httplib::Response& res) {
    const auto parsed = parse_chat_request(http_req.body);
    if (!parsed) {
      log_line("bad-request: cannot parse body (%zu bytes)", http_req.body.size());
      res.status = 400;
      res.set_content(R"({"error":{"message":"invalid request body"}})",
                      "application/json");
      return;
    }
    const ChatRequest& req = *parsed;
    const std::string id =
        "chatcmpl-" + std::to_string(req_counter.fetch_add(1));
    const int64_t created = now_seconds();
    const SessionId session = session_id_for(req.messages);

    const std::string prompt =
        render_chatml(req.messages, req.tools_json, /*add_generation_prompt=*/true);
    const std::vector<Token> tokens = tokenizer.encode(prompt);
    GenOptions opts;
    opts.max_tokens = max_tokens;
    // The boundary between "hit the cap" and "hit EOS" is this number, not
    // opts.max_tokens. engine.h generate() stops with ok at max_seq_len too,
    // i.e. with min(max_tokens, max_seq_len - prompt.size()) tokens
    // generated; judging by max_tokens would misreport it as "stop". A
    // prompt already over the limit makes generate return InvalidArgument
    // before finish_reason matters, so only underflow needs guarding here.
    const size_t room = tokens.size() < size_t(weights.cfg.max_seq_len)
                            ? size_t(weights.cfg.max_seq_len) - tokens.size()
                            : 0;
    const size_t gen_cap = std::min(opts.max_tokens, room);

    // engine.h generate(): concurrent generate on one SessionId is UB; take the
    // per-session lock to serialise colliding requests (see SessionLocks).
    const std::shared_ptr<std::mutex> session_mu = session_locks.get(session);

    // Log on receipt, not after generation: a real-model prefill takes
    // seconds and silence looks like a hung server.
    log_line("%s recv msgs=%zu prompt=%zu stream=%d session=%016llx",
             id.c_str(), req.messages.size(), tokens.size(),
             req.stream ? 1 : 0, static_cast<unsigned long long>(session));

    if (!req.stream) {
      GenTiming timing;
      std::vector<Token> generated;
      CallbackSink sink([&](Token t) {
        timing.mark_first_token();
        generated.push_back(t);
        return true;
      });
      Result<void> ok;
      {
        std::lock_guard<std::mutex> lock(*session_mu);
        ok = engine->generate(session, tokens, opts, sink);
      }
      timing.end_ms = now_ms();
      if (!ok) {
        log_line("%s error generation failed", id.c_str());
        res.status = 400;
        res.set_content(R"({"error":{"message":"generation failed"}})",
                        "application/json");
        return;
      }
      // decode() returns raw bytes that may contain invalid or incomplete
      // UTF-8 (routine with random tiny weights, see Utf8Sanitizer). Sanitise
      // before parse_model_output / chat_completion_json or
      // nlohmann::json::dump() throws.
      Utf8Sanitizer utf8;
      std::string text = utf8.push(tokenizer.decode(generated));
      text += utf8.flush();
      AssistantMessage msg = parse_model_output(text);
      for (size_t i = 0; i < msg.tool_calls.size(); ++i)
        msg.tool_calls[i].id = "call_" + std::to_string(i) + "_" + id;

      // finish_reason (same rule as the streaming path below):
      // tool_calls if any were produced; else length if generated.size() ==
      // gen_cap (cap hit, not EOS); else stop.
      const char* finish_reason = "stop";
      if (!msg.tool_calls.empty()) finish_reason = "tool_calls";
      else if (gen_cap > 0 && generated.size() == gen_cap)
        finish_reason = "length";

      log_line("%s done gen=%zu tools=%zu ttft=%lldms total=%lldms "
               "decode=%.1ftok/s finish=%s",
               id.c_str(), generated.size(), msg.tool_calls.size(),
               static_cast<long long>(timing.ttft_ms()),
               static_cast<long long>(timing.total_ms()),
               timing.decode_tok_s(generated.size()), finish_reason);

      res.set_content(chat_completion_json(msg, Usage{tokens.size(),
                                                      generated.size()},
                                           req.model, id, created,
                                           finish_reason),
                      "application/json");
      return;
    }

    // Streaming: generate synchronously inside httplib's chunked provider,
    // writing frames as tokens arrive.
    //
    // http_req and parsed are destroyed before the provider runs, so
    // everything used must be captured by value (model / tokens / id /
    // created / session / opts / gen_cap / session_mu; the shared_ptr exists
    // so the lock outlives this handler). Only engine and tokenizer are
    // captured by reference; they live until main returns.
    const std::string model = req.model;
    res.set_chunked_content_provider(
        "text/event-stream",
        [&engine, &tokenizer, id, created, session, tokens, opts, gen_cap, model,
         session_mu](size_t, httplib::DataSink& out) {
          StreamFilter filter;
          Utf8Sanitizer utf8;  // sanitises per-token raw bytes, see class comment
          size_t generated = 0;
          // Timing starts when the provider runs, not at request receipt;
          // the handler return and response headers in between would inflate
          // ttft.
          GenTiming timing;

          CallbackSink sink([&](Token t) {
            timing.mark_first_token();
            ++generated;
            const std::string piece = tokenizer.decode({&t, 1});
            const std::string visible = filter.push(utf8.push(piece));
            if (!visible.empty()) {
              const std::string frame =
                  sse_content_delta(visible, model, id, created);
              out.write(frame.data(), frame.size());
            }
            return true;
          });

          Result<void> ok;
          {
            // engine.h generate(): concurrent generate on one session is UB, see
            // SessionLocks.
            std::lock_guard<std::mutex> lock(*session_mu);
            ok = engine->generate(session, tokens, opts, sink);
          }
          timing.end_ms = now_ms();
          if (!ok) {
            log_line("%s error generation failed (gen=%zu)", id.c_str(), generated);
            // Mid-generation failure: the HTTP status is already sent, so
            // emit an error frame and nothing else (no fake normal ending).
            const std::string frame = sse_error("generation failed");
            out.write(frame.data(), frame.size());
            static constexpr std::string_view kDone = "data: [DONE]\n\n";
            out.write(kDone.data(), kDone.size());
            out.done();
            return true;
          }

          // utf8.flush() replaces the incomplete tail bytes, then goes through
          // filter as usual (it may sit right next to </tool_call>).
          const std::string tail = filter.push(utf8.flush()) + filter.flush();
          if (!tail.empty()) {
            const std::string frame = sse_content_delta(tail, model, id, created);
            out.write(frame.data(), frame.size());
          }
          AssistantMessage msg =
              parse_model_output(filter.buffered_tool_text());
          for (size_t i = 0; i < msg.tool_calls.size(); ++i)
            msg.tool_calls[i].id = "call_" + std::to_string(i) + "_" + id;
          if (!msg.tool_calls.empty()) {
            const std::string frame =
                sse_tool_calls_delta(msg.tool_calls, model, id, created);
            out.write(frame.data(), frame.size());
          }

          // finish_reason: tool_calls if any were produced; else
          // length if generated == gen_cap (the sink never returns false, so
          // only EOS or the cap ends generation early and only this count
          // tells them apart); else stop.
          const char* finish_reason = "stop";
          if (!msg.tool_calls.empty()) finish_reason = "tool_calls";
          else if (gen_cap > 0 && generated == gen_cap)
            finish_reason = "length";

          log_line("%s done gen=%zu tools=%zu ttft=%lldms total=%lldms "
                   "decode=%.1ftok/s finish=%s",
                   id.c_str(), generated, msg.tool_calls.size(),
                   static_cast<long long>(timing.ttft_ms()),
                   static_cast<long long>(timing.total_ms()),
                   timing.decode_tok_s(generated), finish_reason);

          const std::string fin = sse_final(Usage{tokens.size(), generated},
                                            finish_reason, model, id, created);
          out.write(fin.data(), fin.size());
          out.done();
          return true;
        });
  });

  srv.Get("/v1/models", [&](const httplib::Request&, httplib::Response& res) {
    res.set_content(R"({"object":"list","data":[]})", "application/json");
  });

  // Port 0 lets the kernel pick; the actual port is printed to stdout for
  // test scripts.
  //
  // In the vendored httplib, bind_to_port returns a bool, not the port; only
  // bind_to_any_port returns the kernel's choice. port == 0 must use the
  // latter or bound silently becomes 0/1 via bool->int.
  const int bound = (port == 0) ? srv.bind_to_any_port(host.c_str())
                                : (srv.bind_to_port(host.c_str(), port) ? port : -1);
  if (bound <= 0) {
    std::fprintf(stderr, "nanoinferd: cannot bind %s:%d\n", host.c_str(), port);
    return 1;
  }
  std::printf("listening %s:%d\n", host.c_str(), bound);
  std::fflush(stdout);
  srv.listen_after_bind();
  return 0;
}
