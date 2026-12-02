// bench the inference engine. Each of three scenarios prints a few metric
// lines.
//
// Output format (shared with profile lines, so report.py needs one parser):
//   <scenario> <metric> <value>
// Units live in the metric name (_s / _ms / tok_s / _tokens), not in a column.
//
// Profile tags are nested: phase.* wraps forward(), which holds the six
// operator tags, so a phase's time already contains the operators' time.
// Report one layer per scenario, never both in one table:
// decode -> the six operator tags, agent -> phase.*.
#include <sys/resource.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "agent_trace.h"
#include "nanoinfer/engine.h"
#include "nanoinfer/model.h"
#include "nanoinfer/profile.h"
#include "nanoinfer/tokenizer.h"

namespace {

using namespace nanoinfer;
using bench::AgentTrace;
using bench::load_agent_trace;

/// Keeps OpenMP worker threads spinning between parallel regions instead of
/// sleeping; a decode step has ~30 short regions and the wake-ups otherwise
/// dominate. Must run before the engine's first region.
///
/// The thread count itself is not set here: it is passed as
/// EngineConfig::n_threads and the engine puts it on its `#pragma omp`
/// (engine.h). report.py exports OMP_THREAD_LIMIT=N before running bench.
void set_openmp_wait_policy() {
  setenv("OMP_WAIT_POLICY", "active", /*overwrite=*/0);
}

/// Prints the first output line: thread count and whether OpenMP was compiled
/// in. The top cause of "I added the pragma but nothing got faster" is OpenMP
/// not being enabled, and this line makes that visible.
///
/// The leading `#` makes report.py / ablation.py skip it.
void emit_run_header(size_t n_threads) {
#ifdef _OPENMP
  constexpr std::string_view kOpenMP = "on";
#else
  constexpr std::string_view kOpenMP = "off";
#endif
  std::printf("# threads=%zu openmp=%s\n", n_threads, kOpenMP.data());
}

/// Counts the tokens handed over without keeping them; bench does not care
/// what was generated.
class CountingSink final : public TokenSink {
 public:
  bool on_token(Token) override {
    ++count;
    return true;
  }
  size_t count = 0;
};

/// Prints one metric line, four decimals.
void emit(std::string_view scenario, std::string_view metric, double value) {
  std::printf("%-8.*s %-24.*s %.4f\n", int(scenario.size()), scenario.data(),
              int(metric.size()), metric.data(), value);
}

/// Exits the process when a generate() call failed, so a broken engine never
/// prints a plausible-looking zero.
void check_generate(const Result<void>& r, std::string_view scenario) {
  if (r) return;
  std::fprintf(stderr, "%.*s: generate() failed\n", int(scenario.size()),
               scenario.data());
  std::exit(1);
}

/// Current time in seconds.
double now_s() {
  return std::chrono::duration<double>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

/// Weights per the --model spelling: "tiny:<seed>" is generated on the spot,
/// anything else is loaded as a .bin path.
Result<ModelWeights> weights_for(std::string_view model) {
  constexpr std::string_view kTinyPrefix = "tiny:";
  if (model.starts_with(kTinyPrefix)) {
    const std::string seed(model.substr(kTinyPrefix.size()));
    return make_tiny_weights(std::strtoull(seed.c_str(), nullptr, 10));
  }
  return load_model(std::string(model));
}

/// Bytes held by the weights: element count of all bf16 tensors x 2.
/// Tied embeddings share memory with lm_head, so it counts once.
size_t model_weight_bytes(const ModelWeights& w) {
  size_t n = w.embed.size() + w.final_norm.size();
  if (!w.cfg.tied_embeddings) n += w.lm_head.size();
  for (const LayerWeights& l : w.layers)
    n += l.input_norm.size() + l.q.size() + l.k.size() + l.v.size() +
         l.q_norm.size() + l.k_norm.size() + l.o.size() +
         l.post_attn_norm.size() + l.gate.size() + l.up.size() + l.down.size();
  return n * sizeof(uint16_t);
}

/// Builds a synthetic prompt within the vocab bound. decode and prefill only
/// care about length and shape; real text is for the agent scenario, which
/// replays a recorded trace.
std::vector<Token> synthetic_prompt(const ModelConfig& c, size_t len) {
  std::vector<Token> p(len);
  const uint32_t span = c.vocab_size > 1 ? c.vocab_size - 1 : 1;
  for (size_t i = 0; i < len; ++i) p[i] = Token(i % span);
  return p;
}


/// Prints one group of profile tags as `profile.<tag>` metric lines.
/// Empty prefix is the six-operator group; "phase." the prefill/decode group.
void emit_profile(std::string_view scenario, std::string_view prefix) {
  for (const auto& [tag, pct] : profile::report(prefix))
    emit(scenario, "profile." + tag, pct);
}

/// decode scenario: 64-token prompt, generate 512, measuring steady-state
/// token rate. reference streams the whole weights through a per-token GEMV
/// each step, so the time per token is dominated by reading weights from
/// memory rather than by arithmetic.
void run_decode(const ModelWeights& w, const EngineConfig& cfg, bool profile,
                size_t scale) {
  auto engine = make_engine(w, cfg);
  const std::vector<Token> prompt = synthetic_prompt(w.cfg, 64);
  const size_t want = 512 / scale;

  profile::reset();
  const double t0 = now_s();
  CountingSink sink;
  GenOptions opts;
  opts.max_tokens = want;
  check_generate(engine->generate(1, prompt, opts, sink), "decode");
  const double elapsed = now_s() - t0;

  emit("decode", "gen_tokens", double(sink.count));
  emit("decode", "total_s", elapsed);
  emit("decode", "tok_s", double(sink.count) / elapsed);
  if (profile) emit_profile("decode", "");  // the six-operator group, sums to ~100
}

/// prefill scenario: long prompt, generate 1 token, measuring TTFT.
/// reference feeds thousands of positions through per-token GEMV, which is
/// what batched prefill (GEMV -> GEMM) would show significant improvements.
void run_prefill(const ModelWeights& w, const EngineConfig& cfg, bool profile,
                 size_t scale) {
  auto engine = make_engine(w, cfg);
  const size_t len =
      std::min<size_t>(4096 / scale, size_t(w.cfg.max_seq_len) - 1);
  const std::vector<Token> prompt = synthetic_prompt(w.cfg, len);

  profile::reset();
  const double t0 = now_s();
  CountingSink sink;
  GenOptions opts;
  opts.max_tokens = 1;
  check_generate(engine->generate(1, prompt, opts, sink), "prefill");
  const double elapsed = now_s() - t0;

  emit("prefill", "prompt_tokens", double(len));
  emit("prefill", "ttft_ms", elapsed * 1000.0);
  if (profile) emit_profile("prefill", "");
}

/// agent scenario: replays a recorded 8-turn real nanoCoder conversation,
/// resending the full history every turn.
///
/// reference prefills the whole history from scratch each turn; this scenario
/// is where cross-request prefix reuse pays off.
///
/// History length scales with the model's max_seq_len, because tiny models
/// have a much smaller context window than the real model.
void run_agent(const ModelWeights& w, const EngineConfig& cfg,
               const Tokenizer& tok, const std::string& trace_path,
               bool profile, size_t scale) {
  const Result<AgentTrace> trace = load_agent_trace(trace_path);
  if (!trace) {
    std::fprintf(stderr, "failed to read trace: %s\n", trace_path.c_str());
    std::exit(1);
  }
  // Per-turn growth: how many tokens each turn adds to the prompt.
  //
  // The trace is one recorded file, but it has to run on two models whose
  // windows differ by ~10x (tiny is 4096, a real Qwen3 is tens of thousands),
  // so each turn's prompt is cut to fit instead of fed whole:
  //   0.9  leaves room for the 64 tokens every turn generates.
  //   750  caps the real model: an even split there is thousands of tokens per
  //        turn, and eight such turns take far too long for a bench run.
  const size_t turns = trace->turn_ends.size();
  const size_t growth =
      std::min<size_t>(750, size_t(double(w.cfg.max_seq_len) * 0.9 /
                                   double(turns ? turns : 1))) / scale;
  const size_t gen_cap = 64 / scale;

  // Prompts are encoded up front: the tokenizer is not under test, so it stays
  // out of every timer. Turn `turn` is the history text encoded and truncated
  // to (turn+1)*growth tokens. Truncation keeps every turn a strict prefix
  // extension of the previous one, which the prefix-reuse accounting needs.
  // Empty prompts are dropped, so `turns` below counts what actually ran.
  std::vector<std::vector<Token>> prompts;
  for (size_t turn = 0; turn < turns; ++turn) {
    std::vector<Token> prompt = tok.encode(trace->text_upto(turn));
    prompt.resize(std::min(prompt.size(), (turn + 1) * growth));
    if (!prompt.empty()) prompts.push_back(std::move(prompt));
  }

  auto engine = make_engine(w, cfg);
  profile::reset();
  const double t0 = now_s();
  double first_turn_s = 0.0, last_turn_s = 0.0;
  // Prefill accounting: how much of the re-fed history is repeated work, i.e.
  // the prefix-reuse opportunity. Counted here rather than in the engine, so
  // ref and student report the same number.
  size_t prefill_total = 0, prefill_new = 0, prev_prompt = 0;
  for (const std::vector<Token>& prompt : prompts) {
    prefill_total += prompt.size();
    prefill_new += prompt.size() - std::min(prev_prompt, prompt.size());
    prev_prompt = prompt.size();

    const double ts = now_s();
    CountingSink sink;
    GenOptions opts;
    opts.max_tokens = gen_cap;
    check_generate(engine->generate(1, prompt, opts, sink), "agent");
    const double dt = now_s() - ts;
    if (first_turn_s == 0.0) first_turn_s = dt;
    last_turn_s = dt;
  }
  const double elapsed = now_s() - t0;
  const size_t first_prompt = prompts.empty() ? 0 : prompts.front().size();
  const size_t last_prompt = prompts.empty() ? 0 : prompts.back().size();

  emit("agent", "turns", double(prompts.size()));
  emit("agent", "turn_growth_tokens", double(growth));
  emit("agent", "first_prompt_tokens", double(first_prompt));
  emit("agent", "last_prompt_tokens", double(last_prompt));
  emit("agent", "first_turn_s", first_turn_s);
  emit("agent", "last_turn_s", last_turn_s);
  emit("agent", "total_s", elapsed);
  emit("agent", "prefill_tokens_total", double(prefill_total));
  emit("agent", "prefill_tokens_new", double(prefill_new));
  emit("agent", "prefill_tokens_repeated", double(prefill_total - prefill_new));
  if (prefill_total)
    emit("agent", "prefill_repeat_pct",
         100.0 * double(prefill_total - prefill_new) / double(prefill_total));
  if (profile) emit_profile("agent", "phase.");  // the prefill/decode group
}


/// The agent scenario needs a tokenizer to turn trace text into tokens.
/// tiny uses make_tiny -- the seed in tiny:<seed> picks the weights only, the
/// tokenizer is the same either way; a real model uses the
/// qwen3-tokenizer.bin next to it.
Result<Tokenizer> tokenizer_for(std::string_view model) {
  constexpr std::string_view kTinyPrefix = "tiny:";
  if (model.starts_with(kTinyPrefix)) return Tokenizer::make_tiny();
  const std::string path(model);
  const size_t slash = path.find_last_of('/');
  const std::string dir = slash == std::string::npos ? "." : path.substr(0, slash);
  return Tokenizer::load(dir + "/qwen3-tokenizer.bin");
}

/// Machine profile. Not part of the ratio; passed through to the leaderboard
///
/// rss_minus_weights_mb is peak RSS minus the resident weights: the real
/// model's 1.2 GB mmap would drown the engine's own footprint, and only after
/// subtracting it can KV retention and eviction be seen.
void emit_env(const ModelWeights& w) {
  rusage ru{};
  getrusage(RUSAGE_SELF, &ru);
  // ru_maxrss is bytes on macOS, KB on Linux.
#ifdef __APPLE__
  const double peak_mb = double(ru.ru_maxrss) / (1024.0 * 1024.0);
#else
  const double peak_mb = double(ru.ru_maxrss) / 1024.0;
#endif
  const double weights_mb = double(model_weight_bytes(w)) / (1024.0 * 1024.0);
  emit("env", "cores", double(std::thread::hardware_concurrency()));
  emit("env", "peak_rss_mb", peak_mb);
  emit("env", "weights_mb", weights_mb);
  emit("env", "rss_minus_weights_mb", std::max(0.0, peak_mb - weights_mb));
}

constexpr std::string_view kUsage =
    "usage: bench --scenario <agent|prefill|decode> "
    "--model <tiny:SEED|path.bin>\n"
    "             [--profile] [--kv-budget BYTES] [--quick] [--trace PATH]\n"
    "             [--threads N]\n"
    "  --quick    shrink each scenario's token counts 10x, for the ctest smoke.\n"
    "  --threads  threads for the engine. Default 1. Goes to\n"
    "             EngineConfig::n_threads; changes speed only, never a token.\n";

}  // namespace

int main(int argc, char** argv) {
  std::string_view scenario;
  std::string_view model;
  bool profile = false;
  size_t kv_budget = 0;
  size_t n_threads = 1;
  size_t scale = 1;
  std::string trace_path = NANOINFER_BENCH_TRACE;

  for (int i = 1; i < argc; ++i) {
    const std::string_view flag = argv[i];
    if (flag == "--profile") {
      profile = true;
    } else if (flag == "--quick") {
      scale = 10;
    } else if (i + 1 < argc && flag == "--scenario") {
      scenario = argv[++i];
    } else if (i + 1 < argc && flag == "--model") {
      model = argv[++i];
    } else if (i + 1 < argc && flag == "--trace") {
      trace_path = argv[++i];
    } else if (i + 1 < argc && flag == "--kv-budget") {
      kv_budget = std::strtoull(argv[++i], nullptr, 10);
    } else if (i + 1 < argc && flag == "--threads") {
      n_threads = std::strtoull(argv[++i], nullptr, 10);
    } else {
      std::fputs(kUsage.data(), stderr);
      return 2;
    }
  }
  if (scenario.empty() || model.empty()) {
    std::fputs(kUsage.data(), stderr);
    return 2;
  }
  if (n_threads == 0) n_threads = 1;  // treat --threads 0 as 1; 0 is undefined for OpenMP
  set_openmp_wait_policy();
  emit_run_header(n_threads);

  Result<ModelWeights> w = weights_for(model);
  if (!w) {
    std::fprintf(stderr, "failed to load model: %s\n", std::string(model).c_str());
    return 1;
  }
  EngineConfig cfg;
  cfg.kv_budget_bytes = kv_budget;
  cfg.n_threads = n_threads;

  if (scenario == "agent") {
    Result<Tokenizer> tok = tokenizer_for(model);
    if (!tok) {
      std::fputs("failed to load tokenizer (a real model needs qwen3-tokenizer.bin "
                 "next to the .bin)\n", stderr);
      return 1;
    }
    run_agent(*w, cfg, *tok, trace_path, profile, scale);
  } else if (scenario == "decode") {
    run_decode(*w, cfg, profile, scale);
  } else if (scenario == "prefill") {
    run_prefill(*w, cfg, profile, scale);
  } else {
    std::fprintf(stderr, "unknown scenario: %s\n", std::string(scenario).c_str());
    std::fputs(kUsage.data(), stderr);
    return 2;
  }
  emit_env(*w);
  return 0;
}
