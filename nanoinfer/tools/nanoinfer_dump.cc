// Runs one prompt and prints the generated token at each position as text.
// The prompt is given as token ids, not text: this tool skips the tokenizer so
// a divergence can only come from the engine.
// ref and student are built separately; feeding both dumps to nanoinfer_diff
// locates the first step where they differ.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "nanoinfer/engine.h"
#include "nanoinfer/model.h"

namespace {

using namespace nanoinfer;

/// Prints `pos token` per token; pos counts generated tokens from 0 (prompt
/// excluded).
class PrintSink final : public TokenSink {
 public:
  bool on_token(Token t) override {
    std::printf("%zu %u\n", pos_++, t);
    return true;
  }

 private:
  size_t pos_ = 0;
};

/// Parses "3,17,99,4" into a token list. The ids are a prompt that already went
/// through the tokenizer. Returns an empty list on an empty string, an empty
/// field, or a non-digit character, rather than silently reading "3,,4" as
/// "3,4" and producing a misleading dump.
std::vector<Token> parse_token_ids(std::string_view s) {
  std::vector<Token> out;
  size_t start = 0;
  while (start <= s.size()) {
    const size_t comma = s.find(',', start);
    const std::string_view field = s.substr(
        start,
        comma == std::string_view::npos ? std::string_view::npos : comma - start);
    if (field.empty()) return {};
    const std::string text(field);
    char* end = nullptr;
    const unsigned long v = std::strtoul(text.c_str(), &end, 10);
    if (end == nullptr || *end != '\0') return {};
    out.push_back(Token(v));
    if (comma == std::string_view::npos) break;
    start = comma + 1;
  }
  return out;
}

/// Weights per the --model spelling: "tiny:<seed>" is generated on the spot,
/// anything else is loaded as a .bin path. Same convention as the first
/// fixture column of test_provided_engine.cc.
Result<ModelWeights> weights_for(std::string_view model) {
  constexpr std::string_view kTinyPrefix = "tiny:";
  if (model.starts_with(kTinyPrefix)) {
    const std::string seed(model.substr(kTinyPrefix.size()));
    return make_tiny_weights(std::strtoull(seed.c_str(), nullptr, 10));
  }
  return load_model(std::string(model));
}

constexpr std::string_view kUsage =
    "usage: nanoinfer_dump --model <tiny:SEED|path.bin> --prompt <id,id,...> "
    "[--n N]\n"
    "  prints one `pos token` per line; pos counts generated tokens from 0 (prompt excluded).\n";

}  // namespace

int main(int argc, char** argv) {
  std::string_view model;
  std::string_view prompt_spec;
  size_t n = 32;

  for (int i = 1; i < argc; i += 2) {
    if (i + 1 >= argc) {
      std::fputs(kUsage.data(), stderr);
      return 2;
    }
    const std::string_view flag = argv[i];
    if (flag == "--model") {
      model = argv[i + 1];
    } else if (flag == "--prompt") {
      prompt_spec = argv[i + 1];
    } else if (flag == "--n") {
      n = std::strtoull(argv[i + 1], nullptr, 10);
    } else {
      std::fputs(kUsage.data(), stderr);
      return 2;
    }
  }
  if (model.empty() || prompt_spec.empty()) {
    std::fputs(kUsage.data(), stderr);
    return 2;
  }

  const std::vector<Token> prompt = parse_token_ids(prompt_spec);
  if (prompt.empty()) {
    std::fprintf(stderr, "failed to parse --prompt: %s\n", std::string(prompt_spec).c_str());
    return 2;
  }

  Result<ModelWeights> w = weights_for(model);
  if (!w) {
    std::fprintf(stderr, "failed to load model: %s\n", std::string(model).c_str());
    return 1;
  }

  std::unique_ptr<Engine> engine = make_engine(std::move(*w), EngineConfig{});
  PrintSink sink;
  GenOptions opts;
  opts.max_tokens = n;
  const Result<void> r = engine->generate(1, prompt, opts, sink);
  if (!r) {
    std::fputs("generate returned an error (empty prompt / id out of range / longer than max_seq_len?)\n",
               stderr);
    return 1;
  }
  return 0;
}
