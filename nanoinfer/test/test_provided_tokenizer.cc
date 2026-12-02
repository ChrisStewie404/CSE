// Tokenizer checks. The tiny tokenizer is always available; cases needing the
// real Qwen3 tokenizer.bin SKIP when it is missing: a checkout without it must
// still pass.
#include <gtest/gtest.h>

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>

#include "nanoinfer/tokenizer.h"

using namespace nanoinfer;

namespace {
std::filesystem::path data_dir() { return std::filesystem::path(NANOINFER_TEST_DATA_DIR); }
std::filesystem::path qwen_tokenizer() { return data_dir() / "qwen3-tokenizer.bin"; }
}  // namespace

// Tokenizer::make_tiny: the shipped vocabulary loads, and two loads agree;
// vocab_size matches tiny_config.
TEST(Provided, MakeTinyTokenizerIsDeterministic) {
  Result<Tokenizer> a = Tokenizer::make_tiny();
  Result<Tokenizer> b = Tokenizer::make_tiny();
  ASSERT_TRUE(a.has_value()) << "nanoinfer/data/tiny-tokenizer.bin should ship with the repo";
  ASSERT_TRUE(b.has_value());
  EXPECT_EQ(a->vocab_size(), 2048u);
  EXPECT_EQ(a->encode("hello world"), b->encode("hello world"));
}

// Tokenizer::make_tiny: the shipped merges are trained (tools/make_tiny_tokenizer.cc),
// so they must actually fire on ordinary text. They used to be random pairs of
// ids, which spelled byte strings no real text contains -- encode then returned
// one token per byte and tiny's sequences were several times longer than the
// real tokenizer's.
TEST(Provided, MakeTinyTokenizerCompressesRealText) {
  Result<Tokenizer> t = Tokenizer::make_tiny();
  ASSERT_TRUE(t.has_value());
  constexpr std::string_view kEnglish =
      "The engine holds the KV cache for every layer and reuses the prefix it "
      "already computed, so a second request that repeats the same prompt only "
      "prefills the tokens that are new.";
  EXPECT_LT(t->encode(kEnglish).size(), kEnglish.size() / 2)
      << "learned merges should at least halve English prose";
}

// Tokenizer::decode: decode(encode(text)) must return text (byte-level BPE is lossless).
TEST(Provided, TinyTokenizerRoundTripsText) {
  Result<Tokenizer> t = Tokenizer::make_tiny();
  ASSERT_TRUE(t.has_value());
  for (std::string_view text :
       {"hello world", "  leading spaces", "line1\nline2\n", "a1b2c3",
        "标点，符号。", "", "\t\t"}) {
    std::vector<uint32_t> ids = t->encode(text);
    EXPECT_EQ(t->decode(ids), text) << "text=[" << text << "]";
  }
}

// Tokenizer::encode: every id must be inside the vocab; an out-of-range id
// indexes lm_head out of bounds.
TEST(Provided, TinyTokenizerEmitsInRangeIds) {
  Result<Tokenizer> t = Tokenizer::make_tiny();
  ASSERT_TRUE(t.has_value());
  for (uint32_t id : t->encode("The quick brown fox jumps over 42 lazy dogs."))
    EXPECT_LT(id, t->vocab_size());
}

// Tokenizer::load: the real Qwen3 tokenizer.bin loads and vocab size matches config.
TEST(Provided, LoadQwen3Tokenizer) {
  if (!std::filesystem::exists(qwen_tokenizer()))
    GTEST_SKIP() << "run nanoinfer/tools/export.py first";
  Result<Tokenizer> t = Tokenizer::load(qwen_tokenizer().string());
  ASSERT_TRUE(t.has_value());
  EXPECT_EQ(t->vocab_size(), 151936u);
  EXPECT_EQ(t->id_for_special("<|im_start|>").value_or(0), 151644u);
  EXPECT_EQ(t->id_for_special("<|im_end|>").value_or(0), 151645u);
  EXPECT_EQ(t->id_for_special("<|endoftext|>").value_or(0), 151643u);
}

// Tokenizer::encode: must match the HF-produced oracle id for id. This is the
// only meaningful correctness check; a self round trip proves nothing about
// the segmentation.
TEST(Provided, Qwen3TokenizerMatchesHuggingFaceOracle) {
  if (!std::filesystem::exists(qwen_tokenizer()))
    GTEST_SKIP() << "run nanoinfer/tools/export.py first";
  std::ifstream oracle(data_dir() / "tokenizer_oracle.txt");
  ASSERT_TRUE(oracle.is_open()) << "missing test/data/tokenizer_oracle.txt";

  Result<Tokenizer> t = Tokenizer::load(qwen_tokenizer().string());
  ASSERT_TRUE(t.has_value());

  // Per line: <space-separated ids> TAB <text, with \n and \\ escaped>
  std::string line;
  int checked = 0;
  while (std::getline(oracle, line)) {
    if (line.empty() || line[0] == '#') continue;
    size_t tab = line.find('\t');
    ASSERT_NE(tab, std::string::npos) << line;
    std::vector<uint32_t> want;
    std::istringstream ids(line.substr(0, tab));
    for (uint32_t id; ids >> id;) want.push_back(id);

    std::string text;  // unescape
    const std::string raw = line.substr(tab + 1);
    for (size_t i = 0; i < raw.size(); ++i) {
      if (raw[i] != '\\') { text += raw[i]; continue; }
      switch (raw[++i]) {
        case 'n': text += '\n'; break;
        case 't': text += '\t'; break;
        case 'r': text += '\r'; break;
        default:  text += raw[i]; break;
      }
    }
    EXPECT_EQ(t->encode(text), want) << "text=[" << raw << "]";
    ++checked;
  }
  EXPECT_GT(checked, 20) << "oracle file suspiciously small";
}

// A valid NIT1 file may have 0 merges / 0 specials (the real Qwen3 has all
// five counts non-zero, so this path is otherwise never exercised). load
// accepts it: each section's loop simply runs zero times. Pinned here.
TEST(Provided, TokenizerLoadsFileWithZeroMergesAndSpecials) {
  const std::string path =
      std::string(NANOINFER_TEST_DATA_DIR) + "/zero_section_tokenizer.bin";
  {
    std::ofstream out(path, std::ios::binary);
    const auto u32 = [&out](uint32_t v) {
      out.write(reinterpret_cast<const char*>(&v), 4);
    };
    out.write("NIT1", 4);
    u32(1);        // version
    u32(1);        // n_tokens
    u32(0);        // n_merges      <- zero
    u32(0);        // n_special     <- zero
    u32(0);        // n_letter_ranges
    u32(0);        // n_number_ranges
    for (int i = 0; i < 64 - 28; ++i) out.put('\0');   // header zero padding
    for (uint32_t i = 0; i < 256; ++i) u32(0);         // byte_to_id all -> token 0
    u32(1); out.put('a');                              // the only token: "a"
  }
  const auto tok = nanoinfer::Tokenizer::load(path);
  ASSERT_TRUE(tok.has_value()) << "NIT1 with zero-count sections should load";
  EXPECT_EQ(tok->vocab_size(), 1u);
  std::remove(path.c_str());
}
