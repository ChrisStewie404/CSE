// Trains the tiny model's tokenizer and writes it as a NIT1 file.
//
// nanoinfer only ever *consumes* a BPE vocabulary: a real one is exported from
// HF by tools/export.py, and the runtime just loads it. tiny needs one too,
// and this is where it comes from -- the training half of BPE, kept out of the
// runtime because nothing at run time needs it.
//
// It is C++ rather than Python for one reason: training has to cut the corpus
// exactly where Tokenizer::encode will cut it, so it calls the very same
// pre-tokenizer. A Python reimplementation would be a second copy of that
// logic, free to drift from the first.
//
// Usage, from the repository root (- reads the corpus from stdin):
//
//   uv run python nanoinfer/tools/make_tiny_corpus.py \
//       | ./build/nanoinfer/make_tiny_tokenizer - nanoinfer/data/tiny-tokenizer.bin
//
// The result is checked in; nothing in the build depends on rerunning this. Rerunning
// it renumbers every tiny token id and invalidates the test/data oracles.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace nanoinfer {
// Defined in src/tokenizer.cc. Splits text the way encode() does, into the
// pieces BPE may merge within; `letters` and `numbers` are the code point
// ranges counted as \p{L} and \p{N}.
std::vector<std::string_view> Tokenizer_pretokenize(
    std::string_view s,
    const std::vector<std::pair<uint32_t, uint32_t>>& letters,
    const std::vector<std::pair<uint32_t, uint32_t>>& numbers);
}  // namespace nanoinfer

namespace {

// The tiny vocabulary: 256 single-byte tokens, then merges, then one EOS.
// 2048 total, matching tiny_config().vocab_size.
constexpr uint32_t kVocabSize = 2048;
constexpr uint32_t kEosId = kVocabSize - 1;
constexpr uint32_t kMaxMerges = kEosId - 256;  // 1791

// tiny is ASCII-only here on purpose: the corpus is part Chinese, and leaving
// those code points out of both ranges sends them to the pre-tokenizer's
// punctuation rule, which is where they end up in the real Qwen3 ranges too.
const std::vector<std::pair<uint32_t, uint32_t>> kLetters = {{'A', 'Z'}, {'a', 'z'}};
const std::vector<std::pair<uint32_t, uint32_t>> kNumbers = {{'0', '9'}};

/// One distinct pre-token of the corpus: its symbols (token ids, one per byte
/// to begin with) and how often the corpus contains it. BPE only merges within
/// a pre-token, so identical pre-tokens share an entry and are counted by
/// weight instead of being walked repeatedly.
struct CorpusWord {
  std::vector<uint32_t> symbols;
  uint64_t count = 0;
};

/// Learns up to kMaxMerges byte-pair merges from corpus, most frequent pair
/// first.
///
/// Returns the (left_id, right_id) pairs in rank order. Merge i mints id
/// 256 + i, so later pairs may name ids that earlier merges created. Stops
/// early if no pair is left that occurs twice. Frequency ties go to the
/// smaller (left, right), so the result depends on the corpus and nothing else
/// -- not on hash order, not on a seed. Assumes byte b starts out as id b.
std::vector<std::pair<uint32_t, uint32_t>> learn_merges(std::string_view corpus) {
  std::vector<CorpusWord> words;
  {
    std::unordered_map<std::string_view, size_t> seen;
    for (std::string_view piece :
         nanoinfer::Tokenizer_pretokenize(corpus, kLetters, kNumbers)) {
      auto [it, fresh] = seen.emplace(piece, words.size());
      if (fresh) {
        CorpusWord w;
        w.symbols.reserve(piece.size());
        for (char c : piece) w.symbols.push_back(uint8_t(c));
        words.push_back(std::move(w));
      }
      ++words[it->second].count;
    }
  }

  std::vector<std::pair<uint32_t, uint32_t>> merges;
  merges.reserve(kMaxMerges);
  std::unordered_map<uint64_t, uint64_t> freq;
  while (merges.size() < kMaxMerges) {
    freq.clear();
    for (const CorpusWord& w : words)
      for (size_t i = 0; i + 1 < w.symbols.size(); ++i)
        freq[(uint64_t(w.symbols[i]) << 32) | w.symbols[i + 1]] += w.count;

    uint64_t best_key = 0, best_count = 0;
    for (const auto& [key, count] : freq)
      if (count > best_count || (count == best_count && key < best_key)) {
        best_key = key;
        best_count = count;
      }
    if (best_count < 2) break;  // nothing left worth a vocabulary slot

    const uint32_t left = uint32_t(best_key >> 32);
    const uint32_t right = uint32_t(best_key & 0xffffffffu);
    const uint32_t merged = uint32_t(256 + merges.size());
    merges.push_back({left, right});

    for (CorpusWord& w : words) {
      size_t out = 0;
      for (size_t i = 0; i < w.symbols.size(); ++i) {
        if (i + 1 < w.symbols.size() && w.symbols[i] == left &&
            w.symbols[i + 1] == right) {
          w.symbols[out++] = merged;
          ++i;
        } else {
          w.symbols[out++] = w.symbols[i];
        }
      }
      w.symbols.resize(out);
    }
  }
  return merges;
}

/// The byte string each id stands for: id b is byte b, and merge i is the
/// concatenation of the two ids it joined. Unused slots -- a corpus too small
/// to fill the vocabulary -- get a single NUL, which no merge can ever
/// produce, so BPE never reaches them.
std::vector<std::string> token_strings(
    const std::vector<std::pair<uint32_t, uint32_t>>& merges) {
  std::vector<std::string> tokens;
  tokens.reserve(kVocabSize);
  for (uint32_t b = 0; b < 256; ++b) tokens.push_back(std::string(1, char(uint8_t(b))));
  for (const auto& [left, right] : merges) tokens.push_back(tokens[left] + tokens[right]);
  while (tokens.size() < kEosId) tokens.push_back(std::string(1, '\0'));
  tokens.push_back("<|endoftext|>");  // id 2047, matching tiny_config().eos_ids
  return tokens;
}

void put_u32(std::string& out, uint32_t v) {
  for (int i = 0; i < 4; ++i) out.push_back(char(uint8_t(v >> (8 * i))));
}

void put_string(std::string& out, std::string_view s) {
  put_u32(out, uint32_t(s.size()));
  out.append(s);
}

/// Serialises the vocabulary in the "NIT1" layout documented at the top of
/// include/nanoinfer/tokenizer.h. Ranks are file order, so the merges must
/// arrive in the order they were learned.
std::string serialize_nit1(const std::vector<std::string>& tokens,
                           const std::vector<std::pair<uint32_t, uint32_t>>& merges) {
  std::string out;
  out.append("NIT1");
  put_u32(out, 1);  // version
  put_u32(out, uint32_t(tokens.size()));
  put_u32(out, uint32_t(merges.size()));
  put_u32(out, 1);  // one special: EOS
  put_u32(out, uint32_t(kLetters.size()));
  put_u32(out, uint32_t(kNumbers.size()));
  out.resize(64, '\0');  // zero padding to the start of byte_to_id

  for (uint32_t b = 0; b < 256; ++b) put_u32(out, b);  // byte_to_id is the identity
  for (const std::string& tok : tokens) put_string(out, tok);
  for (size_t i = 0; i < merges.size(); ++i) {
    put_u32(out, merges[i].first);
    put_u32(out, merges[i].second);
    put_u32(out, uint32_t(256 + i));
  }
  put_u32(out, kEosId);
  put_string(out, "<|endoftext|>");
  for (const auto& [lo, hi] : kLetters) { put_u32(out, lo); put_u32(out, hi); }
  for (const auto& [lo, hi] : kNumbers) { put_u32(out, lo); put_u32(out, hi); }
  return out;
}

/// Whole contents of path, or of stdin when path is "-".
bool read_all(const char* path, std::string& out) {
  if (std::strcmp(path, "-") == 0) {
    std::ostringstream ss;
    ss << std::cin.rdbuf();
    out = ss.str();
    return true;
  }
  std::ifstream f(path, std::ios::binary);
  if (!f) return false;
  std::ostringstream ss;
  ss << f.rdbuf();
  out = ss.str();
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 3) {
    std::fprintf(stderr, "usage: make_tiny_tokenizer <corpus|-> <out.bin>\n");
    return 2;
  }
  std::string corpus;
  if (!read_all(argv[1], corpus) || corpus.empty()) {
    std::fprintf(stderr, "make_tiny_tokenizer: cannot read corpus %s\n", argv[1]);
    return 1;
  }

  const std::vector<std::pair<uint32_t, uint32_t>> merges = learn_merges(corpus);
  const std::string bytes = serialize_nit1(token_strings(merges), merges);

  std::ofstream out(argv[2], std::ios::binary);
  if (!out.write(bytes.data(), std::streamsize(bytes.size()))) {
    std::fprintf(stderr, "make_tiny_tokenizer: cannot write %s\n", argv[2]);
    return 1;
  }
  std::fprintf(stderr, "wrote %s (%zu merges, %zu bytes)\n", argv[2], merges.size(),
               bytes.size());
  return 0;
}
