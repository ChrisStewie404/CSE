// A byte-level BPE tokenizer (the GPT-2 family's, which Qwen3 kept).
//
// nanoinfer's own tokenizer format — "NIT1" is NanoInfer Tokenizer v1, not a
// standard you can look up. It is HF's tokenizer.json with the work already
// done (tools/export.py): the byte-level vocabulary decoded back to real bytes,
// the merge rules resolved from string pairs to id triples, the added tokens
// flattened into one table of specials.
//
// Doing that once, offline, in Python is what the format is for. Loading needs
// no JSON parser and no dependency beyond the standard library, and the merge
// table is keyed by a pair of token ids rather than by a pair of strings.
//
// Layout (little-endian):
//   0    char magic[4] = "NIT1"
//   4    u32  version = 1
//   8    u32  n_tokens, n_merges, n_special, n_letter_ranges, n_number_ranges
//   28   zero padding up to 64
//   64   u32  byte_to_id[256]        // ids of the 256 single-byte tokens
//   1088 n_tokens entries: u32 len, u8 bytes[len]   // already decoded to real
//                                                   // bytes
//   ..   n_merges entries: u32 left_id, right_id, merged_id   // rank = index
//   ..   n_special entries: u32 id, u32 len, u8 bytes[len]
//   ..   n_letter_ranges entries: u32 lo, hi  // Unicode category L*, inclusive
//   ..   n_number_ranges entries: u32 lo, hi  // same, for N*
#pragma once
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "nanoinfer/result.h"

namespace nanoinfer {

class Tokenizer {
 public:
  /// Loads a "NIT1" file; any magic / version / length mismatch returns
  /// BadTokenizerFile.
  static Result<Tokenizer> load(const std::string& path);

  /// Loads the 2048-token toy tokenizer that goes with the tiny model, from
  /// the data/tiny-tokenizer.bin that ships with the repository: the 256
  /// single bytes plus 1791 trained merges, EOS = id 2047. Takes no seed --
  /// tiny:<seed> picks the weights, the tokenizer is the same either way.
  /// Built by tools/make_tiny_tokenizer.cc; BadTokenizerFile if the file has
  /// been deleted.
  static Result<Tokenizer> make_tiny();

  /// Text -> token ids. Byte-level, so any input can be encoded (no UNK).
  std::vector<uint32_t> encode(std::string_view text) const;

  /// Token ids -> text. Out-of-range ids are skipped, not an error.
  std::string decode(std::span<const uint32_t> ids) const;

  /// The model's vocab_size (151936 for Qwen3) — may exceed the number of
  /// tokens that carry content, the last rows being padding.
  uint32_t vocab_size() const { return vocab_size_; }

  /// Id of a special token such as "<|im_start|>"; nullopt when there is none.
  std::optional<uint32_t> id_for_special(std::string_view text) const;

 private:
  /// Pre-tokenizes and BPEs text that holds no special token (encode() cuts
  /// those out first), appending the ids to out.
  void encode_chunk(std::string_view text, std::vector<uint32_t>& out) const;

  /// (left_id << 32) | right_id  ->  (rank << 32) | merged_id
  std::unordered_map<uint64_t, uint64_t> merges_;
  std::vector<std::string> tokens_;             // id -> byte string
  std::vector<std::pair<std::string, uint32_t>> specials_;  // text -> id
  std::vector<std::pair<uint32_t, uint32_t>> letters_, numbers_;  // code point
                                                                  // ranges
  uint32_t byte_to_id_[256] = {};
  uint32_t vocab_size_ = 0;
};

}  // namespace nanoinfer
