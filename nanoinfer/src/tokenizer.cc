// byte-level BPE implementation. Format in tokenizer.h.
#include "nanoinfer/tokenizer.h"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <fstream>

namespace nanoinfer {
namespace {

/// Decodes one UTF-8 code point at s[i] and advances i to the next
/// character. Invalid bytes are taken as single Latin-1 bytes; byte-level
/// tokenisation must not fail on dirty input.
uint32_t next_codepoint(std::string_view s, size_t& i) {
  const uint8_t c = uint8_t(s[i]);
  size_t extra = 0;
  uint32_t cp = c;
  if (c < 0x80) { extra = 0; }
  else if ((c & 0xe0) == 0xc0) { extra = 1; cp = c & 0x1f; }
  else if ((c & 0xf0) == 0xe0) { extra = 2; cp = c & 0x0f; }
  else if ((c & 0xf8) == 0xf0) { extra = 3; cp = c & 0x07; }
  else { ++i; return c; }
  if (i + extra >= s.size()) { ++i; return c; }
  for (size_t k = 1; k <= extra; ++k) {
    const uint8_t cc = uint8_t(s[i + k]);
    if ((cc & 0xc0) != 0x80) { ++i; return c; }  // truncated sequence
    cp = (cp << 6) | (cc & 0x3f);
  }
  i += extra + 1;
  return cp;
}

/// Whether cp falls in one of the closed ranges [lo, hi] in r.
/// Precondition: r sorted by lo and non-overlapping (`export.py` guarantees
/// it); the binary search depends on this.
bool in_ranges(const std::vector<std::pair<uint32_t, uint32_t>>& r, uint32_t cp) {
  // Binary-search the last lo <= cp, then check cp against its hi.
  auto it = std::upper_bound(r.begin(), r.end(), cp,
                             [](uint32_t v, const auto& p) { return v < p.first; });
  if (it == r.begin()) return false;
  --it;
  return cp <= it->second;
}

/// Whether cp is Unicode whitespace as `\s` means in the HF pre-tokenizer:
/// ASCII whitespace plus NEL, NBSP, Ogham space, U+2000..200A, line/paragraph
/// separators, narrow/medium mathematical spaces and ideographic space. Not
/// `std::isspace`: ASCII-only and locale-dependent.
bool is_space(uint32_t cp) {
  return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\v' ||
         cp == '\f' || cp == 0x85 || cp == 0xa0 || cp == 0x1680 ||
         (cp >= 0x2000 && cp <= 0x200a) || cp == 0x2028 || cp == 0x2029 ||
         cp == 0x202f || cp == 0x205f || cp == 0x3000;
}

}  // namespace

// ── pre-tokenizer ───────────────────────────────────────────────────────
//
// At each position try HF's seven alternatives in order, leftmost wins.
// Returns the byte range of each pre-token. The seven (from tokenizer.json):
//   1  (?i:'s|'t|'re|'ve|'m|'ll|'d)
//   2  [^\r\n\p{L}\p{N}]?\p{L}+
//   3  \p{N}
//   4   ?[^\s\p{L}\p{N}]+[\r\n]*
//   5  \s*[\r\n]+
//   6  \s+(?!\S)
//   7  \s+
std::vector<std::string_view> Tokenizer_pretokenize(
    std::string_view s,
    const std::vector<std::pair<uint32_t, uint32_t>>& letters,
    const std::vector<std::pair<uint32_t, uint32_t>>& numbers);

namespace {

struct Cursor {
  std::string_view s;
  size_t i = 0;
  /// Peeks the code point at `at` without advancing; 0 at end.
  uint32_t peek(size_t at) const {
    if (at >= s.size()) return 0;
    size_t j = at;
    return next_codepoint(s, j);
  }
  /// Byte width of the code point at `at`.
  size_t width(size_t at) const {
    size_t j = at;
    if (j >= s.size()) return 0;
    next_codepoint(s, j);
    return j - at;
  }
};

/// Case-insensitively matches an English contraction ('s / 't / 're / 've /
/// 'm / 'll / 'd). Returns the byte length on a match, else 0.
size_t match_contraction(std::string_view s, size_t i) {
  if (s[i] != '\'') return 0;
  auto lower = [&](size_t k) -> char {
    return k < s.size() ? char(std::tolower(uint8_t(s[k]))) : '\0';
  };
  const char a = lower(i + 1), b = lower(i + 2);
  if (a == 's' || a == 't' || a == 'm' || a == 'd') return 2;
  if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') ||
      (a == 'l' && b == 'l'))
    return 3;
  return 0;
}

}  // namespace

std::vector<std::string_view> Tokenizer_pretokenize(
    std::string_view s,
    const std::vector<std::pair<uint32_t, uint32_t>>& letters,
    const std::vector<std::pair<uint32_t, uint32_t>>& numbers) {
  std::vector<std::string_view> out;
  Cursor cur{s};
  auto is_L = [&](uint32_t cp) { return in_ranges(letters, cp); };
  auto is_N = [&](uint32_t cp) { return in_ranges(numbers, cp); };

  size_t i = 0;
  while (i < s.size()) {
    const size_t start = i;

    // 1. contraction
    if (size_t n = match_contraction(s, i); n > 0) {
      out.push_back(s.substr(start, n));
      i += n;
      continue;
    }

    const uint32_t cp = cur.peek(i);
    const size_t w = cur.width(i);

    // 2. [^\r\n\p{L}\p{N}]? \p{L}+   -- one optional non-newline,
    //    non-letter, non-digit prefix (typically the space before a word),
    //    then a run of letters.
    {
      size_t j = i;
      if (cp != '\r' && cp != '\n' && !is_L(cp) && !is_N(cp)) j += w;
      const uint32_t after = cur.peek(j);
      if (is_L(after)) {
        while (j < s.size() && is_L(cur.peek(j))) j += cur.width(j);
        out.push_back(s.substr(start, j - start));
        i = j;
        continue;
      }
    }

    // 3. \p{N}  -- a single digit; Qwen3 splits numbers digit by digit
    if (is_N(cp)) {
      out.push_back(s.substr(start, w));
      i += w;
      continue;
    }

    // 4.  ?[^\s\p{L}\p{N}]+[\r\n]*   -- optional leading space + punctuation
    //    run + trailing newlines
    {
      size_t j = i;
      if (cp == ' ') j += w;
      size_t punct_start = j;
      while (j < s.size()) {
        const uint32_t c = cur.peek(j);
        if (is_space(c) || is_L(c) || is_N(c)) break;
        j += cur.width(j);
      }
      if (j > punct_start) {
        while (j < s.size() && (s[j] == '\r' || s[j] == '\n')) ++j;
        out.push_back(s.substr(start, j - start));
        i = j;
        continue;
      }
    }

    // 5. \s*[\r\n]+   -- a whitespace run, provided it ends in a newline
    {
      size_t j = i;
      while (j < s.size() && is_space(cur.peek(j))) j += cur.width(j);
      // back off to just after the last newline
      size_t last_nl = std::string_view::npos;
      for (size_t k = i; k < j; ++k)
        if (s[k] == '\r' || s[k] == '\n') last_nl = k;
      if (last_nl != std::string_view::npos) {
        const size_t end = last_nl + 1;
        out.push_back(s.substr(start, end - start));
        i = end;
        continue;
      }
    }

    // 6/7. \s+(?!\S) and \s+ -- they split the same whitespace run
    //      differently: if non-whitespace follows, the last space is left for
    //      the next pre-token (the "space before a word" of rule 2).
    if (is_space(cp)) {
      size_t j = i;
      while (j < s.size() && is_space(cur.peek(j))) j += cur.width(j);
      if (j < s.size()) {
        // non-whitespace follows -> \s+(?!\S) stops at the second-to-last space
        size_t back = j;
        size_t prev = i;
        for (size_t k = i; k < j;) {
          prev = k;
          k += cur.width(k);
        }
        back = prev;
        if (back > i) {
          out.push_back(s.substr(start, back - start));
          i = back;
          continue;
        }
        // A single space followed by non-whitespace would go to rule 2/4 as
        // a prefix, but reaching here means neither matched (what follows is
        // neither letter nor punctuation, so a digit), so rule 7 makes it a
        // pre-token of its own.
      }
      out.push_back(s.substr(start, j - start));
      i = j;
      continue;
    }

    // Fallback: a single code point on its own. Unreachable on normal input.
    out.push_back(s.substr(start, w));
    i += w;
  }
  return out;
}

// ── BPE ────────────────────────────────────────────────────────────────

namespace {
constexpr uint64_t pair_key(uint32_t a, uint32_t b) {
  return (uint64_t(a) << 32) | b;
}
}  // namespace

std::vector<uint32_t> Tokenizer::encode(std::string_view text) const {
  std::vector<uint32_t> out;

  // Step one: split out special tokens. They bypass the regex and BPE and
  // map straight to ids. Longest match; specials share no prefixes, but
  // being explicit is safer.
  size_t pos = 0;
  while (pos <= text.size()) {
    size_t best_at = std::string_view::npos;
    size_t best_len = 0;
    uint32_t best_id = 0;
    for (const auto& [s, id] : specials_) {
      size_t at = text.find(s, pos);
      if (at == std::string_view::npos) continue;
      if (at < best_at || (at == best_at && s.size() > best_len)) {
        best_at = at;
        best_len = s.size();
        best_id = id;
      }
    }
    const size_t chunk_end = (best_at == std::string_view::npos) ? text.size() : best_at;
    if (chunk_end > pos) encode_chunk(text.substr(pos, chunk_end - pos), out);
    if (best_at == std::string_view::npos) break;
    out.push_back(best_id);
    pos = best_at + best_len;
  }
  return out;
}

/// Pre-tokenises and BPE-encodes text without special tokens, appending to
/// out.
void Tokenizer::encode_chunk(std::string_view text,
                             std::vector<uint32_t>& out) const {
  for (std::string_view piece : Tokenizer_pretokenize(text, letters_, numbers_)) {
    // each byte starts as its own token id
    std::vector<uint32_t> ids;
    ids.reserve(piece.size());
    for (char c : piece) ids.push_back(byte_to_id_[uint8_t(c)]);

    // repeatedly merge the adjacent pair with the lowest rank
    while (ids.size() >= 2) {
      uint64_t best_rank = UINT64_MAX;
      size_t best_i = 0;
      uint32_t best_merged = 0;
      for (size_t i = 0; i + 1 < ids.size(); ++i) {
        auto it = merges_.find(pair_key(ids[i], ids[i + 1]));
        if (it == merges_.end()) continue;
        const uint64_t rank = it->second >> 32;
        if (rank < best_rank) {
          best_rank = rank;
          best_i = i;
          best_merged = uint32_t(it->second & 0xffffffffu);
        }
      }
      if (best_rank == UINT64_MAX) break;
      ids[best_i] = best_merged;
      ids.erase(ids.begin() + std::ptrdiff_t(best_i) + 1);
    }
    out.insert(out.end(), ids.begin(), ids.end());
  }
}

std::string Tokenizer::decode(std::span<const uint32_t> ids) const {
  std::string out;
  for (uint32_t id : ids) {
    if (id < tokens_.size()) out += tokens_[id];
  }
  return out;
}

std::optional<uint32_t> Tokenizer::id_for_special(std::string_view text) const {
  for (const auto& [s, id] : specials_)
    if (s == text) return id;
  return std::nullopt;
}

// ── loading ─────────────────────────────────────────────────────────────

namespace {

/// Reads a little-endian u32 at off in [p, p+size); nullopt when out of
/// bounds (off unchanged).
std::optional<uint32_t> take_u32(const uint8_t* p, size_t size, size_t& off) {
  if (size - off < 4) return std::nullopt;
  uint32_t v;
  std::memcpy(&v, p + off, 4);
  off += 4;
  return v;
}

/// Reads n bytes as a string_view into the buffer (no copy); nullopt when
/// out of bounds.
std::optional<std::string_view> take_bytes(const uint8_t* p, size_t size,
                                            size_t& off, size_t n) {
  if (size - off < n) return std::nullopt;
  std::string_view v(reinterpret_cast<const char*>(p + off), n);
  off += n;
  return v;
}

/// Reads a u32 length prefix plus that many bytes into an owning std::string.
std::optional<std::string> take_string(const uint8_t* p, size_t size, size_t& off) {
  auto len = take_u32(p, size, off);
  if (!len) return std::nullopt;
  auto bytes = take_bytes(p, size, off, *len);
  if (!bytes) return std::nullopt;
  return std::string(*bytes);
}

}  // namespace

Result<Tokenizer> Tokenizer::load(const std::string& path) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) return std::unexpected(InferError::BadTokenizerFile);
  const std::streamoff n = f.tellg();
  if (n < 0) return std::unexpected(InferError::BadTokenizerFile);
  f.seekg(0, std::ios::beg);
  std::vector<uint8_t> buf(size_t(n), uint8_t(0));
  if (!buf.empty() && !f.read(reinterpret_cast<char*>(buf.data()), n))
    return std::unexpected(InferError::BadTokenizerFile);

  const uint8_t* p = buf.data();
  const size_t size = buf.size();
  size_t off = 0;

  auto magic = take_bytes(p, size, off, 4);
  if (!magic || *magic != "NIT1") return std::unexpected(InferError::BadTokenizerFile);
  auto version = take_u32(p, size, off);
  if (!version || *version != 1) return std::unexpected(InferError::BadTokenizerFile);

  auto n_tokens = take_u32(p, size, off);
  auto n_merges = take_u32(p, size, off);
  auto n_special = take_u32(p, size, off);
  auto n_letter_ranges = take_u32(p, size, off);
  auto n_number_ranges = take_u32(p, size, off);
  if (!n_tokens || !n_merges || !n_special || !n_letter_ranges || !n_number_ranges)
    return std::unexpected(InferError::BadTokenizerFile);

  // Bytes 28..64 are zero padding; skip without checking (the file length
  // is the checksum).
  if (!take_bytes(p, size, off, 64 - 28)) return std::unexpected(InferError::BadTokenizerFile);

  Tokenizer t;
  t.vocab_size_ = *n_tokens;

  for (uint32_t i = 0; i < 256; ++i) {
    auto id = take_u32(p, size, off);
    if (!id) return std::unexpected(InferError::BadTokenizerFile);
    t.byte_to_id_[i] = *id;
  }

  for (uint32_t i = 0; i < *n_tokens; ++i) {
    auto s = take_string(p, size, off);
    if (!s) return std::unexpected(InferError::BadTokenizerFile);
    t.tokens_.push_back(std::move(*s));
  }

  for (uint32_t i = 0; i < *n_merges; ++i) {
    auto left = take_u32(p, size, off);
    auto right = take_u32(p, size, off);
    auto merged = take_u32(p, size, off);
    if (!left || !right || !merged) return std::unexpected(InferError::BadTokenizerFile);
    t.merges_[pair_key(*left, *right)] = (uint64_t(i) << 32) | *merged;
  }

  for (uint32_t i = 0; i < *n_special; ++i) {
    auto id = take_u32(p, size, off);
    if (!id) return std::unexpected(InferError::BadTokenizerFile);
    auto s = take_string(p, size, off);
    if (!s) return std::unexpected(InferError::BadTokenizerFile);
    t.specials_.push_back({*s, *id});
  }

  for (uint32_t i = 0; i < *n_letter_ranges; ++i) {
    auto lo = take_u32(p, size, off);
    auto hi = take_u32(p, size, off);
    if (!lo || !hi) return std::unexpected(InferError::BadTokenizerFile);
    t.letters_.push_back({*lo, *hi});
  }

  for (uint32_t i = 0; i < *n_number_ranges; ++i) {
    auto lo = take_u32(p, size, off);
    auto hi = take_u32(p, size, off);
    if (!lo || !hi) return std::unexpected(InferError::BadTokenizerFile);
    t.numbers_.push_back({*lo, *hi});
  }

  // Length is the checksum: the file must be consumed exactly.
  if (off != size) return std::unexpected(InferError::BadTokenizerFile);
  return t;
}

Result<Tokenizer> Tokenizer::make_tiny() { return load(NANOINFER_TINY_TOKENIZER); }

}  // namespace nanoinfer
