// Model-layer checks: tiny weights are reproducible and shapes match the
// header layout in model.h.
#include <gtest/gtest.h>

#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <vector>

#include "nanoinfer/model.h"

using namespace nanoinfer;

// make_tiny_weights: the same seed must give byte-identical weights, or tests
// cannot be reproduced.
TEST(Provided, MakeTinyWeightsIsDeterministic) {
  ModelWeights a = make_tiny_weights(20260832);
  ModelWeights b = make_tiny_weights(20260832);
  ASSERT_EQ(a.embed.size(), b.embed.size());
  EXPECT_EQ(0, std::memcmp(a.embed.data(), b.embed.data(),
                           a.embed.size() * sizeof(uint16_t)));
  ASSERT_EQ(a.layers.size(), b.layers.size());
  EXPECT_EQ(0, std::memcmp(a.layers[3].q.data(), b.layers[3].q.data(),
                           a.layers[3].q.size() * sizeof(uint16_t)));
}

// make_tiny_weights: every tensor's element count must match the shape
// derived from tiny_config().
TEST(Provided, MakeTinyWeightsHasSpecShapes) {
  ModelWeights w = make_tiny_weights(20260832);
  const ModelConfig& c = w.cfg;
  EXPECT_EQ(c.n_layers, 4u);
  EXPECT_EQ(c.dim, 384u);
  EXPECT_EQ(c.head_dim, 128u);  // != dim / n_heads (64), as in Qwen3-0.6B
  EXPECT_EQ(c.n_heads, 6u);
  EXPECT_EQ(c.n_kv_heads, 2u);
  EXPECT_EQ(c.hidden_dim, 1024u);
  EXPECT_EQ(c.vocab_size, 2048u);
  EXPECT_TRUE(c.tied_embeddings);

  EXPECT_EQ(w.embed.size(), 2048u * 384u);
  EXPECT_EQ(w.final_norm.size(), 384u);
  EXPECT_EQ(w.lm_head.data(), w.embed.data());  // tied: same memory

  ASSERT_EQ(w.layers.size(), 4u);
  const LayerWeights& l = w.layers[0];
  EXPECT_EQ(l.input_norm.size(), 384u);
  EXPECT_EQ(l.q.size(), 6u * 128u * 384u);   // n_heads*head_dim x dim
  EXPECT_EQ(l.k.size(), 2u * 128u * 384u);   // n_kv_heads*head_dim x dim
  EXPECT_EQ(l.v.size(), 2u * 128u * 384u);
  EXPECT_EQ(l.q_norm.size(), 128u);          // head_dim
  EXPECT_EQ(l.k_norm.size(), 128u);
  EXPECT_EQ(l.o.size(), 384u * 6u * 128u);   // dim x n_heads*head_dim
  EXPECT_EQ(l.post_attn_norm.size(), 384u);
  EXPECT_EQ(l.gate.size(), 1024u * 384u);
  EXPECT_EQ(l.up.size(), 1024u * 384u);
  EXPECT_EQ(l.down.size(), 384u * 1024u);
}

// write_model_bin: read the raw bytes back from disk and check the "NIM1"
// header field by field plus the total length. The round-trip test (write,
// then load) cannot catch a symmetric bug where write and read share the same
// wrong encoding, so one byte-level assertion independent of load_model is
// needed.
TEST(Provided, WriteModelBinProducesSpecHeaderAndLength) {
  ModelWeights w = make_tiny_weights(20260832);

  std::filesystem::path path =
      std::filesystem::temp_directory_path() / "nanoinfer_test_write_model.bin";
  Result<void> r = write_model_bin(w, path.string());
  ASSERT_TRUE(r.has_value());

  std::vector<uint8_t> buf(std::filesystem::file_size(path));
  {
    std::ifstream in(path, std::ios::binary);
    ASSERT_TRUE(bool(in.read(reinterpret_cast<char*>(buf.data()), buf.size())));
  }
  std::filesystem::remove(path);

  auto u32_at = [&](size_t off) {
    uint32_t v;
    std::memcpy(&v, buf.data() + off, 4);
    return v;
  };
  auto f32_at = [&](size_t off) {
    float v;
    std::memcpy(&v, buf.data() + off, 4);
    return v;
  };

  EXPECT_EQ(0, std::memcmp(buf.data(), "NIM1", 4));
  EXPECT_EQ(1u, u32_at(4));  // version

  EXPECT_EQ(4u, u32_at(8));      // n_layers
  EXPECT_EQ(384u, u32_at(12));   // dim
  EXPECT_EQ(6u, u32_at(16));     // n_heads
  EXPECT_EQ(2u, u32_at(20));     // n_kv_heads
  EXPECT_EQ(128u, u32_at(24));   // head_dim
  EXPECT_EQ(1024u, u32_at(28));  // hidden_dim
  EXPECT_EQ(2048u, u32_at(32));  // vocab_size
  EXPECT_EQ(4096u, u32_at(36));  // max_seq_len

  EXPECT_FLOAT_EQ(1e-6f, f32_at(40));  // rms_norm_eps
  EXPECT_FLOAT_EQ(1e6f, f32_at(44));   // rope_theta

  EXPECT_EQ(1u, u32_at(48) & 1u);  // flags bit0 = tied_embeddings
  EXPECT_EQ(1u, u32_at(52));       // n_eos
  EXPECT_EQ(2047u, u32_at(56));    // eos_ids[0]

  // 8655232 is the parameter count HF Qwen3Config reports for these dimensions
  // (tied embedding, so no separate lm_head):
  //   embed 2048*384                                                = 786432
  //   per layer 384 + 294912 + 98304 + 98304 + 128 + 128 + 294912
  //         + 384 + 393216 + 393216 + 393216                        = 1967104
  //   4 layers                                                      = 7868416
  //   final_norm                                                    =     384
  //                                                                  --------
  //                                                                  8655232
  // This shows tiny has the same structure as real Qwen3; the literal guards
  // against any change to how tensors are counted.
  const size_t kTinyTotalElems = 8655232;
  EXPECT_EQ(256 + kTinyTotalElems * 2, buf.size());
}

// bf16_to_f32 / f32_to_bf16: bf16 is f32 minus the low 16 mantissa bits; the
// round trip must be stable.
TEST(Provided, Bf16RoundTripIsStable) {
  for (float x : {0.0f, 1.0f, -1.0f, 0.02f, -3.5e-3f, 65504.0f}) {
    uint16_t h = f32_to_bf16(x);
    float back = bf16_to_f32(h);
    EXPECT_EQ(h, f32_to_bf16(back)) << "x=" << x;  // requantising changes nothing
    EXPECT_NEAR(back, x, std::abs(x) * 0.01f + 1e-6f) << "x=" << x;
  }
}

namespace {
/// Temporary path for a test; the destructor removes the file so the next run
/// starts clean.
struct TempBin {
  std::filesystem::path path;
  explicit TempBin(const char* name)
      : path(std::filesystem::temp_directory_path() / name) {}
  ~TempBin() { std::error_code ec; std::filesystem::remove(path, ec); }
  std::string str() const { return path.string(); }
};

/// Hand-builds a 256-byte header with valid magic/version but arbitrary
/// dimension fields -- bypassing write_model_bin (which only produces valid
/// headers) to construct structurally invalid input. Fills up to n_eos
/// (eos_ids stays empty, n_eos=0); the rest is zero.
std::vector<uint8_t> make_raw_header(uint32_t n_layers, uint32_t dim,
                                      uint32_t n_heads, uint32_t n_kv_heads,
                                      uint32_t head_dim, uint32_t hidden_dim,
                                      uint32_t vocab_size) {
  std::vector<uint8_t> h(256, 0);
  auto put_u32 = [&](size_t off, uint32_t v) {
    std::memcpy(h.data() + off, &v, 4);
  };
  std::memcpy(h.data(), "NIM1", 4);
  put_u32(4, 1);  // version
  put_u32(8, n_layers);
  put_u32(12, dim);
  put_u32(16, n_heads);
  put_u32(20, n_kv_heads);
  put_u32(24, head_dim);
  put_u32(28, hidden_dim);
  put_u32(32, vocab_size);
  put_u32(36, 4096);  // max_seq_len, any non-zero value
  // 40/44 are rms_norm_eps / rope_theta; zero is fine, structure checks fail first
  put_u32(48, 1);  // flags: tied_embeddings
  put_u32(52, 0);  // n_eos = 0
  return h;
}
}  // namespace

// load_model: the exported real Qwen3 .bin loads and its structure matches the
// official config.json. SKIP when the file is missing.
TEST(Provided, LoadRealQwen3Weights) {
  std::filesystem::path bin =
      std::filesystem::path(NANOINFER_TEST_DATA_DIR) / "qwen3-0.6b.bin";
  if (!std::filesystem::exists(bin))
    GTEST_SKIP() << "run nanoinfer/tools/export.py first";

  Result<ModelWeights> got = load_model(bin.string());
  ASSERT_TRUE(got.has_value());
  const ModelConfig& c = got->cfg;
  EXPECT_EQ(c.n_layers, 28u);
  EXPECT_EQ(c.dim, 1024u);
  EXPECT_EQ(c.n_heads, 16u);
  EXPECT_EQ(c.n_kv_heads, 8u);
  EXPECT_EQ(c.head_dim, 128u);      // its own field, not 1024/16=64
  EXPECT_EQ(c.hidden_dim, 3072u);
  EXPECT_EQ(c.vocab_size, 151936u);
  EXPECT_FLOAT_EQ(c.rope_theta, 1e6f);
  EXPECT_TRUE(c.tied_embeddings);
  EXPECT_EQ(c.eos_ids, (std::vector<uint32_t>{151645u, 151643u}));

  // q projects up (1024->2048), o projects down (2048->1024) -- the llama2.c
  // habit head_dim = dim/n_heads gives 64 and breaks the whole model.
  EXPECT_EQ(got->layers[0].q.size(), 2048u * 1024u);
  EXPECT_EQ(got->layers[0].o.size(), 1024u * 2048u);
  EXPECT_EQ(got->layers[0].q_norm.size(), 128u);
  EXPECT_EQ(got->lm_head.data(), got->embed.data());
}

// load_model: write then read back; structure and every tensor's bytes must match.
TEST(Provided, LoadModelRoundTripsTinyWeights) {
  TempBin tmp("nanoinfer_roundtrip.bin");
  ModelWeights src = make_tiny_weights(20260832);
  ASSERT_TRUE(write_model_bin(src, tmp.str()).has_value());

  Result<ModelWeights> got = load_model(tmp.str());
  ASSERT_TRUE(got.has_value());
  const ModelWeights& w = *got;

  EXPECT_EQ(w.cfg.n_layers, src.cfg.n_layers);
  EXPECT_EQ(w.cfg.head_dim, src.cfg.head_dim);
  EXPECT_EQ(w.cfg.vocab_size, src.cfg.vocab_size);
  EXPECT_EQ(w.cfg.eos_ids, src.cfg.eos_ids);
  EXPECT_TRUE(w.cfg.tied_embeddings);
  EXPECT_EQ(w.lm_head.data(), w.embed.data());  // tied: same mapping

  ASSERT_EQ(w.embed.size(), src.embed.size());
  EXPECT_EQ(0, std::memcmp(w.embed.data(), src.embed.data(),
                           w.embed.size() * sizeof(uint16_t)));
  ASSERT_EQ(w.layers.size(), src.layers.size());
  for (size_t i = 0; i < w.layers.size(); ++i) {
    ASSERT_EQ(w.layers[i].down.size(), src.layers[i].down.size());
    EXPECT_EQ(0, std::memcmp(w.layers[i].down.data(), src.layers[i].down.data(),
                             w.layers[i].down.size() * sizeof(uint16_t)))
        << "layer " << i;
  }
  EXPECT_EQ(0, std::memcmp(w.final_norm.data(), src.final_norm.data(),
                           w.final_norm.size() * sizeof(uint16_t)));
}

// load_model: the weights stay readable as long as a ModelWeights lives --
// even after the original Result is destroyed (owner is a shared anchor).
TEST(Provided, LoadModelKeepsMappingAliveThroughCopies) {
  TempBin tmp("nanoinfer_lifetime.bin");
  ASSERT_TRUE(write_model_bin(make_tiny_weights(1), tmp.str()).has_value());
  ModelWeights copy;
  {
    Result<ModelWeights> got = load_model(tmp.str());
    ASSERT_TRUE(got.has_value());
    copy = *got;  // copy out, then let the original go out of scope
  }
  EXPECT_EQ(copy.embed.size(), 2048u * 384u);
  volatile float probe = bf16_to_f32(copy.embed[copy.embed.size() - 1]);
  (void)probe;  // reading the last element = mapping still alive
}

// load_model: a bad magic must fail outright, not treat garbage as weights.
TEST(Provided, LoadModelRejectsBadMagic) {
  TempBin tmp("nanoinfer_badmagic.bin");
  {
    std::ofstream out(tmp.path, std::ios::binary);
    std::vector<char> junk(4096, 0);
    std::memcpy(junk.data(), "XXXX", 4);
    out.write(junk.data(), junk.size());
  }
  Result<ModelWeights> got = load_model(tmp.str());
  ASSERT_FALSE(got.has_value());
  EXPECT_EQ(got.error(), InferError::BadModelFile);
}

// load_model: a truncated file (length inconsistent with the header) must
// fail too. This is the format's checksum: tensors are packed without gaps,
// so the total length is fully determined.
TEST(Provided, LoadModelRejectsTruncatedFile) {
  TempBin full("nanoinfer_full.bin");
  TempBin cut("nanoinfer_cut.bin");
  ASSERT_TRUE(write_model_bin(make_tiny_weights(7), full.str()).has_value());
  auto size = std::filesystem::file_size(full.path);
  std::ifstream in(full.path, std::ios::binary);
  std::vector<char> bytes(size_t(size) - 64);
  in.read(bytes.data(), std::streamsize(bytes.size()));
  {
    std::ofstream out(cut.path, std::ios::binary);
    out.write(bytes.data(), std::streamsize(bytes.size()));
  }
  Result<ModelWeights> got = load_model(cut.str());
  ASSERT_FALSE(got.has_value());
  EXPECT_EQ(got.error(), InferError::BadModelFile);
}

// load_model: n_heads not a multiple of n_kv_heads -- GQA groups do not
// divide evenly, structurally invalid; must be rejected as Unsupported.
TEST(Provided, LoadModelRejectsNonDivisibleHeads) {
  TempBin tmp("nanoinfer_bad_heads.bin");
  std::vector<uint8_t> h = make_raw_header(/*n_layers=*/4, /*dim=*/128,
                                            /*n_heads=*/5, /*n_kv_heads=*/2,
                                            /*head_dim=*/32, /*hidden_dim=*/256,
                                            /*vocab_size=*/2048);
  {
    std::ofstream out(tmp.path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(h.data()), std::streamsize(h.size()));
  }
  Result<ModelWeights> got = load_model(tmp.str());
  ASSERT_FALSE(got.has_value());
  EXPECT_EQ(got.error(), InferError::Unsupported);
}

// load_model: a dimension past the sanity ceiling (even without uint32_t
// overflow) must be rejected -- the ceilings keep the aggregate total from
// overflowing; they are not architectural limits. vocab_size = 1<<21 + 1 is
// just past the ceiling.
TEST(Provided, LoadModelRejectsDimensionPastSanityCeiling) {
  TempBin tmp("nanoinfer_bad_ceiling.bin");
  std::vector<uint8_t> h = make_raw_header(
      /*n_layers=*/4, /*dim=*/128, /*n_heads=*/4, /*n_kv_heads=*/2,
      /*head_dim=*/32, /*hidden_dim=*/256, /*vocab_size=*/(1u << 21) + 1);
  {
    std::ofstream out(tmp.path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(h.data()), std::streamsize(h.size()));
  }
  Result<ModelWeights> got = load_model(tmp.str());
  ASSERT_FALSE(got.has_value());
  EXPECT_EQ(got.error(), InferError::Unsupported);
}

// load_model: a file shorter than the 256-byte header must be rejected before
// the header is read. magic/version are deliberately valid so that, if the
// "too short" check is removed, the code continues (reads zero-filled fields
// and fails elsewhere) instead of being caught by the bad-magic check by
// coincidence -- the test really tests this branch.
TEST(Provided, LoadModelRejectsFileShorterThanHeader) {
  TempBin tmp("nanoinfer_too_short.bin");
  {
    std::ofstream out(tmp.path, std::ios::binary);
    std::vector<char> junk(64, 0);  // < kHeaderBytes(256)
    std::memcpy(junk.data(), "NIM1", 4);
    uint32_t version = 1;
    std::memcpy(junk.data() + 4, &version, 4);
    out.write(junk.data(), std::streamsize(junk.size()));
  }
  Result<ModelWeights> got = load_model(tmp.str());
  ASSERT_FALSE(got.has_value());
  EXPECT_EQ(got.error(), InferError::BadModelFile);
}

// load_model: the ceiling tests above push one field past its limit at a time
// and cannot catch a combined bug where every field is valid on its own but
// all seven at their ceilings push the aggregate total towards size_t
// overflow -- an overflowed total may come out small and let the length check
// pass. Here all seven dimension fields sit at their ceilings at once
// (n_heads==n_kv_heads==1024 passes the GQA check) and the file is only the
// 256-byte header with no tensor data: a correct total is huge, 256 bytes
// cannot match, so BadModelFile is certain; only an overflowed product that
// happens to be small could fool this.
TEST(Provided, LoadModelRejectsAllCeilingsAtOnce) {
  TempBin tmp("nanoinfer_all_ceilings.bin");
  std::vector<uint8_t> h = make_raw_header(
      /*n_layers=*/256, /*dim=*/(1u << 16), /*n_heads=*/(1u << 10),
      /*n_kv_heads=*/(1u << 10), /*head_dim=*/(1u << 10),
      /*hidden_dim=*/(1u << 18), /*vocab_size=*/(1u << 21));
  {
    std::ofstream out(tmp.path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(h.data()), std::streamsize(h.size()));
  }
  Result<ModelWeights> got = load_model(tmp.str());
  ASSERT_FALSE(got.has_value());
  EXPECT_EQ(got.error(), InferError::BadModelFile);
}
