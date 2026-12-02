// mmap loader for "NIM1" weight files.
// Read-only mapping sliced into spans: weights never hit the heap or get
// copied, so the 1.2 GB real model opens in constant time.
#include "nanoinfer/model.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace nanoinfer {
namespace {

/// RAII owner of a read-only mmap. The destructor munmaps; shared as
/// ModelWeights::owner, so the mapping goes when the last reference does.
class MappedFile {
 public:
  MappedFile(void* addr, size_t len) : addr_(addr), len_(len) {}
  ~MappedFile() { ::munmap(addr_, len_); }
  MappedFile(const MappedFile&) = delete;
  MappedFile& operator=(const MappedFile&) = delete;

  const uint8_t* data() const { return static_cast<const uint8_t*>(addr_); }
  size_t size() const { return len_; }

 private:
  void* addr_;
  size_t len_;
};

uint32_t read_u32(const uint8_t* p, size_t off) {
  uint32_t v;
  std::memcpy(&v, p + off, 4);
  return v;
}
float read_f32(const uint8_t* p, size_t off) {
  float v;
  std::memcpy(&v, p + off, 4);
  return v;
}

constexpr size_t kHeaderBytes = 256;

}  // namespace

Result<ModelWeights> load_model(const std::string& path) {
  int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) return std::unexpected(InferError::BadModelFile);

  struct stat st {};
  if (::fstat(fd, &st) != 0 || size_t(st.st_size) < kHeaderBytes) {
    ::close(fd);
    return std::unexpected(InferError::BadModelFile);
  }
  const size_t file_size = size_t(st.st_size);
  void* addr = ::mmap(nullptr, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
  ::close(fd);  // fd is not needed once mapped
  if (addr == MAP_FAILED) return std::unexpected(InferError::BadModelFile);

  auto owner = std::make_shared<MappedFile>(addr, file_size);
  const uint8_t* p = owner->data();

  if (std::memcmp(p, "NIM1", 4) != 0 || read_u32(p, 4) != 1)
    return std::unexpected(InferError::BadModelFile);

  ModelConfig c;
  c.n_layers = read_u32(p, 8);
  c.dim = read_u32(p, 12);
  c.n_heads = read_u32(p, 16);
  c.n_kv_heads = read_u32(p, 20);
  c.head_dim = read_u32(p, 24);
  c.hidden_dim = read_u32(p, 28);
  c.vocab_size = read_u32(p, 32);
  c.max_seq_len = read_u32(p, 36);
  c.rms_norm_eps = read_f32(p, 40);
  c.rope_theta = read_f32(p, 44);
  c.tied_embeddings = (read_u32(p, 48) & 1u) != 0;
  const uint32_t n_eos = read_u32(p, 52);
  // eos_ids must fit in the 256-byte header (56 + 4*n <= 256 -> n <= 50).
  if (n_eos > 50) return std::unexpected(InferError::BadModelFile);
  for (uint32_t i = 0; i < n_eos; ++i) c.eos_ids.push_back(read_u32(p, 56 + 4 * i));

  if (c.n_layers == 0 || c.dim == 0 || c.n_heads == 0 || c.n_kv_heads == 0 ||
      c.head_dim == 0 || c.hidden_dim == 0 || c.vocab_size == 0 ||
      c.n_heads % c.n_kv_heads != 0)
    return std::unexpected(InferError::Unsupported);

  // The products and sums below can overflow size_t on extreme values, and
  // an overflowed total could match a truncated file_size and pass the length
  // check, yielding out-of-bounds spans. These caps keep the worst-case total
  // (about 2^46 uint16_t elements) five orders of magnitude below SIZE_MAX.
  // Not an architectural limit: every Qwen3-0.6B dimension is far below.
  if (c.n_layers > 256 || c.dim > (1u << 16) || c.head_dim > (1u << 10) ||
      c.n_heads > (1u << 10) || c.n_kv_heads > (1u << 10) ||
      c.hidden_dim > (1u << 18) || c.vocab_size > (1u << 21))
    return std::unexpected(InferError::Unsupported);

  const size_t q_out = size_t(c.n_heads) * c.head_dim;
  const size_t kv_out = size_t(c.n_kv_heads) * c.head_dim;
  const size_t per_layer = size_t(c.dim)          // input_norm
                           + q_out * c.dim        // q
                           + kv_out * c.dim * 2   // k, v
                           + size_t(c.head_dim) * 2  // q_norm, k_norm
                           + size_t(c.dim) * q_out   // o
                           + size_t(c.dim)           // post_attn_norm
                           + size_t(c.hidden_dim) * c.dim * 3;  // gate, up, down
  const size_t embed_n = size_t(c.vocab_size) * c.dim;
  size_t total = embed_n + size_t(c.n_layers) * per_layer + c.dim;
  if (!c.tied_embeddings) total += embed_n;

  // Unreachable given the caps above; kept so that loosening a cap without
  // redoing the overflow arithmetic still gets caught here.
  if (total > (1ull << 48)) return std::unexpected(InferError::Unsupported);

  // Format checksum: tensors are packed without gaps, so the file length is
  // fully determined.
  if (file_size != kHeaderBytes + total * sizeof(uint16_t))
    return std::unexpected(InferError::BadModelFile);

  const uint16_t* t = reinterpret_cast<const uint16_t*>(p + kHeaderBytes);
  size_t off = 0;
  auto take = [&](size_t n) {
    std::span<const uint16_t> s(t + off, n);
    off += n;
    return s;
  };

  ModelWeights w;
  w.cfg = std::move(c);
  w.owner = std::move(owner);
  w.embed = take(embed_n);
  w.layers.reserve(w.cfg.n_layers);
  for (uint32_t i = 0; i < w.cfg.n_layers; ++i) {
    LayerWeights l;
    l.input_norm = take(w.cfg.dim);
    l.q = take(q_out * w.cfg.dim);
    l.k = take(kv_out * w.cfg.dim);
    l.v = take(kv_out * w.cfg.dim);
    l.q_norm = take(w.cfg.head_dim);
    l.k_norm = take(w.cfg.head_dim);
    l.o = take(size_t(w.cfg.dim) * q_out);
    l.post_attn_norm = take(w.cfg.dim);
    l.gate = take(size_t(w.cfg.hidden_dim) * w.cfg.dim);
    l.up = take(size_t(w.cfg.hidden_dim) * w.cfg.dim);
    l.down = take(size_t(w.cfg.dim) * w.cfg.hidden_dim);
    w.layers.push_back(l);
  }
  w.final_norm = take(w.cfg.dim);
  w.lm_head = w.cfg.tied_embeddings ? w.embed : take(embed_n);
  return w;
}

}  // namespace nanoinfer
