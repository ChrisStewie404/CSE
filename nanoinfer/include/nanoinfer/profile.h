// Compile-time timing for bench's time-breakdown table. Off by default, and
// the macros expand to nothing when off — it only takes effect in a build with
// -DNANOINFER_PROFILE=ON, so speedup numbers stay clean.
//
// Usage: `NANOINFER_PROFILE_SCOPE("attn");` adds the enclosing scope's
// duration to the running total of tag "attn".
#pragma once
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace nanoinfer::profile {

/// Adds one measured duration to the running total of tag. A no-op when off.
void add_ns(const char* tag, unsigned long long ns);

/// Clears every running total. Called before each bench scenario.
void reset();

/// Percentage each tag matching prefix takes of this group's accumulated
/// time, sorted by tag; empty when off. Grouping keeps `phase.*` and the six
/// operator tags (empty prefix = tags with no `.`) from double-counting each
/// other.
std::vector<std::pair<std::string, double>> report(std::string_view prefix = "");

}  // namespace nanoinfer::profile

#ifdef NANOINFER_PROFILE_ENABLED
#include <chrono>
namespace nanoinfer::profile {

/// RAII timer: on destruction adds its lifetime to tag's running total.
class Scope {
 public:
  explicit Scope(const char* tag)
      : tag_(tag), t0_(std::chrono::steady_clock::now()) {}
  ~Scope() {
    add_ns(tag_, (unsigned long long)
                     std::chrono::duration_cast<std::chrono::nanoseconds>(
                         std::chrono::steady_clock::now() - t0_)
                         .count());
  }
  Scope(const Scope&) = delete;
  Scope& operator=(const Scope&) = delete;

 private:
  const char* tag_;
  std::chrono::steady_clock::time_point t0_;
};

}  // namespace nanoinfer::profile

// Two levels so __LINE__ expands before ## pastes it.
#define NANOINFER_PROFILE_CAT_(a, b) a##b
#define NANOINFER_PROFILE_CAT(a, b) NANOINFER_PROFILE_CAT_(a, b)
#define NANOINFER_PROFILE_SCOPE(tag)      \
  const ::nanoinfer::profile::Scope       \
      NANOINFER_PROFILE_CAT(nanoinfer_profile_scope_, __LINE__)(tag)
#else
#define NANOINFER_PROFILE_SCOPE(tag) ((void)0)
#endif
