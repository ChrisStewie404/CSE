// Implementation of profile.h. When disabled all three functions are empty
// and cost nothing at runtime.
#include "nanoinfer/profile.h"

#include <map>
#include <mutex>

namespace nanoinfer::profile {
namespace {

/// tag -> accumulated nanoseconds. One lock rather than thread_local: the
/// engine is multithreaded, and the profile build is not used for speedup
/// measurements, so the lock cost does not matter.
std::mutex& mu() {
  static std::mutex m;
  return m;
}

std::map<std::string, unsigned long long>& totals() {
  static std::map<std::string, unsigned long long> t;
  return t;
}

/// Empty prefix -> tags without '.' (the six kernels); otherwise tags that
/// start with prefix.
bool in_group(const std::string& tag, std::string_view prefix) {
  return prefix.empty() ? tag.find('.') == std::string::npos
                        : tag.starts_with(prefix);
}

}  // namespace

#ifdef NANOINFER_PROFILE_ENABLED

void add_ns(const char* tag, unsigned long long ns) {
  const std::lock_guard<std::mutex> lock(mu());
  totals()[tag] += ns;
}

void reset() {
  const std::lock_guard<std::mutex> lock(mu());
  totals().clear();
}

std::vector<std::pair<std::string, double>> report(std::string_view prefix) {
  const std::lock_guard<std::mutex> lock(mu());
  unsigned long long sum = 0;
  for (const auto& [tag, ns] : totals())
    if (in_group(tag, prefix)) sum += ns;
  std::vector<std::pair<std::string, double>> out;
  if (sum == 0) return out;
  for (const auto& [tag, ns] : totals())
    if (in_group(tag, prefix))
      out.emplace_back(tag, 100.0 * double(ns) / double(sum));
  return out;  // std::map is sorted by tag, so this order is sorted
}

#else

void add_ns(const char*, unsigned long long) {}
void reset() {}
std::vector<std::pair<std::string, double>> report(std::string_view) { return {}; }

#endif

}  // namespace nanoinfer::profile
