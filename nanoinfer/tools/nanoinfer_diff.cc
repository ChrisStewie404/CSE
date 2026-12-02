// Compares two dumps and reports the first divergence with both full lines.
//
// Input is one `pos token ...` line per position, as written by nanoinfer_dump
// and by tools/oracle.py. Only the token column is compared.
//
// Exit code: 0 no divergence / 1 divergence or length mismatch / 2 usage or
// file error, so it can be used from scripts.
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

namespace {

/// One dump line: pos, token, and the full line kept verbatim for the report.
struct DumpLine {
  size_t pos = 0;
  unsigned long token = 0;
  std::string raw;
};

/// Reads one dump. Skips blank lines and '#' comments and takes the first two
/// whitespace-separated fields of each line. Returns false if any line has
/// fewer than two fields, rather than a silently misaligned comparison
/// that reports a false "divergence at pos=0".
bool read_dump(const std::string& path, std::vector<DumpLine>& out) {
  std::ifstream in(path);
  if (!in) {
    std::fprintf(stderr, "cannot open %s\n", path.c_str());
    return false;
  }
  std::string line;
  size_t lineno = 0;
  while (std::getline(in, line)) {
    ++lineno;
    // Strip a trailing \r so CRLF files do not leak stray characters into the report.
    while (!line.empty() && (line.back() == '\r' || line.back() == '\n'))
      line.pop_back();
    const size_t first = line.find_first_not_of(" \t");
    if (first == std::string::npos || line[first] == '#') continue;

    size_t used = 0;
    unsigned long pos = 0;
    unsigned long token = 0;
    try {
      pos = std::stoul(line.substr(first), &used);
      token = std::stoul(line.substr(first + used));
    } catch (...) {
      // std::stoul reports failure by exception; translate it to bool here so
      // no exception crosses the function boundary (CLAUDE.md's no-exception
      // rule is about our own fallible operations).
      std::fprintf(stderr, "%s:%zu is not `pos token ...` format: %s\n", path.c_str(),
                   lineno, line.c_str());
      return false;
    }
    out.push_back({size_t(pos), token, line});
  }
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 3) {
    std::fputs(
        "usage: nanoinfer_diff <a.dump> <b.dump>\n"
        "  either file may be nanoinfer_dump output or oracle.py --top-k output.\n",
        stderr);
    return 2;
  }

  std::vector<DumpLine> a, b;
  if (!read_dump(argv[1], a) || !read_dump(argv[2], b)) return 2;

  const size_t limit = a.size() < b.size() ? a.size() : b.size();
  for (size_t i = 0; i < limit; ++i) {
    if (a[i].token == b[i].token) continue;
    std::printf("first divergence at pos=%zu\n", a[i].pos);
    std::printf("  %s: %s\n", argv[1], a[i].raw.c_str());
    std::printf("  %s: %s\n", argv[2], b[i].raw.c_str());
    return 1;
  }

  if (a.size() != b.size()) {
    std::printf(
        "length mismatch: %s has %zu positions, %s has %zu; "
        "first %zu positions identical\n",
        argv[1], a.size(), argv[2], b.size(), limit);
    return 1;
  }

  std::printf("no divergence (%zu positions)\n", a.size());
  return 0;
}
