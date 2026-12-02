// Smoke test for the vendored dependencies: both single-header libraries
// compile and run their basic usage under this repo's C++23 setup. A broken
// upgrade goes red here first.
#include <gtest/gtest.h>

#include <string>

#include "httplib.h"
#include "nlohmann/json.hpp"

TEST(Provided, NlohmannParsesAndSerializes) {
  const nlohmann::json j = nlohmann::json::parse(R"({"a":[1,2],"b":"x"})");
  EXPECT_EQ(j["a"][1].get<int>(), 2);
  EXPECT_EQ(j["b"].get<std::string>(), "x");
  EXPECT_EQ(j.dump(), R"({"a":[1,2],"b":"x"})");
}

TEST(Provided, NlohmannEscapesQuotesAndNewlines) {
  // Tool arguments carry code; escaping is the main reason for this library.
  nlohmann::json j;
  j["s"] = "he said \"hi\"\nline2\\end";
  EXPECT_EQ(j.dump(), R"({"s":"he said \"hi\"\nline2\\end"})");
}

TEST(Provided, HttplibServerConstructs) {
  // Construct only, no listen: checks the header works here without a port.
  httplib::Server srv;
  EXPECT_TRUE(srv.is_valid());
}
