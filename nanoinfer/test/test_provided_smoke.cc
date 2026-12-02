// Wiring check: the library builds and Result expresses both success and failure.
#include <gtest/gtest.h>
#include "nanoinfer/result.h"

TEST(Provided, ResultCarriesValueAndError) {
  nanoinfer::Result<int> ok = 42;
  ASSERT_TRUE(ok.has_value());
  EXPECT_EQ(*ok, 42);

  nanoinfer::Result<int> bad = std::unexpected(nanoinfer::InferError::BadModelFile);
  ASSERT_FALSE(bad.has_value());
  EXPECT_EQ(bad.error(), nanoinfer::InferError::BadModelFile);
}
