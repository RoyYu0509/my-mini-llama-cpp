#include <gtest/gtest.h>
#include "mini_llama/version.hpp"

TEST(TestSetUpSmoke, SetUpTest1) {
    EXPECT_EQ(1, 1);
}

TEST(TestSetUpSmoke, SetUpTest2) {
    EXPECT_EQ(mini_llama::version(), "0.1.0");
}
