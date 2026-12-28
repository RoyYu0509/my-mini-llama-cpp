#include <gtest/gtest.h>

#include <cmath>
#include <complex>
#include <cstddef>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "mini_llama/ops.hpp"
#include "mini_llama/tensor.hpp"

namespace {

using mini_llama::add;
using mini_llama::linear;
using mini_llama::matmul;
using mini_llama::mul;
using mini_llama::rmsnorm;
using mini_llama::rope;
using mini_llama::RopeType;
using mini_llama::silu;
using mini_llama::softmax;
using mini_llama::swiglu;
using mini_llama::Tensor;

std::string format_indices(const std::vector<std::size_t> &indices) {
  std::string out = "[";
  for (std::size_t i = 0; i < indices.size(); ++i) {
    if (i > 0) {
      out += ", ";
    }
    out += std::to_string(indices[i]);
  }
  out += "]";
  return out;
}

template <typename Fn>
::testing::AssertionResult
check_invalid_arg(const char * /*expr_str*/, const char * /*substr_str*/,
                  Fn &&fn, const std::string &substr) {
  try {
    fn();
    return ::testing::AssertionFailure()
           << "Expected: std::invalid_argument containing \"" << substr
           << "\"\n"
           << "Actual:   threw nothing";
  } catch (const std::invalid_argument &e) {
    if (std::string(e.what()).find(substr) != std::string::npos) {
      return ::testing::AssertionSuccess();
    }
    return ::testing::AssertionFailure()
           << "Expected: std::invalid_argument containing \"" << substr
           << "\"\n"
           << "Actual:   std::invalid_argument (\"" << e.what() << "\")";
  } catch (const std::exception &e) {
    return ::testing::AssertionFailure()
           << "Expected: std::invalid_argument containing \"" << substr
           << "\"\n"
           << "Actual:   other std::exception (\"" << e.what() << "\")";
  }
}

#define EXPECT_INVALID_ARG(expr, substr)                                       \
  EXPECT_PRED_FORMAT2(check_invalid_arg, [&] { (void)(expr); }, substr)

void expect_tensor_allclose(const Tensor &actual, const Tensor &expected,
                            float rtol = 1e-5f, float atol = 1e-6f) {
  ASSERT_EQ(actual.shape(), expected.shape());

  const auto &shape = actual.shape();
  std::vector<std::size_t> idx(shape.size(), 0);

  for (std::size_t flat = 0; flat < actual.size(); ++flat) {
    const float a = actual.at(idx);
    const float e = expected.at(idx);
    const float tol = atol + rtol * std::fabs(e);

    EXPECT_TRUE(std::isfinite(a))
        << "Non-finite actual value at " << format_indices(idx) << ": " << a;
    EXPECT_LE(std::fabs(a - e), tol)
        << "Mismatch at " << format_indices(idx) << ": actual=" << a
        << ", expected=" << e << ", tol=" << tol;

    for (std::size_t d = shape.size(); d-- > 0;) {
      if (++idx[d] < shape[d]) {
        break;
      }
      idx[d] = 0;
    }
  }
}

// ============================================================================
// matmul
// ============================================================================

TEST(OpsMatmulTest, IntegerValuesExact) {
  // [2, 3] x [3, 2] -> [2, 2]
  const Tensor a({2, 3}, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f});
  const Tensor b({3, 2}, {7.0f, 8.0f, 9.0f, 10.0f, 11.0f, 12.0f});
  const Tensor expected({2, 2}, {58.0f, 64.0f, 139.0f, 154.0f});

  expect_tensor_allclose(matmul(a, b), expected);
}

TEST(OpsMatmulTest, FloatValuesWithNegatives) {
  const Tensor a({2, 3}, {0.5f, -1.25f, 2.0f, -0.75f, 1.5f, 0.25f});
  const Tensor b({3, 2}, {1.5f, -0.5f, 0.25f, 2.0f, -1.0f, 0.75f});
  const Tensor expected({2, 2}, {-1.5625f, -1.25f, -1.0f, 3.5625f});

  expect_tensor_allclose(matmul(a, b), expected);
}

TEST(OpsMatmulTest, SupportsTransposedNonContiguousInputs) {
  // a_raw: [3, 2], a_t = a_raw^T: [2, 3] = [[1, 3, 5], [2, 4, 6]]
  // b_raw: [2, 3], b_t = b_raw^T: [3, 2] = [[1, 4], [2, 5], [3, 6]]
  const Tensor a_raw({3, 2}, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f});
  const Tensor b_raw({2, 3}, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f});
  const Tensor expected({2, 2}, {22.0f, 49.0f, 28.0f, 64.0f});

  expect_tensor_allclose(matmul(a_raw.transpose(0, 1), b_raw.transpose(0, 1)),
                         expected);
}

TEST(OpsMatmulTest, ThrowsOnInvalidRankOrShapeMismatch) {
  const Tensor v1d({3}, {1.0f, 2.0f, 3.0f});
  const Tensor m2x3({2, 3}, 1.0f);
  const Tensor m2x2({2, 2}, 1.0f);
  const Tensor t3d({1, 2, 3}, 1.0f);

  EXPECT_INVALID_ARG(matmul(v1d, m2x3), "matmul:");
  EXPECT_INVALID_ARG(matmul(m2x3, v1d), "matmul:");
  EXPECT_INVALID_ARG(matmul(t3d, m2x3), "matmul:");
  EXPECT_INVALID_ARG(matmul(m2x3, m2x2), "matmul:");
}

// ============================================================================
// linear: y = x * weight^T
// ============================================================================

TEST(OpsLinearTest, IntegerValues1DAnd2D) {
  const Tensor weight({2, 3}, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f});

  // 1D: [3] -> [2]
  const Tensor x1d({3}, {2.0f, 3.0f, 4.0f});
  const Tensor expected1d({2}, {20.0f, 47.0f});
  expect_tensor_allclose(linear(x1d, weight), expected1d);

  // 2D: [2, 3] -> [2, 2]
  const Tensor x2d({2, 3}, {2.0f, 3.0f, 4.0f, 1.0f, 0.0f, -1.0f});
  const Tensor expected2d({2, 2}, {20.0f, 47.0f, -2.0f, -2.0f});
  expect_tensor_allclose(linear(x2d, weight), expected2d);
}

TEST(OpsLinearTest, FloatValues1DAnd2D) {
  const Tensor weight({2, 3}, {0.5f, -1.0f, 0.25f, 1.5f, 0.5f, -0.75f});

  const Tensor x1d({3}, {-0.5f, 1.25f, 2.0f});
  const Tensor expected1d({2}, {-1.0f, -1.625f});
  expect_tensor_allclose(linear(x1d, weight), expected1d);

  const Tensor x2d({2, 3}, {-0.5f, 1.25f, 2.0f, 1.0f, -0.25f, 0.5f});
  const Tensor expected2d({2, 2}, {-1.0f, -1.625f, 0.875f, 1.0f});
  expect_tensor_allclose(linear(x2d, weight), expected2d);
}

TEST(OpsLinearTest, SupportsTransposedWeight) {
  // w_raw: [3, 2], w_t = w_raw^T: [2, 3] = [[1, 3, 5], [2, 4, 6]]
  const Tensor x({3}, {1.0f, 2.0f, 3.0f});
  const Tensor w_raw({3, 2}, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f});
  const Tensor expected({2}, {22.0f, 28.0f});

  expect_tensor_allclose(linear(x, w_raw.transpose(0, 1)), expected);
}

TEST(OpsLinearTest, ThrowsOnInvalidRankOrShapeMismatch) {
  const Tensor x1d({3}, 1.0f);
  const Tensor x3d({1, 1, 3}, 1.0f);
  const Tensor w1d({3}, 1.0f);
  const Tensor w_bad({2, 4}, 1.0f);

  EXPECT_INVALID_ARG(linear(x3d, Tensor({2, 3}, 1.0f)), "linear:");
  EXPECT_INVALID_ARG(linear(x1d, w1d), "linear:");
  EXPECT_INVALID_ARG(linear(x1d, w_bad), "linear:");
}

// ============================================================================
// rmsnorm
// ============================================================================

TEST(OpsRmsNormTest, IntegerValuesWithExactAndDefaultEps) {
  // x = [3, 4], mean(x^2) = 12.5; with eps = 3.5 -> sqrt(16) = 4 -> scale =
  // 0.25
  const Tensor x({2}, {3.0f, 4.0f});
  const Tensor weight({2}, {1.0f, 2.0f});

  expect_tensor_allclose(rmsnorm(x, weight, 3.5f), Tensor({2}, {0.75f, 2.0f}));
  expect_tensor_allclose(rmsnorm(x, weight),
                         Tensor({2}, {0.8485278f, 2.2627408f}));
}

TEST(OpsRmsNormTest, FloatValuesAndZeroInput) {
  const Tensor x({3}, {-1.5f, 0.5f, 2.25f});
  const Tensor weight({3}, {0.5f, -1.0f, 1.5f});
  const Tensor expected({3}, {-0.4723766f, -0.3149177f, 2.1256945f});

  expect_tensor_allclose(rmsnorm(x, weight, 1e-5f), expected);

  // All-zero input must stay finite (zero), not divide by zero.
  const Tensor zeros({3}, 0.0f);
  expect_tensor_allclose(rmsnorm(zeros, weight, 1e-5f), Tensor({3}, 0.0f));
}

TEST(OpsRmsNormTest, ThrowsOnInvalidRankShapeOrEps) {
  const Tensor x({3}, 1.0f);
  const Tensor w({3}, 1.0f);
  const Tensor m2d({1, 3}, 1.0f);
  const Tensor w_bad({4}, 1.0f);

  EXPECT_INVALID_ARG(rmsnorm(m2d, w), "rmsnorm:");
  EXPECT_INVALID_ARG(rmsnorm(x, m2d), "rmsnorm:");
  EXPECT_INVALID_ARG(rmsnorm(x, w_bad), "rmsnorm:");

  EXPECT_INVALID_ARG(rmsnorm(x, w, 0.0f), "rmsnorm:");
  EXPECT_INVALID_ARG(rmsnorm(x, w, -1e-5f), "rmsnorm:");
  EXPECT_INVALID_ARG(rmsnorm(x, w, std::numeric_limits<float>::quiet_NaN()),
                     "rmsnorm:");
  EXPECT_INVALID_ARG(rmsnorm(x, w, std::numeric_limits<float>::infinity()),
                     "rmsnorm:");
}

// ============================================================================
// softmax
// ============================================================================

TEST(OpsSoftmaxTest, IntegerAndFloatValues) {
  const Tensor x_int({3}, {0.0f, -1.0f, -2.0f});
  const Tensor expected_int({3}, {0.6652410f, 0.2447285f, 0.0900306f});
  expect_tensor_allclose(softmax(x_int), expected_int);

  const Tensor x_flt({3}, {-0.5f, 1.25f, 0.25f});
  const Tensor expected_flt({3}, {0.1127192f, 0.6486542f, 0.2386266f});
  expect_tensor_allclose(softmax(x_flt), expected_flt);

  // Single-element tensor -> probability 1.0
  expect_tensor_allclose(softmax(Tensor({1}, 42.0f)), Tensor({1}, 1.0f));
}

TEST(OpsSoftmaxTest, NumericallyStableUnderLargeShifts) {
  const Tensor expected({3}, {0.6652410f, 0.2447285f, 0.0900306f});

  const Tensor high({3}, {1000.0f, 999.0f, 998.0f});
  const Tensor low({3}, {-1000.0f, -1001.0f, -1002.0f});
  const Tensor tie({2}, {1000.0f, 1000.0f});

  const Tensor out_high = softmax(high);
  const Tensor out_low = softmax(low);
  const Tensor out_tie = softmax(tie);

  expect_tensor_allclose(out_high, expected);
  expect_tensor_allclose(out_low, expected);
  expect_tensor_allclose(out_tie, Tensor({2}, {0.5f, 0.5f}));

  float sum_high = 0.0f;
  for (std::size_t i = 0; i < out_high.size(); ++i) {
    sum_high += out_high.at({i});
  }
  EXPECT_NEAR(sum_high, 1.0f, 1e-5f);
}

TEST(OpsSoftmaxTest, ThrowsOnNon1DInput) {
  EXPECT_INVALID_ARG(softmax(Tensor({2, 3}, 1.0f)), "softmax:");
}

// ============================================================================
// silu
// ============================================================================

TEST(OpsSiluTest, IntegerFloatAndNonContiguous) {
  const Tensor x_int({4}, {-2.0f, 0.0f, 1.0f, 2.0f});
  const Tensor expected_int({4}, {-0.2384058f, 0.0f, 0.7310586f, 1.7615942f});
  expect_tensor_allclose(silu(x_int), expected_int);

  const Tensor x_flt({2, 2}, {-1.5f, -0.25f, 0.75f, 2.5f});
  const Tensor expected_flt({2, 2},
                            {-0.2736383f, -0.1094559f, 0.5093840f, 2.3103545f});
  expect_tensor_allclose(silu(x_flt), expected_flt);

  // Non-contiguous transposed 2x2: [[-1.5, 0.75], [-0.25, 2.5]]
  const Tensor expected_t({2, 2},
                          {-0.2736383f, 0.5093840f, -0.1094559f, 2.3103545f});
  expect_tensor_allclose(silu(x_flt.transpose(0, 1)), expected_t);

  // Large negative input underflows cleanly to 0, not NaN.
  expect_tensor_allclose(silu(Tensor({2}, {-100.0f, 100.0f})),
                         Tensor({2}, {0.0f, 100.0f}));
}

// ============================================================================
// add & mul
// ============================================================================

TEST(OpsElementwiseTest, AddIntegerFloatAndNonContiguous) {
  const Tensor a_int({2, 2}, {1.0f, 2.0f, 3.0f, 4.0f});
  const Tensor b_int({2, 2}, {10.0f, 20.0f, 30.0f, 40.0f});
  expect_tensor_allclose(add(a_int, b_int),
                         Tensor({2, 2}, {11.0f, 22.0f, 33.0f, 44.0f}));

  const Tensor a_flt({3}, {-1.25f, 0.5f, 2.75f});
  const Tensor b_flt({3}, {0.75f, -1.5f, 0.25f});
  expect_tensor_allclose(add(a_flt, b_flt), Tensor({3}, {-0.5f, -1.0f, 3.0f}));

  // Non-contiguous: a_int^T = [[1, 3], [2, 4]]
  expect_tensor_allclose(add(a_int.transpose(0, 1), b_int),
                         Tensor({2, 2}, {11.0f, 23.0f, 32.0f, 44.0f}));
}

TEST(OpsElementwiseTest, MulIntegerFloatAndNonContiguous) {
  const Tensor a_int({2, 2}, {2.0f, 3.0f, 4.0f, 5.0f});
  const Tensor b_int({2, 2}, {10.0f, -1.0f, 0.0f, 2.0f});
  expect_tensor_allclose(mul(a_int, b_int),
                         Tensor({2, 2}, {20.0f, -3.0f, 0.0f, 10.0f}));

  const Tensor a_flt({3}, {-1.5f, 0.25f, 2.5f});
  const Tensor b_flt({3}, {0.5f, -4.0f, 0.2f});
  expect_tensor_allclose(mul(a_flt, b_flt), Tensor({3}, {-0.75f, -1.0f, 0.5f}));

  // Non-contiguous: a_int^T = [[2, 4], [3, 5]]
  expect_tensor_allclose(mul(a_int.transpose(0, 1), b_int),
                         Tensor({2, 2}, {20.0f, -4.0f, 0.0f, 10.0f}));
}

TEST(OpsElementwiseTest, ThrowsOnShapeOrRankMismatchNoBroadcasting) {
  const Tensor v3({3}, 1.0f);
  const Tensor v4({4}, 1.0f);
  const Tensor m1x3({1, 3}, 1.0f);
  const Tensor m2x3({2, 3}, 1.0f);
  const Tensor m3x2({3, 2}, 1.0f);

  EXPECT_INVALID_ARG(add(v3, v4), "add:");
  EXPECT_INVALID_ARG(add(v3, m1x3), "add:");
  EXPECT_INVALID_ARG(add(m1x3, m2x3), "add:");
  EXPECT_INVALID_ARG(add(m2x3, m3x2), "add:");

  EXPECT_INVALID_ARG(mul(v3, v4), "mul:");
  EXPECT_INVALID_ARG(mul(v3, m1x3), "mul:");
  EXPECT_INVALID_ARG(mul(m1x3, m2x3), "mul:");
  EXPECT_INVALID_ARG(mul(m2x3, m3x2), "mul:");
}

// ============================================================================
// swiglu
// ============================================================================

TEST(OpsSwiGLUTest, IntegerAndFloatValues1DAnd2D) {
  // 1D: y[i] = silu(gate[i]) * up[i]
  const Tensor gate_int({4}, {-2.0f, 0.0f, 1.0f, 2.0f});
  const Tensor up_int({4}, {3.0f, 5.0f, -2.0f, 4.0f});
  const Tensor expected_int({4}, {-0.7152175f, 0.0f, -1.4621172f, 7.0463766f});
  expect_tensor_allclose(swiglu(gate_int, up_int), expected_int);

  // 2D float values
  const Tensor gate_flt({2, 2}, {-1.5f, -0.25f, 0.75f, 2.5f});
  const Tensor up_flt({2, 2}, {0.5f, -4.0f, 2.0f, -0.5f});
  const Tensor expected_flt({2, 2},
                            {-0.1368191f, 0.4378235f, 1.0187680f, -1.1551773f});
  expect_tensor_allclose(swiglu(gate_flt, up_flt), expected_flt);
}

TEST(OpsSwiGLUTest, ThrowsOnShapeOrRankMismatch) {
  const Tensor v3({3}, 1.0f);
  const Tensor v4({4}, 1.0f);
  const Tensor m1x3({1, 3}, 1.0f);
  const Tensor m2x3({2, 3}, 1.0f);
  const Tensor m3x2({3, 2}, 1.0f);

  EXPECT_INVALID_ARG(swiglu(v3, v4), "swiglu:");
  EXPECT_INVALID_ARG(swiglu(v3, m1x3), "swiglu:");
  EXPECT_INVALID_ARG(swiglu(m1x3, m2x3), "swiglu:");
  EXPECT_INVALID_ARG(swiglu(m2x3, m3x2), "swiglu:");
}

// ============================================================================
// rope
// ============================================================================

TEST(OpsRopeTest, PositionZeroIsIdentity) {
  const Tensor x({2, 4}, {1.0f, 2.0f, 3.0f, 4.0f, -0.5f, 1.5f, 0.25f, -2.0f});

  expect_tensor_allclose(rope(x, 0), x);
  expect_tensor_allclose(rope(x, 0, 10000.0f, RopeType::NeoX), x);
}

TEST(OpsRopeTest, NormalAndNeoXValues) {
  // [n_heads=2, head_dim=4], pos=1, default theta=10000.0f
  const Tensor x({2, 4}, {1.0f, 2.0f, 3.0f, 4.0f, -0.5f, 1.5f, 0.25f, -2.0f});

  const Tensor expected_normal({2, 4},
                               {-1.1426397f, 1.9220756f, 2.9598507f, 4.0297995f,
                                -1.5323576f, 0.3897180f, 0.2699872f,
                                -1.9974000f});
  expect_tensor_allclose(rope(x, 1, 10000.0f, RopeType::Normal),
                         expected_normal);

  const Tensor expected_neox({2, 4},
                             {-1.9841106f, 1.9599007f, 2.4623779f, 4.0197997f,
                              -0.4805189f, 1.5199247f, -0.2856599f,
                              -1.9849003f});
  expect_tensor_allclose(rope(x, 1, 10000.0f, RopeType::NeoX), expected_neox);

  // Custom theta=100.0f, pos=2 so both frequency pairs rotate noticeably
  const Tensor x_single({1, 4}, {1.0f, 2.0f, 3.0f, 4.0f});
  const Tensor expected_normal_p2({1, 4},
                                  {-2.2347417f, 0.0770038f, 2.1455224f,
                                   4.5162743f});
  const Tensor expected_neox_p2({1, 4},
                                {-3.1440391f, 1.1654558f, -0.3391431f,
                                 4.3176050f});
  expect_tensor_allclose(rope(x_single, 2, 100.0f, RopeType::Normal),
                         expected_normal_p2);
  expect_tensor_allclose(rope(x_single, 2, 100.0f, RopeType::NeoX),
                         expected_neox_p2);
}

TEST(OpsRopeTest, ThrowsOnInvalidRankOrOddHeadDim) {
  const Tensor t1d({4}, 1.0f);
  const Tensor t3d({1, 2, 4}, 1.0f);
  const Tensor odd_dim1({2, 1}, 1.0f);
  const Tensor odd_dim3({2, 3}, 1.0f);

  EXPECT_INVALID_ARG(rope(t1d, 1), "rope:");
  EXPECT_INVALID_ARG(rope(t3d, 1), "rope:");
  EXPECT_INVALID_ARG(rope(odd_dim1, 1), "rope:");
  EXPECT_INVALID_ARG(rope(odd_dim3, 1), "rope:");
}

class OpsRopeFixture : public ::testing::Test {
protected:
  static Tensor make_tensor(std::size_t n_heads, std::size_t head_dim,
                            std::uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
    std::vector<float> values(n_heads * head_dim);
    for (float &v : values) {
      v = dist(rng);
    }
    return Tensor({n_heads, head_dim}, std::move(values));
  }

  static Tensor reference_rope_complex(const Tensor &x, std::size_t pos,
                                       float theta, RopeType type) {
    const std::size_t n_heads = x.shape()[0];
    const std::size_t head_dim = x.shape()[1];
    const std::size_t half = head_dim / 2;
    std::vector<float> out(x.size());

    for (std::size_t h = 0; h < n_heads; ++h) {
      for (std::size_t i = 0; i < half; ++i) {
        const std::size_t i0 = (type == RopeType::Normal) ? 2 * i : i;
        const std::size_t i1 =
            (type == RopeType::Normal) ? 2 * i + 1 : i + half;
        const double angle =
            static_cast<double>(pos) /
            std::pow(static_cast<double>(theta),
                     2.0 * static_cast<double>(i) / static_cast<double>(head_dim));
        const std::complex<double> z(x.at({h, i0}), x.at({h, i1}));
        const std::complex<double> rotated = z * std::polar(1.0, angle);
        out[h * head_dim + i0] = static_cast<float>(rotated.real());
        out[h * head_dim + i1] = static_cast<float>(rotated.imag());
      }
    }
    return Tensor(x.shape(), std::move(out));
  }

  static double head_dot(const Tensor &a, const Tensor &b, std::size_t h) {
    const std::size_t head_dim = a.shape()[1];
    double sum = 0.0;
    for (std::size_t d = 0; d < head_dim; ++d) {
      sum += static_cast<double>(a.at({h, d})) *
             static_cast<double>(b.at({h, d}));
    }
    return sum;
  }
};

TEST_F(OpsRopeFixture, MatchesComplexReferenceAcrossShapes) {
  struct Case {
    std::size_t n_heads;
    std::size_t head_dim;
    std::size_t pos;
    float theta;
  };
  const std::vector<Case> cases = {
      {1, 2, 3, 10000.0f},
      {2, 4, 7, 100.0f},
      {4, 16, 13, 10000.0f},
      {8, 64, 42, 500000.0f},
  };

  for (const auto &c : cases) {
    const Tensor x = make_tensor(c.n_heads, c.head_dim,
                                 static_cast<std::uint32_t>(c.n_heads * 1000 +
                                                            c.head_dim + c.pos));
    for (RopeType type : {RopeType::Normal, RopeType::NeoX}) {
      const Tensor expected =
          reference_rope_complex(x, c.pos, c.theta, type);
      expect_tensor_allclose(rope(x, c.pos, c.theta, type), expected);
    }
  }
}

TEST_F(OpsRopeFixture, PreservesNormPerHeadAcrossShapesAndPositions) {
  const std::vector<std::pair<std::size_t, std::size_t>> shapes = {
      {1, 2}, {3, 8}, {4, 32}, {8, 128},
  };

  for (const auto &[n_heads, head_dim] : shapes) {
    const Tensor x = make_tensor(n_heads, head_dim, 2026u);
    for (std::size_t pos : {0uz, 1uz, 19uz, 127uz}) {
      for (RopeType type : {RopeType::Normal, RopeType::NeoX}) {
        const Tensor y = rope(x, pos, 10000.0f, type);
        for (std::size_t h = 0; h < n_heads; ++h) {
          const double orig_norm_sq = head_dot(x, x, h);
          const double rot_norm_sq = head_dot(y, y, h);
          EXPECT_NEAR(rot_norm_sq, orig_norm_sq, 1e-4 * (1.0 + orig_norm_sq))
              << "shape=[" << n_heads << ", " << head_dim << "] pos=" << pos
              << " head=" << h;
        }
      }
    }
  }
}

TEST_F(OpsRopeFixture, DotProductDependsOnlyOnRelativePosition) {
  struct ShapeCase {
    std::size_t n_heads;
    std::size_t head_dim;
  };
  const std::vector<ShapeCase> shapes = {{2, 4}, {4, 16}, {8, 64}};

  for (const auto &s : shapes) {
    const Tensor q = make_tensor(s.n_heads, s.head_dim, 17u);
    const Tensor k = make_tensor(s.n_heads, s.head_dim, 42u);

    for (RopeType type : {RopeType::Normal, RopeType::NeoX}) {
      // Same position: <RoPE(q, p), RoPE(k, p)> == <q, k>
      const Tensor q_p = rope(q, 11, 10000.0f, type);
      const Tensor k_p = rope(k, 11, 10000.0f, type);
      for (std::size_t h = 0; h < s.n_heads; ++h) {
        const double base_dot = head_dot(q, k, h);
        const double same_pos_dot = head_dot(q_p, k_p, h);
        EXPECT_NEAR(same_pos_dot, base_dot, 1e-4 * (1.0 + std::fabs(base_dot)));
      }

      // Shifted positions: <RoPE(q, p_q + delta), RoPE(k, p_k + delta)>
      //                 == <RoPE(q, p_q),         RoPE(k, p_k)>
      constexpr std::size_t p_q = 5;
      constexpr std::size_t p_k = 2;
      constexpr std::size_t delta = 37;
      const Tensor q0 = rope(q, p_q, 1000.0f, type);
      const Tensor k0 = rope(k, p_k, 1000.0f, type);
      const Tensor q1 = rope(q, p_q + delta, 1000.0f, type);
      const Tensor k1 = rope(k, p_k + delta, 1000.0f, type);

      for (std::size_t h = 0; h < s.n_heads; ++h) {
        const double dot0 = head_dot(q0, k0, h);
        const double dot1 = head_dot(q1, k1, h);
        EXPECT_NEAR(dot1, dot0, 1e-4 * (1.0 + std::fabs(dot0)))
            << "shape=[" << s.n_heads << ", " << s.head_dim << "] head=" << h;
      }
    }
  }
}

TEST_F(OpsRopeFixture, SupportsNonContiguousInputAndValidatesParams) {
  const Tensor raw = make_tensor(16, 4, 99u);
  const Tensor transposed = raw.transpose(0, 1); // [4, 16], non-contiguous

  for (RopeType type : {RopeType::Normal, RopeType::NeoX}) {
    const Tensor expected =
        reference_rope_complex(transposed, 9, 10000.0f, type);
    expect_tensor_allclose(rope(transposed, 9, 10000.0f, type), expected);
  }

  const Tensor valid({2, 4}, 1.0f);
  EXPECT_INVALID_ARG(rope(valid, 1, 0.0f), "rope:");
  EXPECT_INVALID_ARG(rope(valid, 1, -100.0f), "rope:");
  EXPECT_INVALID_ARG(rope(valid, 1, std::numeric_limits<float>::quiet_NaN()),
                     "rope:");
  EXPECT_INVALID_ARG(rope(valid, 1, std::numeric_limits<float>::infinity()),
                     "rope:");
}

// ============================================================================
// Immutability & No-Aliasing
// ============================================================================

TEST(OpsSafetyTest, OutputsDoNotMutateOrAliasInputs) {
  const Tensor x({3}, {1000.0f, 999.0f, 998.0f});
  const Tensor w({3}, {1.0f, 2.0f, 3.0f});
  const std::vector<float> x_snapshot = x.data();
  const std::vector<float> w_snapshot = w.data();

  Tensor sm = softmax(x);
  Tensor rn = rmsnorm(x, w);
  Tensor si = silu(x);
  Tensor ad = add(x, w);
  Tensor mu = mul(x, w);

  EXPECT_EQ(x.data(), x_snapshot);
  EXPECT_EQ(w.data(), w_snapshot);

  // Mutating returned outputs must never affect inputs.
  sm.at({0}) = -999.0f;
  rn.at({0}) = -999.0f;
  si.at({0}) = -999.0f;
  ad.at({0}) = -999.0f;
  mu.at({0}) = -999.0f;

  EXPECT_EQ(x.data(), x_snapshot);
  EXPECT_EQ(w.data(), w_snapshot);
  EXPECT_NE(sm.data().data(), x.data().data());
  EXPECT_NE(ad.data().data(), x.data().data());
}

} // namespace
