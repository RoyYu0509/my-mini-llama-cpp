#include <gtest/gtest.h>

#include <cstddef>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

#include "mini_llama/buffer.hpp"
#include "mini_llama/tensor.hpp"

namespace {

using mini_llama::Buffer;
using mini_llama::Tensor;

class TensorFixture : public ::testing::Test {
protected:
  Tensor tensor{{2, 3}, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f}};
};

// ---------------------------------------------------------------------------
// Fixture tests on a shared 2x3 Tensor
// ---------------------------------------------------------------------------

TEST_F(TensorFixture, GettersReturnExpectedMetadataAndData) {
  EXPECT_EQ(tensor.shape(), (std::vector<std::size_t>{2, 3}));
  EXPECT_EQ(tensor.strides(), (std::vector<std::size_t>{3, 1}));
  EXPECT_EQ(tensor.size(), 6U);
  EXPECT_EQ(tensor.ndim(), 2U);
  EXPECT_EQ(tensor.data(), (std::vector<float>{1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f}));
}

TEST_F(TensorFixture, AtMutableReadsAndWritesElements) {
  EXPECT_FLOAT_EQ(tensor.at({0, 0}), 1.0f);
  EXPECT_FLOAT_EQ(tensor.at({0, 1}), 2.0f);
  EXPECT_FLOAT_EQ(tensor.at({0, 2}), 3.0f);
  EXPECT_FLOAT_EQ(tensor.at({1, 0}), 4.0f);
  EXPECT_FLOAT_EQ(tensor.at({1, 1}), 5.0f);
  EXPECT_FLOAT_EQ(tensor.at({1, 2}), 6.0f);

  tensor.at({0, 2}) = 30.0f;
  tensor.at({1, 0}) = 40.0f;

  EXPECT_FLOAT_EQ(tensor.at({0, 2}), 30.0f);
  EXPECT_FLOAT_EQ(tensor.at({1, 0}), 40.0f);
  EXPECT_FLOAT_EQ(tensor.data()[2], 30.0f);
  EXPECT_FLOAT_EQ(tensor.data()[3], 40.0f);
}

TEST_F(TensorFixture, AtConstReadsElementsAndMatchesAddresses) {
  const Tensor &const_tensor = tensor;

  for (std::size_t r = 0; r < 2; ++r) {
    for (std::size_t c = 0; c < 3; ++c) {
      const float expected = static_cast<float>(r * 3 + c + 1);
      EXPECT_FLOAT_EQ(const_tensor.at({r, c}), expected);
      EXPECT_EQ(&const_tensor.at({r, c}), &tensor.at({r, c}));
    }
  }
}

TEST_F(TensorFixture, AtThrowsOnWrongRankForMutableAndConst) {
  const Tensor &const_tensor = tensor;

  EXPECT_THROW((void)tensor.at({}), std::invalid_argument);
  EXPECT_THROW((void)tensor.at({0}), std::invalid_argument);
  EXPECT_THROW((void)tensor.at({0, 0, 0}), std::invalid_argument);

  EXPECT_THROW((void)const_tensor.at({}), std::invalid_argument);
  EXPECT_THROW((void)const_tensor.at({1}), std::invalid_argument);
  EXPECT_THROW((void)const_tensor.at({0, 1, 0}), std::invalid_argument);
}

TEST_F(TensorFixture, AtThrowsOnOutOfRangeIndicesForMutableAndConst) {
  const Tensor &const_tensor = tensor;

  EXPECT_THROW((void)tensor.at({2, 0}), std::out_of_range);
  EXPECT_THROW((void)tensor.at({0, 3}), std::out_of_range);
  EXPECT_THROW((void)tensor.at({100, 100}), std::out_of_range);

  EXPECT_THROW((void)const_tensor.at({2, 0}), std::out_of_range);
  EXPECT_THROW((void)const_tensor.at({0, 3}), std::out_of_range);
  EXPECT_THROW((void)const_tensor.at({2, 3}), std::out_of_range);
}

TEST_F(TensorFixture, ReshapeValidShapesAndSharesUnderlyingBuffer) {
  Tensor reshaped_3x2 = tensor.reshape({3, 2});
  EXPECT_EQ(reshaped_3x2.shape(), (std::vector<std::size_t>{3, 2}));
  EXPECT_EQ(reshaped_3x2.strides(), (std::vector<std::size_t>{2, 1}));
  EXPECT_EQ(reshaped_3x2.size(), 6U);
  EXPECT_EQ(reshaped_3x2.ndim(), 2U);

  EXPECT_FLOAT_EQ(reshaped_3x2.at({0, 0}), 1.0f);
  EXPECT_FLOAT_EQ(reshaped_3x2.at({0, 1}), 2.0f);
  EXPECT_FLOAT_EQ(reshaped_3x2.at({1, 0}), 3.0f);
  EXPECT_FLOAT_EQ(reshaped_3x2.at({1, 1}), 4.0f);
  EXPECT_FLOAT_EQ(reshaped_3x2.at({2, 0}), 5.0f);
  EXPECT_FLOAT_EQ(reshaped_3x2.at({2, 1}), 6.0f);

  // Zero-copy sharing: same address, mutation propagates, original metadata intact.
  EXPECT_EQ(&reshaped_3x2.at({0, 0}), &tensor.at({0, 0}));
  EXPECT_EQ(&reshaped_3x2.at({1, 0}), &tensor.at({0, 2}));
  reshaped_3x2.at({1, 0}) = 99.0f;
  EXPECT_FLOAT_EQ(tensor.at({0, 2}), 99.0f);
  EXPECT_EQ(tensor.shape(), (std::vector<std::size_t>{2, 3}));
  EXPECT_EQ(tensor.strides(), (std::vector<std::size_t>{3, 1}));

  // 1D and singleton-dimension reshapes.
  Tensor flat = tensor.reshape({6});
  EXPECT_EQ(flat.shape(), (std::vector<std::size_t>{6}));
  EXPECT_EQ(flat.strides(), (std::vector<std::size_t>{1}));
  EXPECT_FLOAT_EQ(flat.at({2}), 99.0f);

  Tensor reshaped_4d = tensor.reshape({1, 2, 1, 3});
  EXPECT_EQ(reshaped_4d.shape(), (std::vector<std::size_t>{1, 2, 1, 3}));
  EXPECT_EQ(reshaped_4d.strides(), (std::vector<std::size_t>{6, 3, 3, 1}));
  EXPECT_FLOAT_EQ(reshaped_4d.at({0, 0, 0, 2}), 99.0f);
  EXPECT_FLOAT_EQ(reshaped_4d.at({0, 1, 0, 2}), 6.0f);
}

TEST_F(TensorFixture, ReshapeErrorPathsKeepOriginalTensorIntact) {
  const auto original_shape = tensor.shape();
  const auto original_strides = tensor.strides();
  const auto original_data = tensor.data();

  EXPECT_THROW((void)tensor.reshape({}), std::invalid_argument);
  EXPECT_THROW((void)tensor.reshape({0, 6}), std::invalid_argument);
  EXPECT_THROW((void)tensor.reshape({2, 0}), std::invalid_argument);
  EXPECT_THROW((void)tensor.reshape({2, 2}), std::invalid_argument);
  EXPECT_THROW((void)tensor.reshape({4, 2}), std::invalid_argument);
  EXPECT_THROW(
      (void)tensor.reshape({std::numeric_limits<std::size_t>::max(), 2}),
      std::overflow_error);

  EXPECT_EQ(tensor.shape(), original_shape);
  EXPECT_EQ(tensor.strides(), original_strides);
  EXPECT_EQ(tensor.data(), original_data);
}

TEST_F(TensorFixture, TransposeSwapsShapeAndStridesAndSharesBuffer) {
  Tensor transposed = tensor.transpose(0, 1);

  EXPECT_EQ(transposed.shape(), (std::vector<std::size_t>{3, 2}));
  EXPECT_EQ(transposed.strides(), (std::vector<std::size_t>{1, 3}));
  EXPECT_EQ(transposed.size(), 6U);
  EXPECT_EQ(transposed.ndim(), 2U);

  // Original tensor metadata is unchanged.
  EXPECT_EQ(tensor.shape(), (std::vector<std::size_t>{2, 3}));
  EXPECT_EQ(tensor.strides(), (std::vector<std::size_t>{3, 1}));

  const Tensor &const_transposed = transposed;
  for (std::size_t r = 0; r < 2; ++r) {
    for (std::size_t c = 0; c < 3; ++c) {
      EXPECT_FLOAT_EQ(transposed.at({c, r}), tensor.at({r, c}));
      EXPECT_FLOAT_EQ(const_transposed.at({c, r}), tensor.at({r, c}));
      EXPECT_EQ(&transposed.at({c, r}), &tensor.at({r, c}));
    }
  }

  // Symmetric argument order produces identical layout.
  Tensor transposed_rev = tensor.transpose(1, 0);
  EXPECT_EQ(transposed_rev.shape(), transposed.shape());
  EXPECT_EQ(transposed_rev.strides(), transposed.strides());

  // Mutation through transposed view updates original tensor.
  transposed.at({2, 0}) = 77.0f;
  EXPECT_FLOAT_EQ(tensor.at({0, 2}), 77.0f);
}

TEST_F(TensorFixture, TransposeNonContiguousRejectsReshape) {
  Tensor transposed = tensor.transpose(0, 1);

  EXPECT_THROW((void)transposed.reshape({2, 3}), std::runtime_error);
  EXPECT_THROW((void)transposed.reshape({6}), std::runtime_error);

  // Transposed tensor remains unchanged after failed reshape.
  EXPECT_EQ(transposed.shape(), (std::vector<std::size_t>{3, 2}));
  EXPECT_EQ(transposed.strides(), (std::vector<std::size_t>{1, 3}));
}

TEST_F(TensorFixture, DoubleTransposeRestoresContiguityAndAllowsReshape) {
  Tensor restored = tensor.transpose(0, 1).transpose(0, 1);

  EXPECT_EQ(restored.shape(), (std::vector<std::size_t>{2, 3}));
  EXPECT_EQ(restored.strides(), (std::vector<std::size_t>{3, 1}));

  Tensor reshaped = restored.reshape({6});
  EXPECT_EQ(reshaped.shape(), (std::vector<std::size_t>{6}));
  EXPECT_FLOAT_EQ(reshaped.at({5}), 6.0f);
}

TEST_F(TensorFixture, TransposeSameDimensionIsNoOpSharingBuffer) {
  Tensor same0 = tensor.transpose(0, 0);
  Tensor same1 = tensor.transpose(1, 1);

  EXPECT_EQ(same0.shape(), tensor.shape());
  EXPECT_EQ(same0.strides(), tensor.strides());
  EXPECT_EQ(&same0.at({1, 2}), &tensor.at({1, 2}));

  EXPECT_EQ(same1.shape(), tensor.shape());
  EXPECT_EQ(same1.strides(), tensor.strides());
  EXPECT_EQ(&same1.at({0, 1}), &tensor.at({0, 1}));
}

TEST_F(TensorFixture, TransposeOutOfRangeThrows) {
  EXPECT_THROW((void)tensor.transpose(2, 0), std::out_of_range);
  EXPECT_THROW((void)tensor.transpose(0, 2), std::out_of_range);
  EXPECT_THROW((void)tensor.transpose(2, 2), std::out_of_range);
  EXPECT_THROW((void)tensor.transpose(10, 1), std::out_of_range);
}

// ---------------------------------------------------------------------------
// Constructors, boundary cases, multi-dim shapes, and lifetime tests
// ---------------------------------------------------------------------------

TEST(TensorConstructionTest, FillConstructorDefaultAndCustomValues) {
  Tensor zeros({2, 4});
  EXPECT_EQ(zeros.shape(), (std::vector<std::size_t>{2, 4}));
  EXPECT_EQ(zeros.strides(), (std::vector<std::size_t>{4, 1}));
  EXPECT_EQ(zeros.size(), 8U);
  EXPECT_EQ(zeros.ndim(), 2U);
  for (float v : zeros.data()) {
    EXPECT_FLOAT_EQ(v, 0.0f);
  }

  Tensor filled({2, 3, 4}, 3.5f);
  EXPECT_EQ(filled.shape(), (std::vector<std::size_t>{2, 3, 4}));
  EXPECT_EQ(filled.strides(), (std::vector<std::size_t>{12, 4, 1}));
  EXPECT_EQ(filled.size(), 24U);
  EXPECT_EQ(filled.ndim(), 3U);
  EXPECT_FLOAT_EQ(filled.at({1, 2, 3}), 3.5f);
}

TEST(TensorConstructionTest, FillConstructorInvalidShapesThrow) {
  EXPECT_THROW((Tensor(std::vector<std::size_t>{})), std::invalid_argument);
  EXPECT_THROW((Tensor(std::vector<std::size_t>{0})), std::invalid_argument);
  EXPECT_THROW((Tensor(std::vector<std::size_t>{2, 0, 3})), std::invalid_argument);
  EXPECT_THROW(
      (Tensor(std::vector<std::size_t>{std::numeric_limits<std::size_t>::max(), 2})),
      std::overflow_error);
}

TEST(TensorConstructionTest, DataConstructorInvalidInputsThrow) {
  EXPECT_THROW((Tensor({}, std::vector<float>{})), std::invalid_argument);
  EXPECT_THROW((Tensor({0, 2}, std::vector<float>{})), std::invalid_argument);
  EXPECT_THROW(
      (Tensor({std::numeric_limits<std::size_t>::max(), 2}, std::vector<float>{1.0f})),
      std::overflow_error);
  EXPECT_THROW((Tensor({2, 3}, std::vector<float>{1.0f, 2.0f})), std::invalid_argument);
  EXPECT_THROW(
      (Tensor({2, 3}, std::vector<float>{1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f})),
      std::invalid_argument);
}

TEST(TensorBoundaryTest, SingleElement1DAndHighRankTensors) {
  Tensor single({1}, 42.0f);
  EXPECT_EQ(single.size(), 1U);
  EXPECT_EQ(single.ndim(), 1U);
  EXPECT_EQ(single.strides(), (std::vector<std::size_t>{1}));
  EXPECT_FLOAT_EQ(single.at({0}), 42.0f);

  Tensor single_3d = single.reshape({1, 1, 1});
  EXPECT_EQ(single_3d.strides(), (std::vector<std::size_t>{1, 1, 1}));
  EXPECT_FLOAT_EQ(single_3d.at({0, 0, 0}), 42.0f);

  // Transposing singleton dimensions preserves contiguity, so reshape still succeeds.
  Tensor vec_col({3, 1}, {10.0f, 20.0f, 30.0f});
  Tensor vec_row = vec_col.transpose(0, 1);
  EXPECT_EQ(vec_row.shape(), (std::vector<std::size_t>{1, 3}));
  EXPECT_EQ(vec_row.strides(), (std::vector<std::size_t>{1, 1}));
  Tensor vec_1d = vec_row.reshape({3});
  EXPECT_FLOAT_EQ(vec_1d.at({0}), 10.0f);
  EXPECT_FLOAT_EQ(vec_1d.at({2}), 30.0f);
}

TEST(TensorBoundaryTest, ThreeDimensionalTransposeAndIndexing) {
  std::vector<float> vals(24);
  for (std::size_t i = 0; i < vals.size(); ++i) {
    vals[i] = static_cast<float>(i);
  }
  Tensor t({2, 3, 4}, vals);
  Tensor t_swapped = t.transpose(0, 2);

  EXPECT_EQ(t_swapped.shape(), (std::vector<std::size_t>{4, 3, 2}));
  EXPECT_EQ(t_swapped.strides(), (std::vector<std::size_t>{1, 4, 12}));
  for (std::size_t i = 0; i < 2; ++i) {
    for (std::size_t j = 0; j < 3; ++j) {
      for (std::size_t k = 0; k < 4; ++k) {
        EXPECT_FLOAT_EQ(t_swapped.at({k, j, i}), t.at({i, j, k}));
      }
    }
  }
  EXPECT_THROW((void)t_swapped.reshape({24}), std::runtime_error);
}

TEST(TensorBoundaryTest, IsContiguousTracksTransposeState) {
  Tensor mat({2, 3}, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f});
  EXPECT_TRUE(mat.is_contiguous());

  Tensor mat_t = mat.transpose(0, 1);
  EXPECT_FALSE(mat_t.is_contiguous());
  EXPECT_TRUE(mat_t.transpose(0, 1).is_contiguous());

  Tensor vec_col({3, 1}, {1.0f, 2.0f, 3.0f});
  EXPECT_TRUE(vec_col.transpose(0, 1).is_contiguous());

  // 3D: swapping dim 0 and dim 1 keeps last-dim stride == 1, still non-contiguous.
  Tensor t3d({2, 3, 4}, 0.0f);
  Tensor t3d_swapped = t3d.transpose(0, 1);
  EXPECT_EQ(t3d_swapped.strides().back(), 1U);
  EXPECT_FALSE(t3d_swapped.is_contiguous());
}

TEST(TensorLifetimeTest, ReshapedAndCopiedTensorsSurviveSourceDestruction) {
  auto make_reshaped = []() {
    Tensor local({2, 3}, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f});
    return local.reshape({3, 2});
  };

  Tensor survivor = make_reshaped();
  EXPECT_EQ(survivor.shape(), (std::vector<std::size_t>{3, 2}));
  EXPECT_FLOAT_EQ(survivor.at({0, 0}), 1.0f);
  EXPECT_FLOAT_EQ(survivor.at({2, 1}), 6.0f);

  const float *before_move_ptr = survivor.data().data();
  Tensor moved = std::move(survivor);
  EXPECT_EQ(moved.data().data(), before_move_ptr);
  EXPECT_FLOAT_EQ(moved.at({1, 1}), 4.0f);
}

// ---------------------------------------------------------------------------
// Buffer direct unit tests
// ---------------------------------------------------------------------------

TEST(BufferTest, ConstructionGettersAndIndexing) {
  Buffer b_fill(4, 2.5f);
  EXPECT_EQ(b_fill.size(), 4U);
  EXPECT_EQ(b_fill.data(), (std::vector<float>{2.5f, 2.5f, 2.5f, 2.5f}));

  b_fill.at(1) = 9.0f;
  const Buffer &const_b = b_fill;
  EXPECT_FLOAT_EQ(const_b.at(1), 9.0f);

  Buffer b_vec(std::vector<float>{7.0f, 8.0f});
  EXPECT_EQ(b_vec.size(), 2U);
  EXPECT_FLOAT_EQ(b_vec.at(0), 7.0f);
  EXPECT_FLOAT_EQ(b_vec.at(1), 8.0f);
}

TEST(BufferTest, InvalidConstructionAndOutOfRangeThrow) {
  EXPECT_THROW((Buffer(0, 1.0f)), std::invalid_argument);
  EXPECT_THROW((Buffer(std::vector<float>{})), std::invalid_argument);

  Buffer b(2, 1.0f);
  const Buffer &const_b = b;
  EXPECT_THROW((void)b.at(2), std::out_of_range);
  EXPECT_THROW((void)const_b.at(2), std::out_of_range);
}

} // namespace
