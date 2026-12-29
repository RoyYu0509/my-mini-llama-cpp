#include <gtest/gtest.h>

#include <cstddef>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "mini_llama/kv_cache.hpp"
#include "mini_llama/tensor.hpp"

namespace {

using mini_llama::KVCache;
using mini_llama::Tensor;

struct CacheConfig {
  std::string name;
  std::size_t n_layers;
  std::size_t n_kv_heads;
  std::size_t max_seq_len;
  std::size_t head_dim;
};

std::string config_name(const ::testing::TestParamInfo<CacheConfig> &info) {
  return info.param.name;
}

// Encodes (is_value, layer, pos, head, dim) into an exact, human-readable
// non-zero float: K is positive, V is negative (e.g. K(L=2,P=15,H=3,D=7) ->
// +2150307). Bounds checked for IEEE-754 float exactness (< 2^24).
float encode_entry(bool is_value, std::size_t layer, std::size_t pos,
                   std::size_t head, std::size_t dim) {
  const std::size_t mag =
      layer * 1000000u + pos * 10000u + head * 100u + dim + 1u;
  return is_value ? -static_cast<float>(mag) : static_cast<float>(mag);
}

class KVCacheConfigFixture : public ::testing::TestWithParam<CacheConfig> {
protected:
  CacheConfig cfg() const { return GetParam(); }

  KVCache make_cache() const {
    const CacheConfig c = cfg();
    return KVCache(c.n_layers, c.n_kv_heads, c.max_seq_len, c.head_dim);
  }

  Tensor make_token_tensor(bool is_value, std::size_t layer,
                           std::size_t pos) const {
    const CacheConfig c = cfg();
    std::vector<float> data(c.n_kv_heads * c.head_dim);
    for (std::size_t h = 0; h < c.n_kv_heads; ++h) {
      for (std::size_t d = 0; d < c.head_dim; ++d) {
        data[h * c.head_dim + d] = encode_entry(is_value, layer, pos, h, d);
      }
    }
    return Tensor({c.n_kv_heads, c.head_dim}, std::move(data));
  }

  void fill_all(KVCache &cache) const {
    const CacheConfig c = cfg();
    for (std::size_t pos = 0; pos < c.max_seq_len; ++pos) {
      for (std::size_t layer = 0; layer < c.n_layers; ++layer) {
        cache.write(layer, pos, make_token_tensor(false, layer, pos),
                    make_token_tensor(true, layer, pos));
      }
    }
  }

  std::vector<float> expected_prefix(bool is_value, std::size_t layer,
                                     std::size_t head,
                                     std::size_t last_pos) const {
    const CacheConfig c = cfg();
    std::vector<float> out;
    out.reserve((last_pos + 1) * c.head_dim);
    for (std::size_t p = 0; p <= last_pos; ++p) {
      for (std::size_t d = 0; d < c.head_dim; ++d) {
        out.push_back(encode_entry(is_value, layer, p, head, d));
      }
    }
    return out;
  }
};

TEST_P(KVCacheConfigFixture, InitializesToZeroWithAlignedMetadata) {
  const CacheConfig c = cfg();
  const KVCache cache = make_cache();

  EXPECT_EQ(cache.n_layers(), c.n_layers);
  EXPECT_EQ(cache.n_kv_heads(), c.n_kv_heads);
  EXPECT_EQ(cache.max_seq_len(), c.max_seq_len);
  EXPECT_EQ(cache.head_dim(), c.head_dim);

  static_assert(
      std::is_const_v<decltype(cache.read_keys(0, 0, 0))::element_type>);
  static_assert(
      std::is_const_v<decltype(cache.read_values(0, 0, 0))::element_type>);

  const std::size_t last_pos = c.max_seq_len - 1;
  const std::size_t full_len = c.max_seq_len * c.head_dim;
  for (std::size_t layer = 0; layer < c.n_layers; ++layer) {
    for (std::size_t head = 0; head < c.n_kv_heads; ++head) {
      const auto k = cache.read_keys(layer, head, last_pos);
      const auto v = cache.read_values(layer, head, last_pos);
      ASSERT_EQ(k.size(), full_len);
      ASSERT_EQ(v.size(), full_len);
      for (float x : k) {
        EXPECT_FLOAT_EQ(x, 0.0f);
      }
      for (float x : v) {
        EXPECT_FLOAT_EQ(x, 0.0f);
      }
    }
  }
}

TEST_P(KVCacheConfigFixture, PrefillStoresContiguousHeadMajorPrefixes) {
  const CacheConfig c = cfg();
  KVCache cache = make_cache();
  fill_all(cache);

  for (std::size_t layer = 0; layer < c.n_layers; ++layer) {
    for (std::size_t head = 0; head < c.n_kv_heads; ++head) {
      for (std::size_t pos :
           {std::size_t{0}, c.max_seq_len / 2, c.max_seq_len - 1}) {
        const auto k = cache.read_keys(layer, head, pos);
        const auto v = cache.read_values(layer, head, pos);
        const std::vector<float> expected_k =
            expected_prefix(false, layer, head, pos);
        const std::vector<float> expected_v =
            expected_prefix(true, layer, head, pos);

        ASSERT_EQ(k.size(), (pos + 1) * c.head_dim);
        ASSERT_EQ(v.size(), (pos + 1) * c.head_dim);
        EXPECT_EQ(std::vector<float>(k.begin(), k.end()), expected_k);
        EXPECT_EQ(std::vector<float>(v.begin(), v.end()), expected_v);
      }
    }
  }
}

TEST_P(KVCacheConfigFixture, DeepCopyOnWriteAndSpanStabilityAcrossOtherSlots) {
  const CacheConfig c = cfg();
  KVCache cache = make_cache();

  Tensor k0 = make_token_tensor(false, 0, 0);
  Tensor v0 = make_token_tensor(true, 0, 0);
  Tensor k0_alias = k0;
  Tensor v0_alias = v0;

  cache.write(0, 0, k0, v0);

  // Mutating caller buffers after write must not affect cached entries.
  k0_alias.at({0, 0}) = 999999.0f;
  v0_alias.at({c.n_kv_heads - 1, c.head_dim - 1}) = -999999.0f;

  const auto early_k = cache.read_keys(0, 0, 0);
  const auto early_v = cache.read_values(0, c.n_kv_heads - 1, 0);
  const float *early_k_ptr = early_k.data();
  const float *early_v_ptr = early_v.data();

  // Fill every other (layer, pos) slot; pre-allocated buffers never reallocate.
  for (std::size_t pos = 0; pos < c.max_seq_len; ++pos) {
    for (std::size_t layer = 0; layer < c.n_layers; ++layer) {
      if (layer == 0 && pos == 0) {
        continue;
      }
      cache.write(layer, pos, make_token_tensor(false, layer, pos),
                  make_token_tensor(true, layer, pos));
    }
  }

  EXPECT_EQ(early_k.data(), early_k_ptr);
  EXPECT_EQ(early_v.data(), early_v_ptr);
  EXPECT_EQ(std::vector<float>(early_k.begin(), early_k.end()),
            expected_prefix(false, 0, 0, 0));
  EXPECT_EQ(std::vector<float>(early_v.begin(), early_v.end()),
            expected_prefix(true, 0, c.n_kv_heads - 1, 0));
}

TEST_P(KVCacheConfigFixture, OverwriteReplacesOnlyTargetLayerAndPosition) {
  const CacheConfig c = cfg();
  KVCache cache = make_cache();
  fill_all(cache);

  const std::size_t target_layer = c.n_layers / 2;
  const std::size_t target_pos = c.max_seq_len / 2;
  const Tensor new_k({c.n_kv_heads, c.head_dim}, 42.5f);
  const Tensor new_v({c.n_kv_heads, c.head_dim}, -42.5f);
  cache.write(target_layer, target_pos, new_k, new_v);

  for (std::size_t layer = 0; layer < c.n_layers; ++layer) {
    for (std::size_t head = 0; head < c.n_kv_heads; ++head) {
      std::vector<float> expected_k =
          expected_prefix(false, layer, head, c.max_seq_len - 1);
      std::vector<float> expected_v =
          expected_prefix(true, layer, head, c.max_seq_len - 1);
      if (layer == target_layer) {
        for (std::size_t d = 0; d < c.head_dim; ++d) {
          expected_k[target_pos * c.head_dim + d] = 42.5f;
          expected_v[target_pos * c.head_dim + d] = -42.5f;
        }
      }
      const auto k = cache.read_keys(layer, head, c.max_seq_len - 1);
      const auto v = cache.read_values(layer, head, c.max_seq_len - 1);
      EXPECT_EQ(std::vector<float>(k.begin(), k.end()), expected_k);
      EXPECT_EQ(std::vector<float>(v.begin(), v.end()), expected_v);
    }
  }
}

TEST_P(KVCacheConfigFixture, InvalidWritePreservesExistingAndTargetSlots) {
  const CacheConfig c = cfg();
  KVCache cache = make_cache();
  cache.write(0, 0, make_token_tensor(false, 0, 0),
              make_token_tensor(true, 0, 0));

  const std::size_t target_pos = c.max_seq_len - 1;
  const Tensor valid_k = make_token_tensor(false, 0, target_pos);
  const Tensor wrong_shape_v({c.n_kv_heads, c.head_dim + 1}, 77.0f);
  const Tensor wrong_rank_v({c.n_kv_heads * c.head_dim}, 77.0f);

  EXPECT_THROW(cache.write(0, target_pos, valid_k, wrong_shape_v),
               std::invalid_argument);
  EXPECT_THROW(cache.write(0, target_pos, valid_k, wrong_rank_v),
               std::invalid_argument);

  if (c.n_kv_heads > 1 && c.head_dim > 1) {
    const Tensor non_contig =
        Tensor({c.head_dim, c.n_kv_heads}, 88.0f).transpose(0, 1);
    EXPECT_THROW(cache.write(0, target_pos, valid_k, non_contig),
                 std::invalid_argument);
    EXPECT_THROW(cache.write(0, target_pos, non_contig, valid_k),
                 std::invalid_argument);
  }

  for (std::size_t head = 0; head < c.n_kv_heads; ++head) {
    const auto k = cache.read_keys(0, head, target_pos);
    const auto v = cache.read_values(0, head, target_pos);
    for (std::size_t d = 0; d < c.head_dim; ++d) {
      EXPECT_FLOAT_EQ(k[d], encode_entry(false, 0, 0, head, d));
      EXPECT_FLOAT_EQ(v[d], encode_entry(true, 0, 0, head, d));
      if (target_pos > 0) {
        EXPECT_FLOAT_EQ(k[target_pos * c.head_dim + d], 0.0f);
        EXPECT_FLOAT_EQ(v[target_pos * c.head_dim + d], 0.0f);
      }
    }
  }
}

TEST_P(KVCacheConfigFixture, BoundsChecksThrowOutOfRange) {
  const CacheConfig c = cfg();
  KVCache cache = make_cache();
  const Tensor valid = make_token_tensor(false, 0, 0);

  EXPECT_THROW(cache.write(c.n_layers, 0, valid, valid), std::out_of_range);
  EXPECT_THROW(cache.write(0, c.max_seq_len, valid, valid), std::out_of_range);

  EXPECT_THROW((void)cache.read_keys(c.n_layers, 0, 0), std::out_of_range);
  EXPECT_THROW((void)cache.read_keys(0, c.n_kv_heads, 0), std::out_of_range);
  EXPECT_THROW((void)cache.read_keys(0, 0, c.max_seq_len), std::out_of_range);

  EXPECT_THROW((void)cache.read_values(c.n_layers, 0, 0), std::out_of_range);
  EXPECT_THROW((void)cache.read_values(0, c.n_kv_heads, 0), std::out_of_range);
  EXPECT_THROW((void)cache.read_values(0, 0, c.max_seq_len), std::out_of_range);
}

INSTANTIATE_TEST_SUITE_P(
    VaryAllFourDimensions, KVCacheConfigFixture,
    ::testing::Values(
        CacheConfig{"Minimal_1x1x1x1", 1, 1, 1, 1},
        CacheConfig{"SingleLayerMultiHead_1x4x8x6", 1, 4, 8, 6},
        CacheConfig{"MultiLayerSingleHead_5x1x12x8", 5, 1, 12, 8},
        CacheConfig{"LongSequence_3x2x32x4", 3, 2, 32, 4},
        CacheConfig{"Asymmetric_4x6x16x12", 4, 6, 16, 12},
        CacheConfig{"WideHead_2x8x20x32", 2, 8, 20, 32}),
    config_name);

TEST(KVCacheTest, ConstructorRejectsZeroAndOverflowDims) {
  EXPECT_THROW(KVCache(0, 4, 8, 6), std::invalid_argument);
  EXPECT_THROW(KVCache(2, 0, 8, 6), std::invalid_argument);
  EXPECT_THROW(KVCache(2, 4, 0, 6), std::invalid_argument);
  EXPECT_THROW(KVCache(2, 4, 8, 0), std::invalid_argument);

  const std::size_t two_pow_32 = std::size_t{1} << 32;
  EXPECT_THROW(KVCache(two_pow_32, two_pow_32, 1, 1), std::overflow_error);

  // Element count fits in size_t, byte count (elements * sizeof(float)) wraps.
  const std::size_t byte_overflow_elems = std::size_t{1} << 62;
  EXPECT_THROW(KVCache(byte_overflow_elems, 1, 1, 1), std::overflow_error);
}

TEST(KVCacheTest, PrefillFollowedByStepByStepDecodeExample) {
  constexpr std::size_t kLayers = 4;
  constexpr std::size_t kKvHeads = 4;
  constexpr std::size_t kMaxSeqLen = 24;
  constexpr std::size_t kHeadDim = 16;
  constexpr std::size_t kPromptLen = 10;

  KVCache cache(kLayers, kKvHeads, kMaxSeqLen, kHeadDim);

  auto make_step = [](bool is_value, std::size_t layer, std::size_t pos) {
    std::vector<float> buf(kKvHeads * kHeadDim);
    for (std::size_t h = 0; h < kKvHeads; ++h) {
      for (std::size_t d = 0; d < kHeadDim; ++d) {
        buf[h * kHeadDim + d] = encode_entry(is_value, layer, pos, h, d);
      }
    }
    return Tensor({kKvHeads, kHeadDim}, std::move(buf));
  };

  // Prefill prompt tokens [0..9]
  for (std::size_t pos = 0; pos < kPromptLen; ++pos) {
    for (std::size_t layer = 0; layer < kLayers; ++layer) {
      cache.write(layer, pos, make_step(false, layer, pos),
                  make_step(true, layer, pos));
    }
  }

  // Decode tokens [10..23] and verify prefix grows cleanly by head_dim each step
  for (std::size_t pos = kPromptLen; pos < kMaxSeqLen; ++pos) {
    for (std::size_t layer = 0; layer < kLayers; ++layer) {
      cache.write(layer, pos, make_step(false, layer, pos),
                  make_step(true, layer, pos));

      for (std::size_t head = 0; head < kKvHeads; ++head) {
        const auto k = cache.read_keys(layer, head, pos);
        const auto v = cache.read_values(layer, head, pos);
        ASSERT_EQ(k.size(), (pos + 1) * kHeadDim);
        ASSERT_EQ(v.size(), (pos + 1) * kHeadDim);

        // Spot-check first prompt token, prompt boundary, and newest decoded token.
        for (std::size_t check_pos : {std::size_t{0}, kPromptLen - 1, pos}) {
          for (std::size_t d = 0; d < kHeadDim; ++d) {
            EXPECT_FLOAT_EQ(k[check_pos * kHeadDim + d],
                            encode_entry(false, layer, check_pos, head, d));
            EXPECT_FLOAT_EQ(v[check_pos * kHeadDim + d],
                            encode_entry(true, layer, check_pos, head, d));
          }
        }
      }
    }
  }
}

TEST(KVCacheTest, NonContiguousTransposeIsRejectedForBothKAndV) {
  KVCache cache(2, 3, 4, 2);
  const Tensor valid_k({3, 2}, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f});
  const Tensor valid_v({3, 2}, {10.0f, 20.0f, 30.0f, 40.0f, 50.0f, 60.0f});
  cache.write(1, 0, valid_k, valid_v);

  // Transposing [2, 3] produces shape [3, 2] matching cache dims, yet non-contiguous.
  const Tensor bad_non_contig =
      Tensor({2, 3}, {9.0f, 8.0f, 7.0f, 6.0f, 5.0f, 4.0f}).transpose(0, 1);
  ASSERT_EQ(bad_non_contig.shape(), (std::vector<std::size_t>{3, 2}));
  ASSERT_FALSE(bad_non_contig.is_contiguous());

  EXPECT_THROW(cache.write(1, 1, valid_k, bad_non_contig),
               std::invalid_argument);
  EXPECT_THROW(cache.write(1, 1, bad_non_contig, valid_v),
               std::invalid_argument);

  const auto k = cache.read_keys(1, 2, 1);
  const auto v = cache.read_values(1, 2, 1);
  EXPECT_EQ(std::vector<float>(k.begin(), k.end()),
            (std::vector<float>{5.0f, 6.0f, 0.0f, 0.0f}));
  EXPECT_EQ(std::vector<float>(v.begin(), v.end()),
            (std::vector<float>{50.0f, 60.0f, 0.0f, 0.0f}));
}

} // namespace
