#include <gtest/gtest.h>

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#include "mini_llama/model.hpp"

namespace {

using mini_llama::LayerWeights;
using mini_llama::load_model;
using mini_llama::Model;
using mini_llama::ModelConfig;
using mini_llama::RopeType;
using mini_llama::Tensor;

// Independent wire-format constants owned by the test oracle (not imported
// from production internals) so accidental protocol drift breaks tests.
inline constexpr std::array<char, 4> kModelFormatMagic = {'M', 'L', 'M', 'A'};
inline constexpr std::uint32_t kModelFormatVersion = 1;
inline constexpr std::size_t kModelPreambleSize = 16;
inline constexpr std::size_t kModelDataAlignment = 32;

// ---------------------------------------------------------------------------
// Independent MLMA v1 binary builder (no nlohmann/json dependency)
// ---------------------------------------------------------------------------

std::size_t align_up(std::size_t value, std::size_t alignment) {
  const std::size_t rem = value % alignment;
  return rem == 0 ? value : value + (alignment - rem);
}

void append_u32_le(std::vector<std::uint8_t> &out, std::uint32_t value) {
  for (std::size_t i = 0; i < 4; ++i) {
    out.push_back(static_cast<std::uint8_t>((value >> (8u * i)) & 0xFFu));
  }
}

void append_u64_le(std::vector<std::uint8_t> &out, std::uint64_t value) {
  for (std::size_t i = 0; i < 8; ++i) {
    out.push_back(static_cast<std::uint8_t>((value >> (8u * i)) & 0xFFu));
  }
}

void append_f32_le(std::vector<std::uint8_t> &out, float value) {
  append_u32_le(out, std::bit_cast<std::uint32_t>(value));
}

void write_u32_le_at(std::vector<std::uint8_t> &buf, std::size_t offset,
                     std::uint32_t value) {
  for (std::size_t i = 0; i < 4; ++i) {
    buf.at(offset + i) = static_cast<std::uint8_t>((value >> (8u * i)) & 0xFFu);
  }
}

void write_u64_le_at(std::vector<std::uint8_t> &buf, std::size_t offset,
                     std::uint64_t value) {
  for (std::size_t i = 0; i < 8; ++i) {
    buf.at(offset + i) = static_cast<std::uint8_t>((value >> (8u * i)) & 0xFFu);
  }
}

void write_f32_le_at(std::vector<std::uint8_t> &buf, std::size_t offset,
                     float value) {
  write_u32_le_at(buf, offset, std::bit_cast<std::uint32_t>(value));
}

std::string rope_type_name(RopeType type) {
  return type == RopeType::NeoX ? "neox" : "normal";
}

struct RawTensorSpec {
  std::string name;
  std::string dtype = "F32";
  std::vector<std::size_t> shape;
  std::vector<float> data;
  std::size_t begin = 0;
  std::size_t end = 0;
};

struct BuiltModelFile {
  std::vector<std::uint8_t> bytes;
  std::size_t header_len = 0;
  std::size_t payload_offset = 0;
  std::vector<RawTensorSpec> tensors;
};

std::size_t shape_numel(const std::vector<std::size_t> &shape) {
  std::size_t n = 1;
  for (std::size_t d : shape) {
    n *= d;
  }
  return n;
}

std::vector<float> make_deterministic_values(std::size_t seed,
                                             std::size_t count) {
  std::vector<float> vals(count);
  for (std::size_t i = 0; i < count; ++i) {
    vals[i] = static_cast<float>(static_cast<int>((seed * 37u + i) % 23u) - 11) *
              0.25f;
  }
  return vals;
}

std::vector<RawTensorSpec> make_valid_specs(const ModelConfig &cfg) {
  std::vector<RawTensorSpec> specs;
  std::size_t seed = 1;
  auto push = [&](const std::string &name, std::vector<std::size_t> shape) {
    const std::size_t count = shape_numel(shape);
    specs.push_back(RawTensorSpec{
        .name = name,
        .dtype = "F32",
        .shape = std::move(shape),
        .data = make_deterministic_values(seed++, count),
    });
  };

  const std::size_t q_dim = cfg.n_heads * cfg.head_dim;
  const std::size_t kv_dim = cfg.n_kv_heads * cfg.head_dim;

  push("token_embedding", {cfg.vocab_size, cfg.dim});
  for (std::size_t i = 0; i < cfg.n_layers; ++i) {
    const std::string p = "layers." + std::to_string(i) + ".";
    push(p + "attention_norm", {cfg.dim});
    push(p + "wq", {q_dim, cfg.dim});
    push(p + "wk", {kv_dim, cfg.dim});
    push(p + "wv", {kv_dim, cfg.dim});
    push(p + "wo", {cfg.dim, q_dim});
    push(p + "ffn_norm", {cfg.dim});
    push(p + "w_gate", {cfg.hidden_dim, cfg.dim});
    push(p + "w_up", {cfg.hidden_dim, cfg.dim});
    push(p + "w_down", {cfg.dim, cfg.hidden_dim});
  }
  push("final_norm", {cfg.dim});
  push("lm_head", {cfg.vocab_size, cfg.dim});

  // Include 0.5390625f (LE bytes: 00 00 0A 3F) to verify binary 0x0A safety.
  if (!specs.empty() && !specs[0].data.empty()) {
    specs[0].data[0] = 0.5390625f;
  }
  return specs;
}

std::string build_config_json(const ModelConfig &cfg,
                              const std::string &rope_str) {
  std::ostringstream os;
  os << std::setprecision(9);
  os << "{"
     << "\"vocab_size\":" << cfg.vocab_size << ","
     << "\"dim\":" << cfg.dim << ","
     << "\"hidden_dim\":" << cfg.hidden_dim << ","
     << "\"n_layers\":" << cfg.n_layers << ","
     << "\"n_heads\":" << cfg.n_heads << ","
     << "\"n_kv_heads\":" << cfg.n_kv_heads << ","
     << "\"head_dim\":" << cfg.head_dim << ","
     << "\"max_seq_len\":" << cfg.max_seq_len << ","
     << "\"rope_theta\":" << cfg.rope_theta << ","
     << "\"rms_norm_eps\":" << cfg.rms_norm_eps << ","
     << "\"rope_type\":\"" << rope_str << "\""
     << "}";
  return os.str();
}

std::string build_header_json(const ModelConfig &cfg,
                              const std::vector<RawTensorSpec> &specs,
                              const std::string &rope_override = "") {
  std::ostringstream os;
  const std::string rope_str =
      rope_override.empty() ? rope_type_name(cfg.rope_type) : rope_override;
  os << "{\"config\":" << build_config_json(cfg, rope_str) << ",\"tensors\":{";
  for (std::size_t i = 0; i < specs.size(); ++i) {
    if (i > 0) {
      os << ",";
    }
    const RawTensorSpec &s = specs[i];
    os << "\"" << s.name << "\":{\"dtype\":\"" << s.dtype << "\",\"shape\":[";
    for (std::size_t d = 0; d < s.shape.size(); ++d) {
      if (d > 0) {
        os << ",";
      }
      os << s.shape[d];
    }
    os << "],\"data_offsets\":[" << s.begin << "," << s.end << "]}";
  }
  os << "}}";
  return os.str();
}

BuiltModelFile build_raw_header_file(const std::string &header_json,
                                     const std::vector<std::uint8_t> &payload,
                                     std::uint32_t version = kModelFormatVersion) {
  const std::size_t header_end = kModelPreambleSize + header_json.size();
  const std::size_t payload_offset = align_up(header_end, kModelDataAlignment);
  std::vector<std::uint8_t> bytes;
  bytes.reserve(payload_offset + payload.size());
  for (char ch : kModelFormatMagic) {
    bytes.push_back(static_cast<std::uint8_t>(ch));
  }
  append_u32_le(bytes, version);
  append_u64_le(bytes, static_cast<std::uint64_t>(header_json.size()));
  bytes.insert(bytes.end(), header_json.begin(), header_json.end());
  bytes.resize(payload_offset, 0u);
  bytes.insert(bytes.end(), payload.begin(), payload.end());
  return BuiltModelFile{
      .bytes = std::move(bytes),
      .header_len = header_json.size(),
      .payload_offset = payload_offset,
      .tensors = {},
  };
}

BuiltModelFile build_mlma_bytes(const ModelConfig &cfg,
                                std::vector<RawTensorSpec> specs,
                                std::uint32_t version = kModelFormatVersion,
                                const std::string &rope_override = "",
                                std::size_t extra_gap_after_first = 0,
                                std::size_t align_shift = 0) {
  std::vector<std::uint8_t> payload;
  for (std::size_t i = 0; i < specs.size(); ++i) {
    if (i > 0) {
      std::size_t next_begin = align_up(payload.size(), kModelDataAlignment);
      if (i == 1) {
        next_begin += extra_gap_after_first + align_shift;
      }
      payload.resize(next_begin, 0u);
    }
    specs[i].begin = payload.size();
    for (float v : specs[i].data) {
      append_f32_le(payload, v);
    }
    specs[i].end = payload.size();
  }

  BuiltModelFile file = build_raw_header_file(
      build_header_json(cfg, specs, rope_override), payload, version);
  file.tensors = std::move(specs);
  return file;
}

const RawTensorSpec &find_spec(const std::vector<RawTensorSpec> &specs,
                               std::string_view name) {
  for (const auto &s : specs) {
    if (s.name == name) {
      return s;
    }
  }
  throw std::runtime_error("test bug: tensor spec not found: " +
                           std::string(name));
}

void write_file(const std::filesystem::path &path,
                const std::vector<std::uint8_t> &bytes) {
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  ASSERT_TRUE(out.is_open());
  if (!bytes.empty()) {
    out.write(reinterpret_cast<const char *>(bytes.data()),
              static_cast<std::streamsize>(bytes.size()));
  }
  ASSERT_TRUE(out.good());
}

void expect_tensor_matches(const Tensor &actual, const RawTensorSpec &expected,
                           const std::vector<std::size_t> &expected_strides) {
  EXPECT_EQ(actual.shape(), expected.shape);
  EXPECT_EQ(actual.strides(), expected_strides);
  EXPECT_TRUE(actual.is_contiguous());
  ASSERT_EQ(actual.data().size(), expected.data.size());
  for (std::size_t i = 0; i < expected.data.size(); ++i) {
    EXPECT_EQ(std::bit_cast<std::uint32_t>(actual.data()[i]),
              std::bit_cast<std::uint32_t>(expected.data[i]));
  }
}

ModelConfig tiny_unaligned_cfg() {
  return ModelConfig{
      .vocab_size = 8,
      .dim = 4,
      .hidden_dim = 6,
      .n_layers = 1,
      .n_heads = 2,
      .n_kv_heads = 2,
      .head_dim = 2,
      .max_seq_len = 8,
      .rope_theta = 10000.0f,
      .rms_norm_eps = 1e-5f,
      .rope_type = RopeType::Normal,
  };
}

ModelConfig gqa_two_layer_cfg() {
  return ModelConfig{
      .vocab_size = 32,
      .dim = 16,
      .hidden_dim = 32,
      .n_layers = 2,
      .n_heads = 4,
      .n_kv_heads = 2,
      .head_dim = 4,
      .max_seq_len = 32,
      .rope_theta = 10000.0f,
      .rms_norm_eps = 1e-5f,
      .rope_type = RopeType::Normal,
  };
}

class TempDirHelper {
public:
  void create(const std::string &tag) {
    const auto *info = ::testing::UnitTest::GetInstance()->current_test_info();
    std::string dir_name = "mini_llama_loader_" + tag;
    if (info != nullptr) {
      dir_name += "_" + std::string(info->test_suite_name()) + "_" +
                  std::string(info->name());
    }
    for (char &ch : dir_name) {
      if (ch == '/' || ch == ' ') {
        ch = '_';
      }
    }
    dir_ = std::filesystem::temp_directory_path() / dir_name;
    std::error_code ec;
    std::filesystem::remove_all(dir_, ec);
    std::filesystem::create_directories(dir_, ec);
    ASSERT_FALSE(ec);
  }

  void cleanup() {
    if (!dir_.empty()) {
      std::error_code ec;
      std::filesystem::remove_all(dir_, ec);
    }
  }

  std::filesystem::path file(const std::string &name) const {
    return dir_ / name;
  }

  const std::filesystem::path &path() const { return dir_; }

private:
  std::filesystem::path dir_;
};

// ---------------------------------------------------------------------------
// Fixture 1: Parameterized valid shape & alignment tests
// ---------------------------------------------------------------------------

struct ModelShapeCase {
  std::string name;
  ModelConfig config;
};

class ModelLoaderShapeFixture
    : public ::testing::TestWithParam<ModelShapeCase> {
protected:
  void SetUp() override { temp_.create("shape"); }
  void TearDown() override { temp_.cleanup(); }

  TempDirHelper temp_;
};

TEST_P(ModelLoaderShapeFixture, LoadsAlignedModelWithExactTensors) {
  const ModelConfig &cfg = GetParam().config;
  const BuiltModelFile built = build_mlma_bytes(cfg, make_valid_specs(cfg));

  ASSERT_EQ(built.payload_offset % kModelDataAlignment, 0u);
  for (const auto &spec : built.tensors) {
    EXPECT_EQ((built.payload_offset + spec.begin) % kModelDataAlignment, 0u);
  }

  const auto path = temp_.file("model.mlma");
  ASSERT_NO_FATAL_FAILURE(write_file(path, built.bytes));

  const Model model = load_model(path);

  EXPECT_EQ(model.config.vocab_size, cfg.vocab_size);
  EXPECT_EQ(model.config.dim, cfg.dim);
  EXPECT_EQ(model.config.hidden_dim, cfg.hidden_dim);
  EXPECT_EQ(model.config.n_layers, cfg.n_layers);
  EXPECT_EQ(model.config.n_heads, cfg.n_heads);
  EXPECT_EQ(model.config.n_kv_heads, cfg.n_kv_heads);
  EXPECT_EQ(model.config.head_dim, cfg.head_dim);
  EXPECT_EQ(model.config.max_seq_len, cfg.max_seq_len);
  EXPECT_FLOAT_EQ(model.config.rope_theta, cfg.rope_theta);
  EXPECT_FLOAT_EQ(model.config.rms_norm_eps, cfg.rms_norm_eps);
  EXPECT_EQ(model.config.rope_type, cfg.rope_type);

  const std::size_t q_dim = cfg.n_heads * cfg.head_dim;
  const std::size_t kv_dim = cfg.n_kv_heads * cfg.head_dim;

  expect_tensor_matches(model.token_embedding,
                        find_spec(built.tensors, "token_embedding"),
                        {cfg.dim, 1});
  ASSERT_EQ(model.layers.size(), cfg.n_layers);
  for (std::size_t i = 0; i < cfg.n_layers; ++i) {
    const std::string p = "layers." + std::to_string(i) + ".";
    const LayerWeights &lw = model.layers[i];
    expect_tensor_matches(lw.attention_norm,
                          find_spec(built.tensors, p + "attention_norm"), {1});
    expect_tensor_matches(lw.wq, find_spec(built.tensors, p + "wq"),
                          {cfg.dim, 1});
    expect_tensor_matches(lw.wk, find_spec(built.tensors, p + "wk"),
                          {cfg.dim, 1});
    expect_tensor_matches(lw.wv, find_spec(built.tensors, p + "wv"),
                          {cfg.dim, 1});
    expect_tensor_matches(lw.wo, find_spec(built.tensors, p + "wo"),
                          {q_dim, 1});
    expect_tensor_matches(lw.ffn_norm,
                          find_spec(built.tensors, p + "ffn_norm"), {1});
    expect_tensor_matches(lw.w_gate, find_spec(built.tensors, p + "w_gate"),
                          {cfg.dim, 1});
    expect_tensor_matches(lw.w_up, find_spec(built.tensors, p + "w_up"),
                          {cfg.dim, 1});
    expect_tensor_matches(lw.w_down, find_spec(built.tensors, p + "w_down"),
                          {cfg.hidden_dim, 1});
    EXPECT_EQ(lw.wk.shape()[0], kv_dim);
    EXPECT_EQ(lw.wv.shape()[0], kv_dim);
  }
  expect_tensor_matches(model.final_norm,
                        find_spec(built.tensors, "final_norm"), {1});
  expect_tensor_matches(model.lm_head, find_spec(built.tensors, "lm_head"),
                        {cfg.dim, 1});
}

INSTANTIATE_TEST_SUITE_P(
    Shapes, ModelLoaderShapeFixture,
    ::testing::Values(
        ModelShapeCase{"TinyUnalignedNorm", tiny_unaligned_cfg()},
        ModelShapeCase{"GqaTwoLayer", gqa_two_layer_cfg()},
        ModelShapeCase{
            "MhaNeoX",
            ModelConfig{
                .vocab_size = 16,
                .dim = 12,
                .hidden_dim = 20,
                .n_layers = 2,
                .n_heads = 3,
                .n_kv_heads = 3,
                .head_dim = 4,
                .max_seq_len = 16,
                .rope_theta = 500000.0f,
                .rms_norm_eps = 1e-6f,
                .rope_type = RopeType::NeoX,
            },
        },
        ModelShapeCase{
            "MqaSingleKvHead",
            ModelConfig{
                .vocab_size = 10,
                .dim = 8,
                .hidden_dim = 16,
                .n_layers = 1,
                .n_heads = 4,
                .n_kv_heads = 1,
                .head_dim = 2,
                .max_seq_len = 12,
                .rope_theta = 10000.0f,
                .rms_norm_eps = 1e-5f,
                .rope_type = RopeType::Normal,
            },
        }),
    [](const ::testing::TestParamInfo<ModelShapeCase> &info) {
      return info.param.name;
    });

// ---------------------------------------------------------------------------
// Fixture 2: Invalid input, framing, alignment, budget, and validation tests
// ---------------------------------------------------------------------------

template <typename Fn>
void expect_runtime_error_contains(Fn &&fn, std::string_view expected_substr) {
  try {
    fn();
    ADD_FAILURE() << "Expected std::runtime_error containing \""
                  << expected_substr << "\", but no exception was thrown";
  } catch (const std::runtime_error &e) {
    EXPECT_NE(std::string_view(e.what()).find(expected_substr),
              std::string_view::npos)
        << "Expected error containing \"" << expected_substr << "\", got: \""
        << e.what() << "\"";
  } catch (const std::exception &e) {
    ADD_FAILURE() << "Expected std::runtime_error containing \""
                  << expected_substr << "\", got different exception: \""
                  << e.what() << "\"";
  }
}

class ModelLoaderInvalidFixture : public ::testing::Test {
protected:
  void SetUp() override { temp_.create("invalid"); }
  void TearDown() override { temp_.cleanup(); }

  void expect_throws_for_bytes(const std::string &filename,
                               const std::vector<std::uint8_t> &bytes,
                               std::string_view expected_error_substr) {
    const auto path = temp_.file(filename);
    ASSERT_NO_FATAL_FAILURE(write_file(path, bytes));
    expect_runtime_error_contains(
        [&] { static_cast<void>(load_model(path)); }, expected_error_substr);
  }

  TempDirHelper temp_;
};

TEST_F(ModelLoaderInvalidFixture, RejectsMissingFileAndDirectory) {
  expect_runtime_error_contains(
      [&] { static_cast<void>(load_model(temp_.file("does_not_exist.mlma"))); },
      "does not exist");
  expect_runtime_error_contains(
      [&] { static_cast<void>(load_model(temp_.path())); },
      "not a regular file");
}

TEST_F(ModelLoaderInvalidFixture, RejectsFileOverMaxBytesBudget) {
  const ModelConfig cfg = tiny_unaligned_cfg();
  const BuiltModelFile built = build_mlma_bytes(cfg, make_valid_specs(cfg));
  const auto path = temp_.file("over_budget.mlma");
  ASSERT_NO_FATAL_FAILURE(write_file(path, built.bytes));

  expect_runtime_error_contains(
      [&] { static_cast<void>(load_model(path, built.bytes.size() - 1)); },
      "max_file_bytes");
  EXPECT_NO_THROW(static_cast<void>(load_model(path, built.bytes.size())));
}

TEST_F(ModelLoaderInvalidFixture, RejectsTruncatedPreamble) {
  expect_throws_for_bytes("short.mlma", std::vector<std::uint8_t>(15, 'M'),
                          "smaller than 16-byte preamble");
}

TEST_F(ModelLoaderInvalidFixture, RejectsBadMagic) {
  const ModelConfig cfg = tiny_unaligned_cfg();
  BuiltModelFile built = build_mlma_bytes(cfg, make_valid_specs(cfg));
  built.bytes[0] = 'X';
  expect_throws_for_bytes("bad_magic.mlma", built.bytes, "invalid magic");
}

TEST_F(ModelLoaderInvalidFixture, RejectsUnsupportedVersions) {
  const ModelConfig cfg = tiny_unaligned_cfg();
  expect_throws_for_bytes(
      "v0.mlma", build_mlma_bytes(cfg, make_valid_specs(cfg), 0).bytes,
      "unsupported format version 0");
  expect_throws_for_bytes(
      "v2.mlma", build_mlma_bytes(cfg, make_valid_specs(cfg), 2).bytes,
      "unsupported format version 2");
}

TEST_F(ModelLoaderInvalidFixture, RejectsBadHeaderLen) {
  const ModelConfig cfg = tiny_unaligned_cfg();
  BuiltModelFile built = build_mlma_bytes(cfg, make_valid_specs(cfg));

  std::vector<std::uint8_t> zero_len = built.bytes;
  write_u64_le_at(zero_len, 8, 0);
  expect_throws_for_bytes("zero_hdr.mlma", zero_len,
                          "header_len must be greater than 0");

  std::vector<std::uint8_t> past_eof = built.bytes;
  write_u64_le_at(past_eof, 8, built.bytes.size());
  expect_throws_for_bytes("past_eof_hdr.mlma", past_eof,
                          "header_len exceeds file size");

  std::vector<std::uint8_t> huge_hdr = built.bytes;
  write_u64_le_at(huge_hdr, 8, 64ull * 1024ull * 1024ull);
  expect_throws_for_bytes("huge_hdr.mlma", huge_hdr,
                          "header_len exceeds maximum limit");
}

TEST_F(ModelLoaderInvalidFixture, RejectsBadHeaderAlignmentPadding) {
  const ModelConfig cfg = tiny_unaligned_cfg();
  BuiltModelFile built = build_mlma_bytes(cfg, make_valid_specs(cfg));
  const std::size_t header_end = kModelPreambleSize + built.header_len;
  // Ensure there is at least one header padding byte by appending a space.
  if (header_end == built.payload_offset) {
    const std::string hdr = build_header_json(cfg, built.tensors) + " ";
    std::vector<std::uint8_t> payload(
        built.bytes.begin() + static_cast<std::ptrdiff_t>(built.payload_offset),
        built.bytes.end());
    built = build_raw_header_file(hdr, payload);
  }
  const std::size_t pad_start = kModelPreambleSize + built.header_len;
  ASSERT_LT(pad_start, built.payload_offset);

  std::vector<std::uint8_t> dirty_pad = built.bytes;
  dirty_pad[pad_start] = 0x01;
  expect_throws_for_bytes("dirty_hdr_pad.mlma", dirty_pad,
                          "non-zero byte in header alignment padding");

  std::vector<std::uint8_t> trunc_pad(
      built.bytes.begin(),
      built.bytes.begin() + static_cast<std::ptrdiff_t>(pad_start));
  expect_throws_for_bytes("trunc_hdr_pad.mlma", trunc_pad,
                          "truncated inside header alignment padding");
}

TEST_F(ModelLoaderInvalidFixture, RejectsMalformedJsonAndMissingSections) {
  expect_throws_for_bytes("bad_json.mlma",
                          build_raw_header_file("{not valid", {}).bytes,
                          "malformed JSON header");
  expect_throws_for_bytes("no_config.mlma",
                          build_raw_header_file("{\"tensors\":{}}", {}).bytes,
                          "missing field 'config'");
  expect_throws_for_bytes(
      "no_tensors.mlma",
      build_raw_header_file(
          "{\"config\":" + build_config_json(tiny_unaligned_cfg(), "normal") +
              "}",
          {})
          .bytes,
      "missing field 'tensors'");
  expect_throws_for_bytes(
      "empty_tensors.mlma",
      build_raw_header_file(
          "{\"config\":" + build_config_json(tiny_unaligned_cfg(), "normal") +
              ",\"tensors\":{}}",
          {})
          .bytes,
      "'tensors' must be a non-empty JSON object");
}

TEST_F(ModelLoaderInvalidFixture, RejectsInvalidModelConfigs) {
  const auto specs = make_valid_specs(tiny_unaligned_cfg());

  ModelConfig bad_dim = tiny_unaligned_cfg();
  bad_dim.dim = 5;
  expect_throws_for_bytes("bad_dim.mlma", build_mlma_bytes(bad_dim, specs).bytes,
                          "n_heads * head_dim");

  ModelConfig odd_head_dim = tiny_unaligned_cfg();
  odd_head_dim.head_dim = 3;
  odd_head_dim.dim = 6;
  expect_throws_for_bytes("odd_head_dim.mlma",
                          build_mlma_bytes(odd_head_dim, specs).bytes,
                          "head_dim must be even");

  ModelConfig bad_gqa = tiny_unaligned_cfg();
  bad_gqa.n_heads = 3;
  bad_gqa.n_kv_heads = 2;
  bad_gqa.dim = 6;
  expect_throws_for_bytes("bad_gqa.mlma",
                          build_mlma_bytes(bad_gqa, specs).bytes,
                          "divisible by config.n_kv_heads");

  ModelConfig bad_theta = tiny_unaligned_cfg();
  bad_theta.rope_theta = 0.0f;
  expect_throws_for_bytes("bad_theta.mlma",
                          build_mlma_bytes(bad_theta, specs).bytes,
                          "config.rope_theta");

  ModelConfig bad_eps = tiny_unaligned_cfg();
  bad_eps.rms_norm_eps = -1e-5f;
  expect_throws_for_bytes("bad_eps.mlma",
                          build_mlma_bytes(bad_eps, specs).bytes,
                          "config.rms_norm_eps");

  ModelConfig zero_layers = tiny_unaligned_cfg();
  zero_layers.n_layers = 0;
  expect_throws_for_bytes("zero_layers.mlma",
                          build_mlma_bytes(zero_layers, specs).bytes,
                          "config.n_layers");

  ModelConfig huge_layers = tiny_unaligned_cfg();
  huge_layers.n_layers = 1000000000u;
  expect_throws_for_bytes("huge_layers.mlma",
                          build_mlma_bytes(huge_layers, specs).bytes,
                          "expected 9000000003 tensors");

  expect_throws_for_bytes(
      "bad_rope.mlma",
      build_mlma_bytes(tiny_unaligned_cfg(), specs, kModelFormatVersion, "rotary")
          .bytes,
      "unsupported rope_type 'rotary'");
}

TEST_F(ModelLoaderInvalidFixture, RejectsMissingExtraAndUnsupportedDtype) {
  const ModelConfig cfg = tiny_unaligned_cfg();

  auto missing = make_valid_specs(cfg);
  missing.pop_back(); // drop lm_head
  expect_throws_for_bytes("missing_lm_head.mlma",
                          build_mlma_bytes(cfg, missing).bytes,
                          "expected 12 tensors, found 11");

  auto extra = make_valid_specs(cfg);
  extra.push_back(RawTensorSpec{
      .name = "extra_tensor",
      .dtype = "F32",
      .shape = {4},
      .data = {1.0f, 2.0f, 3.0f, 4.0f},
  });
  expect_throws_for_bytes("extra_tensor.mlma",
                          build_mlma_bytes(cfg, extra).bytes,
                          "expected 12 tensors, found 13");

  auto bad_dtype = make_valid_specs(cfg);
  bad_dtype[0].dtype = "F16";
  expect_throws_for_bytes("bad_dtype.mlma",
                          build_mlma_bytes(cfg, bad_dtype).bytes,
                          "must have dtype 'F32'");

  auto zero_dim = make_valid_specs(cfg);
  zero_dim[0].shape = {0, cfg.dim};
  expect_throws_for_bytes("zero_dim.mlma",
                          build_mlma_bytes(cfg, zero_dim).bytes,
                          "must be greater than 0");
}

TEST_F(ModelLoaderInvalidFixture, RejectsShapeMismatchInPostLoadValidation) {
  const ModelConfig cfg = tiny_unaligned_cfg();

  // Wrong 1D length: wire layout and byte offsets are internally valid.
  auto wrong_len = make_valid_specs(cfg);
  for (auto &s : wrong_len) {
    if (s.name == "layers.0.attention_norm") {
      s.shape = {cfg.dim + 1};
      s.data.assign(cfg.dim + 1, 1.0f);
    }
  }
  expect_throws_for_bytes("wrong_norm_len.mlma",
                          build_mlma_bytes(cfg, wrong_len).bytes,
                          "shape mismatch");

  // Wrong rank: [2, dim/2] has the exact same element count as [dim].
  auto wrong_rank = make_valid_specs(cfg);
  for (auto &s : wrong_rank) {
    if (s.name == "layers.0.attention_norm") {
      s.shape = {2, cfg.dim / 2};
    }
  }
  expect_throws_for_bytes("wrong_norm_rank.mlma",
                          build_mlma_bytes(cfg, wrong_rank).bytes,
                          "shape mismatch");
}

TEST_F(ModelLoaderInvalidFixture, RejectsOffsetByteSizeMismatch) {
  const ModelConfig cfg = tiny_unaligned_cfg();
  BuiltModelFile built = build_mlma_bytes(cfg, make_valid_specs(cfg));
  built.tensors[0].end -= 4;
  const std::string hdr = build_header_json(cfg, built.tensors);
  std::vector<std::uint8_t> payload(
      built.bytes.begin() + static_cast<std::ptrdiff_t>(built.payload_offset),
      built.bytes.end());
  expect_throws_for_bytes("offset_size_mismatch.mlma",
                          build_raw_header_file(hdr, payload).bytes,
                          "data_offsets byte size mismatch");
}

TEST_F(ModelLoaderInvalidFixture, RejectsNonZeroFirstTensorOffset) {
  const ModelConfig cfg = tiny_unaligned_cfg();
  BuiltModelFile built = build_mlma_bytes(cfg, make_valid_specs(cfg));
  std::vector<RawTensorSpec> shifted = built.tensors;
  for (auto &s : shifted) {
    s.begin += kModelDataAlignment;
    s.end += kModelDataAlignment;
  }
  std::vector<std::uint8_t> payload(kModelDataAlignment, 0u);
  payload.insert(payload.end(),
                 built.bytes.begin() +
                     static_cast<std::ptrdiff_t>(built.payload_offset),
                 built.bytes.end());
  expect_throws_for_bytes(
      "non_zero_first_offset.mlma",
      build_raw_header_file(build_header_json(cfg, shifted), payload).bytes,
      "first tensor offset must start at 0");
}

TEST_F(ModelLoaderInvalidFixture, RejectsUnalignedTensorOffset) {
  const ModelConfig cfg = tiny_unaligned_cfg();
  const BuiltModelFile built =
      build_mlma_bytes(cfg, make_valid_specs(cfg), kModelFormatVersion, "", 0, 4);
  ASSERT_NE(built.tensors[1].begin % kModelDataAlignment, 0u);
  expect_throws_for_bytes("unaligned_tensor.mlma", built.bytes,
                          "not 32-byte aligned");
}

TEST_F(ModelLoaderInvalidFixture, RejectsNonZeroInterTensorPadding) {
  const ModelConfig cfg = tiny_unaligned_cfg();
  BuiltModelFile built = build_mlma_bytes(cfg, make_valid_specs(cfg));
  // For dim=4, layers.0.attention_norm is 16B and padded to 32B.
  const RawTensorSpec &norm =
      find_spec(built.tensors, "layers.0.attention_norm");
  ASSERT_EQ(norm.end - norm.begin, 16u);
  const std::size_t pad_byte = built.payload_offset + norm.end;
  ASSERT_EQ(built.bytes[pad_byte], 0u);
  built.bytes[pad_byte] = 0xFF;
  expect_throws_for_bytes("dirty_tensor_pad.mlma", built.bytes,
                          "non-zero byte in alignment padding");
}

TEST_F(ModelLoaderInvalidFixture, RejectsOverlapAndUnexpectedGap) {
  const ModelConfig cfg = tiny_unaligned_cfg();
  BuiltModelFile built = build_mlma_bytes(cfg, make_valid_specs(cfg));

  // Overlap: shift second tensor's declared begin backwards by 32 bytes.
  ASSERT_GE(built.tensors[1].begin, kModelDataAlignment);
  std::vector<RawTensorSpec> overlapped = built.tensors;
  overlapped[1].begin -= kModelDataAlignment;
  overlapped[1].end -= kModelDataAlignment;
  std::vector<std::uint8_t> payload(
      built.bytes.begin() + static_cast<std::ptrdiff_t>(built.payload_offset),
      built.bytes.end());
  expect_throws_for_bytes(
      "overlap.mlma",
      build_raw_header_file(build_header_json(cfg, overlapped), payload).bytes,
      "overlaps previous tensor");

  // Gap: valid 32B alignment and zero padding, but 32 extra empty bytes.
  expect_throws_for_bytes(
      "gap.mlma",
      build_mlma_bytes(cfg, make_valid_specs(cfg), kModelFormatVersion, "",
                       kModelDataAlignment)
          .bytes,
      "unexpected gap");
}

TEST_F(ModelLoaderInvalidFixture, RejectsTruncatedPayloadAndTrailingBytes) {
  const ModelConfig cfg = tiny_unaligned_cfg();
  const BuiltModelFile built = build_mlma_bytes(cfg, make_valid_specs(cfg));

  std::vector<std::uint8_t> truncated = built.bytes;
  truncated.pop_back();
  expect_throws_for_bytes("truncated_payload.mlma", truncated,
                          "extends past end of payload");

  std::vector<std::uint8_t> trailing = built.bytes;
  trailing.push_back(0x00);
  expect_throws_for_bytes("trailing_bytes.mlma", trailing, "trailing bytes");
}

TEST_F(ModelLoaderInvalidFixture, RejectsNanPosInfAndNegInfWeights) {
  const ModelConfig cfg = gqa_two_layer_cfg();
  const std::array<std::pair<const char *, float>, 3> bad_values = {{
      {"nan.mlma", std::numeric_limits<float>::quiet_NaN()},
      {"pos_inf.mlma", std::numeric_limits<float>::infinity()},
      {"neg_inf.mlma", -std::numeric_limits<float>::infinity()},
  }};

  for (const auto &[filename, bad_val] : bad_values) {
    BuiltModelFile built = build_mlma_bytes(cfg, make_valid_specs(cfg));
    const RawTensorSpec &target = find_spec(built.tensors, "layers.1.w_down");
    write_f32_le_at(built.bytes, built.payload_offset + target.begin + 4,
                    bad_val);
    expect_throws_for_bytes(filename, built.bytes, "non-finite value");
  }
}

} // namespace
