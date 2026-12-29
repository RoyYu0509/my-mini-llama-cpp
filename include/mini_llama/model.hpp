#pragma once

#include <cstddef>
#include <filesystem>
#include <vector>

#include "mini_llama/ops.hpp"
#include "mini_llama/tensor.hpp"

namespace mini_llama {

inline constexpr std::size_t kDefaultMaxModelFileBytes =
    std::size_t{512} * 1024 * 1024;

struct ModelConfig {
  std::size_t vocab_size = 0;
  std::size_t dim = 0;
  std::size_t hidden_dim = 0;
  std::size_t n_layers = 0;
  std::size_t n_heads = 0;
  std::size_t n_kv_heads = 0;
  std::size_t head_dim = 0; // dim / n_heads; must be positive and even
  std::size_t max_seq_len = 0;
  float rope_theta = 10000.0f;
  float rms_norm_eps = 1e-5f;
  RopeType rope_type = RopeType::Normal;
};

struct LayerWeights {
  Tensor attention_norm; // [dim]
  Tensor wq;             // [n_heads * head_dim, dim]
  Tensor wk;             // [n_kv_heads * head_dim, dim]
  Tensor wv;             // [n_kv_heads * head_dim, dim]
  Tensor wo;             // [dim, n_heads * head_dim]
  Tensor ffn_norm;       // [dim]
  Tensor w_gate;         // [hidden_dim, dim]
  Tensor w_up;           // [hidden_dim, dim]
  Tensor w_down;         // [dim, hidden_dim]
};

struct Model {
  ModelConfig config;
  Tensor token_embedding;           // [vocab_size, dim]
  std::vector<LayerWeights> layers; // size == config.n_layers
  Tensor final_norm;                // [dim]
  Tensor lm_head;                   // [vocab_size, dim]
};

// Load a 32-byte-aligned little-endian MLMA model file into an owning Model.
// max_file_bytes caps the input file size before reading (V1 reads the full
// file before decoding tensors, so transient peak RAM is ~2x file size).
// Throws on I/O errors, malformed framing/JSON, schema/shape/offset/alignment
// errors, non-zero padding, truncation, trailing bytes, or non-finite weights.
Model load_model(const std::filesystem::path &path,
                 std::size_t max_file_bytes = kDefaultMaxModelFileBytes);

} // namespace mini_llama
