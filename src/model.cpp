#include "mini_llama/model.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "mlma_format.hpp"

namespace mini_llama {

namespace {

using json = nlohmann::json;

inline constexpr std::size_t kTensorsPerLayer = 9u;
inline constexpr std::size_t kNonLayerTensorCount = 3u;

std::size_t checked_mul(std::size_t a, std::size_t b, std::string_view what) {
  if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a) {
    throw std::overflow_error(std::string(what) + " overflows size_t");
  }
  return a * b;
}

std::string format_shape(const std::vector<std::size_t> &shape) {
  std::string out = "[";
  for (std::size_t i = 0; i < shape.size(); ++i) {
    if (i > 0) {
      out += ", ";
    }
    out += std::to_string(shape[i]);
  }
  out += "]";
  return out;
}

const json &require_config_field(const json &obj, const char *key) {
  const auto it = obj.find(key);
  if (it == obj.end()) {
    throw std::runtime_error("load_model: missing field '" + std::string(key) +
                             "' in config");
  }
  return *it;
}

std::size_t require_positive_size(const json &cfg_json, const char *key) {
  const json &value = require_config_field(cfg_json, key);
  if (!value.is_number_unsigned()) {
    throw std::runtime_error("load_model: config." + std::string(key) +
                             " must be a non-negative integer");
  }
  const std::uint64_t raw = value.get<std::uint64_t>();
  if (raw == 0 || raw > std::numeric_limits<std::size_t>::max()) {
    throw std::runtime_error("load_model: config." + std::string(key) +
                             " must be a positive size_t");
  }
  return static_cast<std::size_t>(raw);
}

float require_positive_float(const json &cfg_json, const char *key) {
  const json &value = require_config_field(cfg_json, key);
  if (!value.is_number()) {
    throw std::runtime_error("load_model: config." + std::string(key) +
                             " must be a number");
  }
  const double raw = value.get<double>();
  if (!std::isfinite(raw) || raw <= 0.0 ||
      raw > static_cast<double>(std::numeric_limits<float>::max())) {
    throw std::runtime_error("load_model: config." + std::string(key) +
                             " must be finite, positive, and fit in float");
  }
  const float result = static_cast<float>(raw);
  if (!std::isfinite(result) || result <= 0.0f) {
    throw std::runtime_error("load_model: config." + std::string(key) +
                             " underflows float");
  }
  return result;
}

RopeType require_rope_type(const json &cfg_json) {
  const json &value = require_config_field(cfg_json, "rope_type");
  if (!value.is_string()) {
    throw std::runtime_error("load_model: config.rope_type must be a string");
  }
  const std::string rope_str = value.get<std::string>();
  if (rope_str == "normal") {
    return RopeType::Normal;
  }
  if (rope_str == "neox") {
    return RopeType::NeoX;
  }
  throw std::runtime_error("load_model: unsupported rope_type '" + rope_str +
                           "'");
}

ModelConfig parse_config(const json &cfg_json) {
  if (!cfg_json.is_object()) {
    throw std::runtime_error("load_model: 'config' must be a JSON object");
  }

  ModelConfig cfg{
      .vocab_size = require_positive_size(cfg_json, "vocab_size"),
      .dim = require_positive_size(cfg_json, "dim"),
      .hidden_dim = require_positive_size(cfg_json, "hidden_dim"),
      .n_layers = require_positive_size(cfg_json, "n_layers"),
      .n_heads = require_positive_size(cfg_json, "n_heads"),
      .n_kv_heads = require_positive_size(cfg_json, "n_kv_heads"),
      .head_dim = require_positive_size(cfg_json, "head_dim"),
      .max_seq_len = require_positive_size(cfg_json, "max_seq_len"),
      .rope_theta = require_positive_float(cfg_json, "rope_theta"),
      .rms_norm_eps = require_positive_float(cfg_json, "rms_norm_eps"),
      .rope_type = require_rope_type(cfg_json),
  };

  if (cfg.head_dim % 2 != 0) {
    throw std::runtime_error("load_model: config.head_dim must be even");
  }
  if (cfg.n_heads % cfg.n_kv_heads != 0) {
    throw std::runtime_error(
        "load_model: config.n_heads must be divisible by config.n_kv_heads");
  }
  if (checked_mul(cfg.n_heads, cfg.head_dim, "config.n_heads * head_dim") !=
      cfg.dim) {
    throw std::runtime_error(
        "load_model: config.dim must equal n_heads * head_dim");
  }
  return cfg;
}

std::size_t compute_expected_tensor_count(std::size_t n_layers) {
  const std::size_t layer_tensors =
      checked_mul(kTensorsPerLayer, n_layers, "expected tensor count");
  if (layer_tensors >
      std::numeric_limits<std::size_t>::max() - kNonLayerTensorCount) {
    throw std::overflow_error("expected tensor count overflows size_t");
  }
  return kNonLayerTensorCount + layer_tensors;
}

LayerWeights load_layer_weights(const detail::MlmaArchive &archive,
                                std::size_t layer_idx) {
  const std::string p = "layers." + std::to_string(layer_idx) + ".";
  return LayerWeights{
      // Attention
      .attention_norm = archive.load_tensor(p + "attention_norm"),
      .wq = archive.load_tensor(p + "wq"),
      .wk = archive.load_tensor(p + "wk"),
      .wv = archive.load_tensor(p + "wv"),
      .wo = archive.load_tensor(p + "wo"),
      // SwiGLU (FFN)
      .ffn_norm = archive.load_tensor(p + "ffn_norm"),
      .w_gate = archive.load_tensor(p + "w_gate"),
      .w_up = archive.load_tensor(p + "w_up"),
      .w_down = archive.load_tensor(p + "w_down"),
  };
}

void validate_tensor(const Tensor &tensor,
                     const std::vector<std::size_t> &expected_shape,
                     std::string_view name) {
  if (tensor.shape() != expected_shape) {
    throw std::runtime_error("load_model: tensor '" + std::string(name) +
                             "' shape mismatch: expected " +
                             format_shape(expected_shape) + ", got " +
                             format_shape(tensor.shape()));
  }
  const std::vector<float> &data = tensor.data();
  for (std::size_t i = 0; i < data.size(); ++i) {
    if (!std::isfinite(data[i])) {
      throw std::runtime_error("load_model: tensor '" + std::string(name) +
                               "' contains non-finite value at index " +
                               std::to_string(i));
    }
  }
}

void validate_model(const Model &model) {
  const ModelConfig &c = model.config;
  if (model.layers.size() != c.n_layers) {
    throw std::runtime_error(
        "load_model: layer count does not match config.n_layers");
  }

  const std::size_t q_dim = c.n_heads * c.head_dim;
  const std::size_t kv_dim = c.n_kv_heads * c.head_dim;

  validate_tensor(model.token_embedding, {c.vocab_size, c.dim},
                  "token_embedding");
  for (std::size_t i = 0; i < c.n_layers; ++i) {
    const std::string p = "layers." + std::to_string(i) + ".";
    const LayerWeights &lw = model.layers[i];
    validate_tensor(lw.attention_norm, {c.dim}, p + "attention_norm");
    validate_tensor(lw.wq, {q_dim, c.dim}, p + "wq");
    validate_tensor(lw.wk, {kv_dim, c.dim}, p + "wk");
    validate_tensor(lw.wv, {kv_dim, c.dim}, p + "wv");
    validate_tensor(lw.wo, {c.dim, q_dim}, p + "wo");
    validate_tensor(lw.ffn_norm, {c.dim}, p + "ffn_norm");
    validate_tensor(lw.w_gate, {c.hidden_dim, c.dim}, p + "w_gate");
    validate_tensor(lw.w_up, {c.hidden_dim, c.dim}, p + "w_up");
    validate_tensor(lw.w_down, {c.dim, c.hidden_dim}, p + "w_down");
  }
  validate_tensor(model.final_norm, {c.dim}, "final_norm");
  validate_tensor(model.lm_head, {c.vocab_size, c.dim}, "lm_head");
}

} // namespace

Model load_model(const std::filesystem::path &path,
                 std::size_t max_file_bytes) {
  const detail::MlmaArchive archive =
      detail::MlmaArchive::read(path, max_file_bytes);
  const ModelConfig config = parse_config(archive.config_json());

  const std::size_t expected_count =
      compute_expected_tensor_count(config.n_layers);
  if (archive.tensor_count() != expected_count) {
    throw std::runtime_error("load_model: expected " +
                             std::to_string(expected_count) +
                             " tensors, found " +
                             std::to_string(archive.tensor_count()));
  }

  std::vector<LayerWeights> layers;
  layers.reserve(config.n_layers);
  for (std::size_t i = 0; i < config.n_layers; ++i) {
    layers.push_back(load_layer_weights(archive, i));
  }

  Model model{
      .config = config,
      .token_embedding = archive.load_tensor("token_embedding"),
      .layers = std::move(layers),
      .final_norm = archive.load_tensor("final_norm"),
      .lm_head = archive.load_tensor("lm_head"),
  };

  validate_model(model);
  return model;
}

} // namespace mini_llama
