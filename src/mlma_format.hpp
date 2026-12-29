#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <iosfwd>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include <nlohmann/json.hpp>

#include "mini_llama/tensor.hpp"

namespace mini_llama::detail {

struct TensorMeta {
  std::string name;
  std::vector<std::size_t> shape;
  std::size_t begin = 0;
  std::size_t end = 0;
};

using TensorIndex = std::unordered_map<std::string, TensorMeta>;

// Owns a validated MLMA container body, metadata index, and raw config JSON.
// Knows nothing about Llama architecture, layer names, or ModelConfig schema.
class MlmaArchive {
public:
  static MlmaArchive read(const std::filesystem::path &path,
                          std::size_t max_file_bytes);

  const nlohmann::json &config_json() const noexcept { return config_json_; }
  std::size_t tensor_count() const noexcept { return tensors_.size(); }
  Tensor load_tensor(std::string_view name) const;

private:
  MlmaArchive(nlohmann::json config_json, TensorIndex tensors,
              std::vector<std::uint8_t> body,
              std::size_t payload_offset_in_body);

  static MlmaArchive read_v1(std::istream &file, std::size_t file_size,
                             std::uint64_t header_len);

  std::span<const std::uint8_t> payload() const noexcept;

  nlohmann::json config_json_;
  TensorIndex tensors_;
  std::vector<std::uint8_t> body_;
  std::size_t payload_offset_in_body_ = 0;
};

} // namespace mini_llama::detail
