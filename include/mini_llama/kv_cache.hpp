#pragma once

#include <cstddef>
#include <span>
#include <vector>

#include "mini_llama/tensor.hpp"

namespace mini_llama {

class KVCache {
public:
  KVCache() = delete;
  KVCache(std::size_t n_layers, std::size_t n_kv_heads,
          std::size_t max_seq_len, std::size_t head_dim);

  std::size_t n_layers() const noexcept;
  std::size_t max_seq_len() const noexcept;
  std::size_t n_kv_heads() const noexcept;
  std::size_t head_dim() const noexcept;

  void write(std::size_t layer, std::size_t pos, const Tensor &k,
             const Tensor &v);

  std::span<const float> read_keys(std::size_t layer, std::size_t kv_head,
                                   std::size_t pos) const;
  std::span<const float> read_values(std::size_t layer, std::size_t kv_head,
                                     std::size_t pos) const;

private:
  std::size_t head_offset(std::size_t layer, std::size_t kv_head,
                          std::size_t pos) const;
  std::span<const float> read_slice(const std::vector<float> &storage,
                                    std::size_t layer, std::size_t kv_head,
                                    std::size_t pos) const;

  std::size_t n_layers_;
  std::size_t max_seq_len_;
  std::size_t n_kv_heads_;
  std::size_t head_dim_;

  std::vector<float> k_data_;
  std::vector<float> v_data_;
};

} // namespace mini_llama
