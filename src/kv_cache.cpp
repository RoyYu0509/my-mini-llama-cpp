#include "mini_llama/kv_cache.hpp"

#include <cstddef>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

namespace mini_llama {

namespace {

std::size_t checked_mul(std::size_t a, std::size_t b, const char *message) {
  if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a) {
    throw std::overflow_error(message);
  }
  return a * b;
}

void validate_positive(std::size_t value, const char *name) {
  if (value == 0) {
    throw std::invalid_argument(std::string("KVCache: ") + name +
                                " must be greater than 0");
  }
}

void validate_kv_tensor(const Tensor &t, std::size_t expected_heads,
                        std::size_t expected_head_dim, const char *name) {
  if (t.ndim() != 2 || t.shape()[0] != expected_heads ||
      t.shape()[1] != expected_head_dim) {
    throw std::invalid_argument(std::string("KVCache::write: ") + name +
                                " must have shape [n_kv_heads, head_dim]");
  }
  if (!t.is_contiguous()) {
    throw std::invalid_argument(std::string("KVCache::write: ") + name +
                                " must be contiguous");
  }
}

} // namespace

KVCache::KVCache(std::size_t n_layers, std::size_t n_kv_heads,
                 std::size_t max_seq_len, std::size_t head_dim)
    : n_layers_(n_layers), max_seq_len_(max_seq_len), n_kv_heads_(n_kv_heads),
      head_dim_(head_dim) {
  validate_positive(n_layers_, "n_layers");
  validate_positive(n_kv_heads_, "n_kv_heads");
  validate_positive(max_seq_len_, "max_seq_len");
  validate_positive(head_dim_, "head_dim");

  std::size_t total =
      checked_mul(n_layers_, n_kv_heads_, "KVCache: buffer size overflows");
  total = checked_mul(total, max_seq_len_, "KVCache: buffer size overflows");
  total = checked_mul(total, head_dim_, "KVCache: buffer size overflows");
  if (total > std::numeric_limits<std::size_t>::max() / sizeof(float)) {
    throw std::overflow_error("KVCache: buffer byte size overflows");
  }

  k_data_.assign(total, 0.0f);
  v_data_.assign(total, 0.0f);
}

std::size_t KVCache::n_layers() const noexcept { return n_layers_; }
std::size_t KVCache::max_seq_len() const noexcept { return max_seq_len_; }
std::size_t KVCache::n_kv_heads() const noexcept { return n_kv_heads_; }
std::size_t KVCache::head_dim() const noexcept { return head_dim_; }

std::size_t KVCache::head_offset(std::size_t layer, std::size_t kv_head,
                                 std::size_t pos) const {
  return ((layer * n_kv_heads_ + kv_head) * max_seq_len_ + pos) * head_dim_;
}

void KVCache::write(std::size_t layer, std::size_t pos, const Tensor &k,
                    const Tensor &v) {
  if (layer >= n_layers_) {
    throw std::out_of_range("KVCache::write: layer out of range");
  }
  if (pos >= max_seq_len_) {
    throw std::out_of_range("KVCache::write: pos out of range");
  }
  validate_kv_tensor(k, n_kv_heads_, head_dim_, "k");
  validate_kv_tensor(v, n_kv_heads_, head_dim_, "v");

  const std::vector<float> &k_src = k.data();
  const std::vector<float> &v_src = v.data();
  const std::size_t k_row_stride = k.strides()[0];
  const std::size_t v_row_stride = v.strides()[0];
  const std::size_t bytes_per_head = head_dim_ * sizeof(float);

  for (std::size_t h = 0; h < n_kv_heads_; ++h) {
    const std::size_t dst_offset = head_offset(layer, h, pos);
    std::memcpy(k_data_.data() + dst_offset, k_src.data() + h * k_row_stride,
                bytes_per_head);
    std::memcpy(v_data_.data() + dst_offset, v_src.data() + h * v_row_stride,
                bytes_per_head);
  }
}

std::span<const float> KVCache::read_slice(const std::vector<float> &storage,
                                           std::size_t layer,
                                           std::size_t kv_head,
                                           std::size_t pos) const {
  if (layer >= n_layers_) {
    throw std::out_of_range("KVCache::read: layer out of range");
  }
  if (kv_head >= n_kv_heads_) {
    throw std::out_of_range("KVCache::read: kv_head out of range");
  }
  if (pos >= max_seq_len_) {
    throw std::out_of_range("KVCache::read: pos out of range");
  }

  const std::size_t base = head_offset(layer, kv_head, 0);
  const std::size_t count = (pos + 1) * head_dim_;
  return std::span<const float>(storage.data() + base, count);
}

std::span<const float> KVCache::read_keys(std::size_t layer,
                                          std::size_t kv_head,
                                          std::size_t pos) const {
  return read_slice(k_data_, layer, kv_head, pos);
}

std::span<const float> KVCache::read_values(std::size_t layer,
                                            std::size_t kv_head,
                                            std::size_t pos) const {
  return read_slice(v_data_, layer, kv_head, pos);
}

} // namespace mini_llama
