#pragma once

#include <cstddef>
#include <memory>
#include <vector>

#include "mini_llama/buffer.hpp"

namespace mini_llama {

class Tensor {
public:
  Tensor() = delete;
  explicit Tensor(std::vector<std::size_t> shape, float fill = 0.0f);
  Tensor(std::vector<std::size_t> shape, std::vector<float> data);

  ~Tensor() = default;
  Tensor(const Tensor &) = default;
  Tensor &operator=(const Tensor &) = default;
  Tensor(Tensor &&) noexcept = default;
  Tensor &operator=(Tensor &&) noexcept = default;

  const std::vector<std::size_t> &shape() const noexcept;
  const std::vector<std::size_t> &strides() const noexcept;
  std::size_t size() const noexcept;
  std::size_t ndim() const noexcept;
  bool is_contiguous() const noexcept;
  const std::vector<float> &data() const noexcept;

  float &at(const std::vector<std::size_t> &indices);
  const float &at(const std::vector<std::size_t> &indices) const;

  Tensor reshape(std::vector<std::size_t> new_shape) const;
  Tensor transpose(std::size_t dim0, std::size_t dim1) const;

private:
  std::shared_ptr<Buffer> buffer_;
  std::vector<std::size_t> shape_;
  std::vector<std::size_t> strides_;
};

} // namespace mini_llama
