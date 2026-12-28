#include "mini_llama/ops.hpp"

#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace mini_llama {

namespace {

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

void advance_index(std::vector<std::size_t> &idx,
                   const std::vector<std::size_t> &shape) {
  for (std::size_t d = shape.size(); d-- > 0;) {
    if (++idx[d] < shape[d]) {
      return;
    }
    idx[d] = 0;
  }
}

} // namespace

Tensor matmul(const Tensor &a, const Tensor &b) {
  if (a.ndim() != 2 || b.ndim() != 2) {
    throw std::invalid_argument("matmul: expected 2D tensors, got " +
                                format_shape(a.shape()) + " and " +
                                format_shape(b.shape()));
  }
  if (a.shape()[1] != b.shape()[0]) {
    throw std::invalid_argument("matmul: inner dimension mismatch " +
                                format_shape(a.shape()) + " vs " +
                                format_shape(b.shape()));
  }

  const std::size_t m = a.shape()[0];
  const std::size_t k = a.shape()[1];
  const std::size_t n = b.shape()[1];

  const auto &a_data = a.data();
  const auto &b_data = b.data();
  const std::size_t a_row_stride = a.strides()[0];
  const std::size_t a_col_stride = a.strides()[1];
  const std::size_t b_row_stride = b.strides()[0];
  const std::size_t b_col_stride = b.strides()[1];

  if (m != 0 && n > std::numeric_limits<std::size_t>::max() / m) {
    throw std::overflow_error("matmul: output size overflows size_t");
  }
  const std::size_t out_size = m * n;
  std::vector<float> out_data(out_size, 0.0f);
  if (b.is_contiguous()) {
    // Row-major B: i-p-j keeps both B and output writes sequential.
    for (std::size_t i = 0; i < m; ++i) {
      for (std::size_t p = 0; p < k; ++p) {
        const float a_val = a_data[i * a_row_stride + p * a_col_stride];
        for (std::size_t j = 0; j < n; ++j) {
          out_data[i * n + j] += a_val * b_data[p * b_row_stride + j];
        }
      }
    }
  } else {
    // Non-contiguous (e.g. transposed) B: i-j-p reads B sequentially along p.
    for (std::size_t i = 0; i < m; ++i) {
      for (std::size_t j = 0; j < n; ++j) {
        float sum = 0.0f;
        for (std::size_t p = 0; p < k; ++p) {
          sum += a_data[i * a_row_stride + p * a_col_stride] *
                 b_data[p * b_row_stride + j * b_col_stride];
        }
        out_data[i * n + j] = sum;
      }
    }
  }
  return Tensor({m, n}, std::move(out_data));
}

Tensor linear(const Tensor &x, const Tensor &weight) {
  if (x.ndim() != 1 && x.ndim() != 2) {
    throw std::invalid_argument("linear: expected 1D or 2D input x, got " +
                                format_shape(x.shape()));
  }
  if (weight.ndim() != 2) {
    throw std::invalid_argument("linear: expected 2D weight, got " +
                                format_shape(weight.shape()));
  }

  const std::size_t in_features = (x.ndim() == 1) ? x.shape()[0] : x.shape()[1];
  if (weight.shape()[1] != in_features) {
    throw std::invalid_argument(
        "linear: in_features mismatch x=" + format_shape(x.shape()) +
        " vs weight=" + format_shape(weight.shape()));
  }

  const Tensor weight_transposed = weight.transpose(0, 1);
  if (x.ndim() == 1) {
    const Tensor x_2d = x.reshape({1, in_features});
    const Tensor y_2d = matmul(x_2d, weight_transposed);
    return y_2d.reshape({y_2d.shape()[1]});
  }
  return matmul(x, weight_transposed);
}

Tensor rmsnorm(const Tensor &x, const Tensor &weight, float eps) {
  if (x.ndim() != 1 || weight.ndim() != 1) {
    throw std::invalid_argument(
        "rmsnorm: expected 1D tensors, got x=" + format_shape(x.shape()) +
        " and weight=" + format_shape(weight.shape()));
  }
  if (x.shape()[0] != weight.shape()[0]) {
    throw std::invalid_argument(
        "rmsnorm: shape mismatch x=" + format_shape(x.shape()) +
        " vs weight=" + format_shape(weight.shape()));
  }
  if (!std::isfinite(eps) || eps <= 0.0f) {
    throw std::invalid_argument("rmsnorm: eps must be finite and positive");
  }

  const std::size_t n = x.shape()[0];
  const auto &x_data = x.data();
  const auto &weight_data = weight.data();
  const std::size_t x_stride = x.strides()[0];
  const std::size_t weight_stride = weight.strides()[0];

  float sum_sq = 0.0f;
  for (std::size_t i = 0; i < n; ++i) {
    const float x_val = x_data[i * x_stride];
    sum_sq += x_val * x_val;
  }
  const float scale = 1.0f / std::sqrt(sum_sq / static_cast<float>(n) + eps);

  std::vector<float> out_data(n);
  for (std::size_t i = 0; i < n; ++i) {
    out_data[i] = x_data[i * x_stride] * scale * weight_data[i * weight_stride];
  }
  return Tensor(x.shape(), std::move(out_data));
}

Tensor softmax(const Tensor &x) {
  if (x.ndim() != 1) {
    throw std::invalid_argument("softmax: expected 1D tensor, got " +
                                format_shape(x.shape()));
  }

  const std::size_t n = x.shape()[0];
  const auto &x_data = x.data();
  const std::size_t x_stride = x.strides()[0];

  float max_val = x_data[0];
  for (std::size_t i = 1; i < n; ++i) {
    const float x_val = x_data[i * x_stride];
    if (x_val > max_val) {
      max_val = x_val;
    }
  }

  std::vector<float> out_data(n);
  float sum = 0.0f;
  for (std::size_t i = 0; i < n; ++i) {
    out_data[i] = std::exp(x_data[i * x_stride] - max_val);
    sum += out_data[i];
  }
  for (std::size_t i = 0; i < n; ++i) {
    out_data[i] /= sum;
  }
  return Tensor(x.shape(), std::move(out_data));
}

Tensor silu(const Tensor &x) {
  const auto &x_shape = x.shape();
  std::vector<float> out_data(x.size());
  std::vector<std::size_t> idx(x_shape.size(), 0);

  for (std::size_t i = 0; i < x.size(); ++i) {
    const float x_val = x.at(idx);
    out_data[i] = x_val / (1.0f + std::exp(-x_val));
    advance_index(idx, x_shape);
  }
  return Tensor(x_shape, std::move(out_data));
}

Tensor add(const Tensor &a, const Tensor &b) {
  if (a.shape() != b.shape()) {
    throw std::invalid_argument("add: shape mismatch " +
                                format_shape(a.shape()) + " vs " +
                                format_shape(b.shape()));
  }

  const auto &out_shape = a.shape();
  std::vector<float> out_data(a.size());
  std::vector<std::size_t> idx(out_shape.size(), 0);

  for (std::size_t i = 0; i < a.size(); ++i) {
    out_data[i] = a.at(idx) + b.at(idx);
    advance_index(idx, out_shape);
  }
  return Tensor(out_shape, std::move(out_data));
}

Tensor mul(const Tensor &a, const Tensor &b) {
  if (a.shape() != b.shape()) {
    throw std::invalid_argument("mul: shape mismatch " +
                                format_shape(a.shape()) + " vs " +
                                format_shape(b.shape()));
  }

  const auto &out_shape = a.shape();
  std::vector<float> out_data(a.size());
  std::vector<std::size_t> idx(out_shape.size(), 0);

  for (std::size_t i = 0; i < a.size(); ++i) {
    out_data[i] = a.at(idx) * b.at(idx);
    advance_index(idx, out_shape);
  }
  return Tensor(out_shape, std::move(out_data));
}

Tensor swiglu(const Tensor &gate, const Tensor &up) {
  if (gate.shape() != up.shape()) {
    throw std::invalid_argument("swiglu: shape mismatch gate=" +
                                format_shape(gate.shape()) + " vs up=" +
                                format_shape(up.shape()));
  }

  const auto &out_shape = gate.shape();
  std::vector<float> out_data(gate.size());
  std::vector<std::size_t> idx(out_shape.size(), 0);
  for (std::size_t i = 0; i < gate.size(); ++i) {
    const float gate_val = gate.at(idx);
    const float silu_val = gate_val / (1.0f + std::exp(-gate_val));
    out_data[i] = silu_val * up.at(idx);
    advance_index(idx, out_shape);
  }
  return Tensor(out_shape, std::move(out_data));
}

Tensor rope(const Tensor &x, std::size_t pos, float theta, RopeType type) {
  if (x.ndim() != 2) {
    throw std::invalid_argument("rope: expected [n_heads, head_dim], got " +
                                format_shape(x.shape()));
  }
  const std::size_t n_heads = x.shape()[0];
  const std::size_t head_dim = x.shape()[1];
  if (head_dim == 0 || head_dim % 2 != 0) {
    throw std::invalid_argument("rope: head_dim must be positive and even, got " +
                                std::to_string(head_dim));
  }
  if (!std::isfinite(theta) || theta <= 0.0f) {
    throw std::invalid_argument("rope: theta must be finite and positive");
  }
  if (type != RopeType::Normal && type != RopeType::NeoX) {
    throw std::invalid_argument("rope: unknown RopeType");
  }

  const std::size_t half_dim = head_dim / 2;
  const auto &x_data = x.data();
  const auto &x_strides = x.strides();
  std::vector<float> out_data(x.size());
  for (std::size_t i = 0; i < half_dim; ++i) {
    const std::size_t first_idx = type == RopeType::Normal ? 2 * i : i;
    const std::size_t second_idx =
        type == RopeType::Normal ? 2 * i + 1 : i + half_dim;
    const double angle = pos / std::pow(theta, 2.0 * i / head_dim);
    const double cos_angle = std::cos(angle);
    const double sin_angle = std::sin(angle);

    // All heads of this token use the same angle for pair i.
    for (std::size_t h = 0; h < n_heads; ++h) {
      const std::size_t x_base = h * x_strides[0];
      const float first_val = x_data[x_base + first_idx * x_strides[1]];
      const float second_val = x_data[x_base + second_idx * x_strides[1]];
      out_data[h * head_dim + first_idx] =
          first_val * cos_angle - second_val * sin_angle;
      out_data[h * head_dim + second_idx] =
          first_val * sin_angle + second_val * cos_angle;
    }
  }
  return Tensor(x.shape(), std::move(out_data));
}

} // namespace mini_llama
