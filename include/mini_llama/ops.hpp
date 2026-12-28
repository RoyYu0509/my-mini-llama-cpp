#pragma once

#include "mini_llama/tensor.hpp"

namespace mini_llama {

// Matrix multiplication: C = A * B
// a: [m, k], b: [k, n] -> [m, n]
Tensor matmul(const Tensor &a, const Tensor &b);

// Linear projection: y = x * weight^T
// x: [in_features] or [m, in_features], weight: [out_features, in_features]
// -> [out_features] or [m, out_features] (preserves x rank)
Tensor linear(const Tensor &x, const Tensor &weight);

// Root Mean Square Layer Normalization:
// y[i] = x[i] / sqrt(mean(x^2) + eps) * weight[i]
// x: [dim], weight: [dim] -> [dim]
Tensor rmsnorm(const Tensor &x, const Tensor &weight, float eps = 1e-5f);

// Numerically stable Softmax over a 1D tensor:
// y[i] = exp(x[i] - max(x)) / sum_j exp(x[j] - max(x))
// x: [n] -> [n]
Tensor softmax(const Tensor &x);

// SiLU (Swish) activation:
// y[i] = x[i] * sigmoid(x[i]) = x[i] / (1 + exp(-x[i]))
// x: [...] -> [...] (same shape as x)
Tensor silu(const Tensor &x);

// Element-wise addition (strictly same shape, no broadcasting):
// a: [...], b: [...] -> [...]
Tensor add(const Tensor &a, const Tensor &b);

// Element-wise multiplication (strictly same shape, no broadcasting):
// a: [...], b: [...] -> [...]
Tensor mul(const Tensor &a, const Tensor &b);

} // namespace mini_llama
