#pragma once

#include <cstddef>

#include "mini_llama/tensor.hpp"

namespace mini_llama {

enum class RopeType {
  Normal, // Adjacent pairs: (2i, 2i + 1) (LLaMA native layout)
  NeoX,   // Split-half pairs: (i, i + head_dim / 2) (Qwen / GPT-NeoX / HF)
};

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

// SwiGLU gated activation (single-pass fused, strictly same shape):
// y[i] = silu(gate[i]) * up[i]
// gate: [...], up: [...] -> [...]
Tensor swiglu(const Tensor &gate, const Tensor &up);

// Rotary Position Embedding (RoPE) for a single token's Q or K tensor:
// x: [n_heads, head_dim] (head_dim must be positive and even)
// -> [n_heads, head_dim] (returns a fresh Tensor, never mutates x)
// pos: 0-based token position; theta: finite and > 0
Tensor rope(const Tensor &x, std::size_t pos, float theta = 10000.0f,
            RopeType type = RopeType::Normal);

} // namespace mini_llama
