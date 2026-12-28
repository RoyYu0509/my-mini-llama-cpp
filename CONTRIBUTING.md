# C++ 变量命名

源码和测试都使用 `snake_case`。Tensor 直接按计算角色命名。取出数据、指针或某个元素后，保留来源名称，让读者能从变量名看出它与原 Tensor 的关系。

| 含义 | 约定 | 示例 |
|---|---|---|
| Tensor 和它的引用 | 使用角色名或公式中的符号 | `gate`、`up`、`weight`、`x` |
| 转置后的 Tensor | `_transposed` | `weight_transposed` |
| Buffer 和它的引用 | `_buf` | `input_buf`、`filled_buf` |
| 元素数据容器和它的引用 | `_data` | `x_data`、`out_data` |
| Raw pointer | `_ptr` | `x_ptr` |
| 单个元素 | `_val` 或清晰的数学符号 | `gate_val`、`max_val` |
| Shape 和 strides | `_shape`、`_strides`，单个步长用 `_stride` | `out_shape`、`x_strides`、`a_row_stride` |

例如，`x.data()` 返回数据容器的引用，继续调用一次 `.data()` 才得到裸指针。

```cpp
const auto &x_data = x.data();
const float *x_ptr = x_data.data();
const float x_val = x_ptr[0];
```

局部索引和数学量可以沿用 `i`、`j`、`sum`、`angle`。通用函数的参数可以直接叫 `shape` 或 `strides`。避免用 `_t`、`_b` 标记类型。
