#include "mini_llama/tensor.hpp"

#include <limits>
#include <stdexcept>
#include <utility>

namespace mini_llama {

namespace {

std::size_t validate_and_compute_numel(const std::vector<std::size_t>& shape) {
    if (shape.empty()) {
        throw std::invalid_argument("Tensor shape must not be empty");
    }

    std::size_t total = 1;
    for (std::size_t dim : shape) {
        if (dim == 0) {
            throw std::invalid_argument("Tensor shape dimensions must be greater than 0");
        }
        if (dim > std::numeric_limits<std::size_t>::max() / total) {
            throw std::overflow_error("Tensor shape element count overflows size_t");
        }
        total *= dim;
    }
    return total;
}

std::vector<std::size_t> compute_row_major_strides(const std::vector<std::size_t>& shape) {
    std::vector<std::size_t> strides(shape.size());
    std::size_t stride = 1;
    for (std::size_t i = shape.size(); i-- > 0;) {
        strides[i] = stride;
        stride *= shape[i];
    }
    return strides;
}

std::shared_ptr<Buffer> make_validated_buffer(const std::vector<std::size_t>& shape,
                                              std::vector<float>&& data) {
    const std::size_t numel = validate_and_compute_numel(shape);
    if (data.size() != numel) {
        throw std::invalid_argument("Tensor data size does not match shape");
    }
    return std::make_shared<Buffer>(std::move(data));
}

std::size_t compute_flat_index(const std::vector<std::size_t>& shape,
                               const std::vector<std::size_t>& strides,
                               const std::vector<std::size_t>& indices) {
    if (indices.size() != shape.size()) {
        throw std::invalid_argument("Tensor index rank does not match tensor ndim");
    }

    std::size_t flat_index = 0;
    for (std::size_t i = 0; i < shape.size(); ++i) {
        if (indices[i] >= shape[i]) {
            throw std::out_of_range("Tensor index out of range");
        }
        flat_index += indices[i] * strides[i];
    }
    return flat_index;
}

bool is_row_major_contiguous(const std::vector<std::size_t>& shape,
                             const std::vector<std::size_t>& strides) noexcept {
    std::size_t expected_stride = 1;
    for (std::size_t i = shape.size(); i-- > 0;) {
        if (shape[i] != 1) {
            if (strides[i] != expected_stride) {
                return false;
            }
            expected_stride *= shape[i];
        }
    }
    return true;
}

} // namespace

Tensor::Tensor(std::vector<std::size_t> shape, float fill)
    : buffer_(std::make_shared<Buffer>(validate_and_compute_numel(shape), fill)),
      shape_(std::move(shape)),
      strides_(compute_row_major_strides(shape_)) {}

Tensor::Tensor(std::vector<std::size_t> shape, std::vector<float> data)
    : buffer_(make_validated_buffer(shape, std::move(data))),
      shape_(std::move(shape)),
      strides_(compute_row_major_strides(shape_)) {}

const std::vector<std::size_t>& Tensor::shape() const noexcept {
    return shape_;
}

const std::vector<std::size_t>& Tensor::strides() const noexcept {
    return strides_;
}

std::size_t Tensor::size() const noexcept {
    return buffer_->size();
}

std::size_t Tensor::ndim() const noexcept {
    return shape_.size();
}

bool Tensor::is_contiguous() const noexcept {
    return is_row_major_contiguous(shape_, strides_);
}

const std::vector<float>& Tensor::data() const noexcept {
    return buffer_->data();
}

float& Tensor::at(const std::vector<std::size_t>& indices) {
    return buffer_->at(compute_flat_index(shape_, strides_, indices));
}

const float& Tensor::at(const std::vector<std::size_t>& indices) const {
    return static_cast<const Buffer&>(*buffer_).at(compute_flat_index(shape_, strides_, indices));
}

Tensor Tensor::reshape(std::vector<std::size_t> new_shape) const {
    if (!is_row_major_contiguous(shape_, strides_)) {
        throw std::runtime_error("Cannot reshape a non-contiguous Tensor");
    }

    const std::size_t new_numel = validate_and_compute_numel(new_shape);
    if (new_numel != size()) {
        throw std::invalid_argument("Tensor reshape element count does not match");
    }

    Tensor result(*this);
    result.strides_ = compute_row_major_strides(new_shape);
    result.shape_ = std::move(new_shape);
    return result;
}

Tensor Tensor::transpose(std::size_t dim0, std::size_t dim1) const {
    if (dim0 >= ndim() || dim1 >= ndim()) {
        throw std::out_of_range("Tensor transpose dimension out of range");
    }

    Tensor result(*this);
    if (dim0 == dim1) {
        return result;
    }

    std::swap(result.shape_[dim0], result.shape_[dim1]);
    std::swap(result.strides_[dim0], result.strides_[dim1]);
    return result;
}

} // namespace mini_llama
