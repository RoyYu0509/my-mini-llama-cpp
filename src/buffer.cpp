#include "mini_llama/buffer.hpp"

#include <stdexcept>
#include <utility>

namespace mini_llama {

Buffer::Buffer(std::size_t size, float fill) {
    if (size == 0) {
        throw std::invalid_argument("Buffer size must be greater than 0");
    }
    data_.assign(size, fill);
}

Buffer::Buffer(std::vector<float> data) {
    if (data.empty()) {
        throw std::invalid_argument("Buffer data must not be empty");
    }
    data_ = std::move(data);
}

std::size_t Buffer::size() const noexcept {
    return data_.size();
}

const std::vector<float>& Buffer::data() const noexcept {
    return data_;
}

float& Buffer::at(std::size_t index) { // 返回 reference
    return data_.at(index);
}

const float& Buffer::at(std::size_t index) const {
    return data_.at(index);
}

} // namespace mini_llama
