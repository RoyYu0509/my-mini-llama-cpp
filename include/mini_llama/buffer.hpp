#pragma once

#include <cstddef>
#include <vector>

namespace mini_llama {

class Buffer {
public:
    Buffer() = delete;
    explicit Buffer(std::size_t size, float fill = 0.0f);
    explicit Buffer(std::vector<float> data);

    ~Buffer() = default;
    Buffer(const Buffer&) = default;
    Buffer& operator=(const Buffer&) = default;
    Buffer(Buffer&&) noexcept = default;
    Buffer& operator=(Buffer&&) noexcept = default;

    std::size_t size() const noexcept;
    const std::vector<float>& data() const noexcept;

    float& at(std::size_t index);
    const float& at(std::size_t index) const;

private:
    std::vector<float> data_;
};

} // namespace mini_llama
