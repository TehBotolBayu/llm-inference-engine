#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

enum class DType : uint8_t {
    FLOAT32,
    INT32,
    FLOAT16,
    INT8
};

struct TensorView {
    void* data;
    DType dtype;

    uint8_t ndim;
    std::vector<int> shape;
    std::vector<int> strides;
};  