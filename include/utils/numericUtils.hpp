#include <cstdint>
#include <cstdint>
#include <stdexcept>
#include <vector>
#include "../model/tensor/tensorView.hpp"

float uint16_to_fp32(uint16_t value)
{
    _Float16 half = __builtin_bit_cast(_Float16, value);
    return static_cast<float>(half);
}

inline float void_to_fp32(const void* data, DType dtype, int offset)
{
    if (!data)
        throw std::invalid_argument("Null tensor data.");

    switch (dtype)
    {
        case DType::FLOAT32:
            return (static_cast<const float*>(data))[offset];

        case DType::INT32:
            return static_cast<float>((static_cast<const int32_t*>(data))[offset]);

        case DType::INT8:
            return static_cast<float>((static_cast<const int8_t*>(data))[offset]);

        case DType::FLOAT16:
            return static_cast<float>((static_cast<const _Float16*>(data))[offset]);

        default:
            throw std::invalid_argument("Unsupported data type.");
    }
}