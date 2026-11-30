#pragma once

#include <stdexcept>
#include <stddef.h>
#include "../model/tensor/tensorView.hpp"

enum class Matsclop : uint8_t
{
    ADD,
    SUB,
    MUL,
    DIV
};

TensorView matadd(const TensorView &A, const TensorView &B, bool inPlace)
{
    if ((A.shape[0] != B.shape[0]) || (A.shape[1] != B.shape[1]))
    {
        throw std::invalid_argument("Matrix dimensions do not match for multiplication.");
    }

    size_t M = A.shape[0];
    size_t N = A.shape[1];

    TensorView result;
    result.data = new float[M * N];
    result.dtype = DType::FLOAT32;
    result.ndim = 2;
    result.shape.resize(2);
    result.strides.resize(2);
    result.shape[0] = M;
    result.shape[1] = N;
    result.strides[0] = N;
    result.strides[1] = 1;

    for (int m = 0; m < M; ++m)
    {
        for (int n = 0; n < N; ++n)
        {
            float sum = 0.0f;
            int offsetA = m * A.strides[0] + n * A.strides[1];
            int offsetB = m * B.strides[0] + n * B.strides[1];
            float dataA = void_to_fp32(A.data, A.dtype, offsetA);
            float dataB = void_to_fp32(B.data, B.dtype, offsetB);
            sum += dataA + dataB;

            if (inPlace)
            {
                static_cast<float *>(A.data)[offsetA] = sum;
            }
            else
            {
                static_cast<float *>(result.data)[m * N + n] = sum;
            }
        }
    }

    if (inPlace)
    {
        return A;
    }

    return result;
}

TensorView matscl(const TensorView &A, float B, bool inPlace, Matsclop op)
{
    size_t M = A.shape[0];
    size_t N = A.shape[1];

    TensorView result;
    result.data = new float[M * N];
    result.dtype = DType::FLOAT32;
    result.ndim = 2;
    result.shape.resize(2);
    result.strides.resize(2);
    result.shape[0] = M;
    result.shape[1] = N;
    result.strides[0] = N;
    result.strides[1] = 1;

    for (int m = 0; m < M; ++m)
    {
        for (int n = 0; n < N; ++n)
        {
            float sum = 0.0f;
            int offset = m * A.strides[0] + n * A.strides[1];
            float data = void_to_fp32(A.data, A.dtype, offset);
            switch (op)
            {
            case Matsclop::ADD:
                sum += data + B;
                break;
            case Matsclop::DIV:
                sum += data / B;
                break;
            case Matsclop::MUL:
                sum += data * B;
                break;
            case Matsclop::SUB:
                sum += data - B;
                break;
            default:
                break;
            }
            if (inPlace)
            {
                static_cast<float *>(A.data)[offset] = sum;
            }
            else
            {
                static_cast<float *>(result.data)[m * N + n] = sum;
            }
        }
    }

    if (inPlace)
    {
        return A;
    }

    return result;
}

TensorView matmul(const TensorView &A, const TensorView &B)
{
    // float *data = static_cast<float *>(A.data);
    // float *weights = static_cast<float *>(B.data);

    if (A.ndim != 2 || B.ndim != 2)
    {
        throw std::invalid_argument("Both tensors must be 2D for matrix multiplication.");
    }

    if (A.shape[1] != B.shape[0])
    {
        throw std::invalid_argument("Matrix dimensions do not match for multiplication.");
    }

    size_t M = A.shape[0];
    size_t K = A.shape[1];
    size_t N = B.shape[1];

    TensorView result;
    result.data = new float[M * N];
    result.dtype = DType::FLOAT32;
    result.ndim = 2;
    result.shape.resize(2);
    result.strides.resize(2);
    result.shape[0] = M;
    result.shape[1] = N;
    result.strides[0] = N;
    result.strides[1] = 1;

    // Row A
    for (int m = 0; m < M; ++m)
    {
        for (int n = 0; n < N; ++n)
        {
            float sum = 0.0f;
            for (int k = 0; k < K; ++k)
            {
                int offsetA = m * A.strides[0] + k * A.strides[1];
                int offsetB = k * B.strides[0] + n * B.strides[1];
                float data = void_to_fp32(A.data, A.dtype, offsetA);
                float weights = void_to_fp32(B.data, B.dtype, offsetB);
                sum += data * weights;
            }
            static_cast<float *>(result.data)[m * N + n] = sum;
        }
    }

    return result;
}