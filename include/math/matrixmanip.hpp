#pragma once

#include <stdexcept>
#include <cstring>
#include "../model/tensor/tensorView.hpp"
#include "../utils/numericUtils.hpp"

TensorView matrixRowBroadcast(TensorView &A, int nRow)
{
    if (A.ndim != 1)
    {
        throw std::invalid_argument(
            "matrixRowBroadcast: Input tensor must be 1D");
    }

    if (nRow <= 0)
    {
        throw std::invalid_argument(
            "matrixRowBroadcast: nRow must be positive");
    }

    if (A.shape.size() != 1 || A.strides.size() != 1)
    {
        throw std::invalid_argument(
            "matrixRowBroadcast: Invalid tensor metadata");
    }

    TensorView result;

    result.data = A.data;
    result.dtype = A.dtype;

    result.ndim = 2;

    // Result shape: [nRow, N]
    result.shape = {
        nRow,
        A.shape[0]};

    // Zero stride means every row references the same data.
    result.strides = {
        0,
        A.strides[0]};

    return result;
}

void reshape(TensorView& tensor, std::vector<int> newShape)
{
    int oldSize = 1;
    for (int dim : tensor.shape)
        oldSize *= dim;

    int newSize = 1;
    for (int dim : newShape)
        newSize *= dim;

    if (oldSize != newSize)
        throw std::invalid_argument("Reshape must preserve element count");

    tensor.shape = newShape;
    tensor.ndim = static_cast<uint8_t>(newShape.size());

    // Recalculate contiguous strides
    tensor.strides.resize(tensor.ndim);

    int stride = 1;
    for (int i = tensor.ndim - 1; i >= 0; --i)
    {
        tensor.strides[i] = stride;
        stride *= tensor.shape[i];
    }
}