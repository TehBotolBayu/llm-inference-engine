// #pragma once

// #include <cmath>
// #include "../model/tensor/tensorView.hpp"
// #include "../math/matrixop.hpp"
// #include "../math/matrixmanip.hpp"

// #define VECTORDIMF 768.0f

// TensorView getAttention(TensorView tensorlist[3])
// {
//     // 0 is Q, 1 is K, 2 is V
//     TensorView Q = tensorlist[0];
//     TensorView K = tensorlist[1];
//     TensorView V = tensorlist[2];

//     reshape(Q, {12, Q.shape[0], 64});
//     reshape(Q, {12, K.shape[0], 64});
//     reshape(Q, {12, V.shape[0], 64});

//     // transpose the K
//     K.strides = {1, K.shape[1]};
//     TensorView QK = matmul(Q, K);
//     float dksqrt = std::sqrt(VECTORDIMF);
//     matscl(QK, dksqrt, true, Matsclop::DIV);
//     TensorView att = matmul(QK, V);
//     return att;
// }