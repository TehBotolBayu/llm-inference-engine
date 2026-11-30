#pragma once

#include <iostream>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <vector>
#include <iomanip>

#include "../include/model/facebookOPT/layers.hpp"
#include "../include/model/tensor/tensorView.hpp"
#include "../include/math/matrixop.hpp"

void testMatadd()
{
    std::cout << "\n========== MATADD TEST ==========\n";

    auto check = [](const TensorView &tensor,
                    const std::vector<float> &expected,
                    const std::string &testName)
    {
        assert(tensor.dtype == DType::FLOAT32);

        const float *data = static_cast<const float *>(tensor.data);

        for (size_t i = 0; i < expected.size(); i++)
        {
            if (std::fabs(data[i] - expected[i]) > 1e-5f)
            {
                std::cerr << "[FAIL] " << testName
                          << " at index " << i
                          << ": expected " << expected[i]
                          << ", got " << data[i] << "\n";
                return false;
            }
        }

        std::cout << "[PASS] " << testName << "\n";
        return true;
    };

    // =====================================================
    // TEST 1: Basic contiguous matrix addition
    // =====================================================

    {
        float a[] = {
            1, 2, 3,
            4, 5, 6};

        float b[] = {
            10, 20, 30,
            40, 50, 60};

        TensorView A{
            a,
            DType::FLOAT32,
            2,
            {2, 3},
            {3, 1}};

        TensorView B{
            b,
            DType::FLOAT32,
            2,
            {2, 3},
            {3, 1}};

        TensorView C = matadd(A, B, false);

        check(C, {11, 22, 33, 44, 55, 66}, "Basic contiguous addition");
    }

    // =====================================================
    // TEST 2: A is transposed, B is contiguous
    // =====================================================

    {
        // Physical A storage: [2, 3]
        //
        // [1 2 3]
        // [4 5 6]
        //
        // Logical A view: [3, 2]
        //
        // [1 4]
        // [2 5]
        // [3 6]

        float a[] = {
            1, 2, 3,
            4, 5, 6};

        float b[] = {
            10, 20,
            30, 40,
            50, 60};

        TensorView A{
            a,
            DType::FLOAT32,
            2,
            {3, 2},
            {1, 3} // Transposed strides
        };

        TensorView B{
            b,
            DType::FLOAT32,
            2,
            {3, 2},
            {2, 1}};

        TensorView C = matadd(A, B, false);

        // Logical result:
        //
        // [11 24]
        // [32 45]
        // [53 66]

        check(C, {11, 24, 32, 45, 53, 66}, "A transposed + B contiguous");
    }

    // =====================================================
    // TEST 3: Both matrices are transposed
    // =====================================================

    {
        float a[] = {
            1, 2, 3,
            4, 5, 6};

        float b[] = {
            10, 20, 30,
            40, 50, 60};

        TensorView A{
            a,
            DType::FLOAT32,
            2,
            {3, 2},
            {1, 3}};

        TensorView B{
            b,
            DType::FLOAT32,
            2,
            {3, 2},
            {1, 3}};

        TensorView C = matadd(A, B, false);

        // Logical A:
        // [1 4]
        // [2 5]
        // [3 6]
        //
        // Logical B:
        // [10 40]
        // [20 50]
        // [30 60]
        //
        // Result:
        // [11 44]
        // [22 55]
        // [33 66]

        check(C, {11, 44, 22, 55, 33, 66}, "Both matrices transposed");
    }

    // =====================================================
    // TEST 4: In-place addition
    // =====================================================

    {
        float a[] = {
            1, 2,
            3, 4};

        float b[] = {
            10, 20,
            30, 40};

        TensorView A{
            a,
            DType::FLOAT32,
            2,
            {2, 2},
            {2, 1}};

        TensorView B{
            b,
            DType::FLOAT32,
            2,
            {2, 2},
            {2, 1}};

        TensorView C = matadd(A, B, true);

        check(C, {11, 22, 33, 44}, "In-place addition");

        // Verify original A was modified.
        assert(a[0] == 11);
        assert(a[1] == 22);
        assert(a[2] == 33);
        assert(a[3] == 44);

        std::cout << "[PASS] Original A modified\n";
    }

    // =====================================================
    // TEST 5: Out-of-place must preserve original A
    // =====================================================

    {
        float a[] = {
            1, 2,
            3, 4};

        float b[] = {
            10, 20,
            30, 40};

        TensorView A{
            a,
            DType::FLOAT32,
            2,
            {2, 2},
            {2, 1}};

        TensorView B{
            b,
            DType::FLOAT32,
            2,
            {2, 2},
            {2, 1}};

        TensorView C = matadd(A, B, false);

        check(C, {11, 22, 33, 44}, "Out-of-place addition");

        // Original A and B must remain unchanged.
        assert(a[0] == 1);
        assert(a[1] == 2);
        assert(a[2] == 3);
        assert(a[3] == 4);

        assert(b[0] == 10);
        assert(b[1] == 20);
        assert(b[2] == 30);
        assert(b[3] == 40);

        std::cout << "[PASS] Original A and B preserved\n";
    }

    // =====================================================
    // TEST 6: In-place addition with transposed A
    // =====================================================

    {
        float a[] = {
            1, 2, 3,
            4, 5, 6};

        float b[] = {
            10, 20,
            30, 40,
            50, 60};

        TensorView A{
            a,
            DType::FLOAT32,
            2,
            {3, 2},
            {1, 3}};

        TensorView B{
            b,
            DType::FLOAT32,
            2,
            {3, 2},
            {2, 1}};

        TensorView C = matadd(A, B, true);

        // Physical A after addition:
        //
        // [11 32 53]
        // [24 45 66]

        check(C, {11, 32, 53, 24, 45, 66}, "In-place transposed addition (physical storage)");

        assert(a[0] == 11);
        assert(a[1] == 32);
        assert(a[2] == 53);
        assert(a[3] == 24);
        assert(a[4] == 45);
        assert(a[5] == 66);

        std::cout << "[PASS] Transposed A physical storage modified\n";
    }

    std::cout << "========== TESTS FINISHED ==========\n";
}

void testMatmul()
{
    // A: 2x3
    // [1 2 3]
    // [4 5 6]

    TensorView A;
    A.data = new float[6]{1, 2, 3, 4, 5, 6};
    A.dtype = DType::FLOAT32;
    A.ndim = 2;
    A.shape = {2, 3};
    A.strides = {3, 1};

    // B: 3x2
    // [7  8]
    // [9  10]
    // [11 12]

    TensorView B;
    B.data = new float[6]{7, 8, 9, 10, 11, 12};
    B.dtype = DType::FLOAT32;
    B.ndim = 2;
    B.shape = {3, 2};
    B.strides = {2, 1};

    // Expected result: 2x2
    // [ 58  64]
    // [139 154]

    TensorView C = matmul(A, B);

    float expected[] = {
        58, 64,
        139, 154};

    assert(C.dtype == DType::FLOAT32);
    assert(C.ndim == 2);
    assert(C.shape == std::vector<int>({2, 2}));

    float *output = static_cast<float *>(C.data);

    for (int i = 0; i < 4; ++i)
    {
        assert(std::abs(output[i] - expected[i]) < 1e-5f);
    }

    std::cout << "Matmul test passed!\n";

    // Cleanup
    delete[] static_cast<float *>(A.data);
    delete[] static_cast<float *>(B.data);
    delete[] static_cast<float *>(C.data);
}

void testMatmulTranspose()
{
    std::cout << "\n=== Testing matmul with transposed TensorView ===\n";

    // Original A: 2x3
    // [1 2 3]
    // [4 5 6]

    float dataA[] = {
        1, 2, 3,
        4, 5, 6};

    TensorView A{
        .data = dataA,
        .dtype = DType::FLOAT32,
        .ndim = 2,
        .shape = {2, 3},
        .strides = {3, 1}};

    // Transposed A: 3x2
    // [1 4]
    // [2 5]
    // [3 6]
    //
    // No physical transpose occurs.
    // Only shape and strides are swapped.

    TensorView AT{
        .data = dataA,
        .dtype = DType::FLOAT32,
        .ndim = 2,
        .shape = {3, 2},
        .strides = {1, 3}};

    // B: 2x2
    // [7  8]
    // [9 10]

    float dataB[] = {
        7, 8,
        9, 10};

    TensorView B{
        .data = dataB,
        .dtype = DType::FLOAT32,
        .ndim = 2,
        .shape = {2, 2},
        .strides = {2, 1}};

    // AT * B
    //
    // [1 4]   [7  8]   [43 48]
    // [2 5] * [9 10] = [59 66]
    // [3 6]             [75 84]

    TensorView C = matmul(AT, B);

    const float expected[] = {
        43, 48,
        59, 66,
        75, 84};

    assert(C.dtype == DType::FLOAT32);
    assert(C.ndim == 2);
    assert(C.shape == std::vector<int>({3, 2}));

    const float *output = static_cast<const float *>(C.data);

    bool passed = true;

    for (int i = 0; i < 6; i++)
    {
        if (std::abs(output[i] - expected[i]) > 1e-5f)
        {
            passed = false;
            std::cout << "Mismatch at index " << i
                      << ": expected " << expected[i]
                      << ", got " << output[i] << "\n";
        }
    }

    std::cout << (passed ? "PASSED" : "FAILED") << "\n";

    delete[] static_cast<float *>(C.data);
}



// ---- helpers ---------------------------------------------------------------

static bool near(float a, float b, float eps = 1e-5f) {
    return std::fabs(a - b) <= eps;
}

static TensorView makeView(void* data, DType dt, int M, int N, int s0, int s1) {
    TensorView v;
    v.data = data;
    v.dtype = dt;
    v.ndim = 2;
    v.shape = {M, N};
    v.strides = {s0, s1};
    return v;
}

// Print the raw buffer (flat).
static void printFlat(const char* label, const float* p, int n) {
    std::cout << "  " << label << " (flat): [";
    for (int i = 0; i < n; ++i) std::cout << p[i] << (i + 1 < n ? ", " : "");
    std::cout << "]\n";
}

// Print a FLOAT32 view logically (honors strides), so transposes show up right.
static void printView(const char* label, const TensorView& v) {
    const float* p = static_cast<const float*>(v.data);
    std::cout << "  " << label << " shape=(" << v.shape[0] << "," << v.shape[1]
              << ") strides=(" << v.strides[0] << "," << v.strides[1] << ")\n";
    for (int m = 0; m < v.shape[0]; ++m) {
        std::cout << "    [ ";
        for (int n = 0; n < v.shape[1]; ++n) {
            std::cout << std::setw(6) << p[m * v.strides[0] + n * v.strides[1]] << " ";
        }
        std::cout << "]\n";
    }
}

static void expectResult(const TensorView& r, const std::vector<float>& expected,
                         int M, int N, const char* name) {
    assert(r.dtype == DType::FLOAT32);
    assert(r.ndim == 2);
    assert(r.shape[0] == M && r.shape[1] == N);
    const float* p = static_cast<const float*>(r.data);

    printView("result  ", r);

    for (int i = 0; i < M * N; ++i) {
        if (!near(p[i], expected[i])) {
            std::cout << "[FAIL] " << name << ": idx " << i << " got " << p[i]
                      << " expected " << expected[i] << "\n";
            assert(false);
        }
    }
    std::cout << "[PASS] " << name << "\n\n";
}

// ---- tests -----------------------------------------------------------------

void test_matscl_ops_contiguous() {
    std::cout << "=== test_matscl_ops_contiguous ===\n";
    float buf[6] = {1, 2, 3, 4, 5, 6};
    TensorView A = makeView(buf, DType::FLOAT32, 2, 3, 3, 1);
    printView("input   ", A);

    {
        std::cout << "-- ADD 10\n";
        TensorView r = matscl(A, 10.f, false, Matsclop::ADD);
        expectResult(r, {11, 12, 13, 14, 15, 16}, 2, 3, "ADD contiguous");
        delete[] static_cast<float*>(r.data);
    }
    {
        std::cout << "-- SUB 1\n";
        TensorView r = matscl(A, 1.f, false, Matsclop::SUB);
        expectResult(r, {0, 1, 2, 3, 4, 5}, 2, 3, "SUB contiguous");
        delete[] static_cast<float*>(r.data);
    }
    {
        std::cout << "-- MUL 2\n";
        TensorView r = matscl(A, 2.f, false, Matsclop::MUL);
        expectResult(r, {2, 4, 6, 8, 10, 12}, 2, 3, "MUL contiguous");
        delete[] static_cast<float*>(r.data);
    }
    {
        std::cout << "-- DIV 2\n";
        TensorView r = matscl(A, 2.f, false, Matsclop::DIV);
        expectResult(r, {0.5f, 1, 1.5f, 2, 2.5f, 3}, 2, 3, "DIV contiguous");
        delete[] static_cast<float*>(r.data);
    }

    for (int i = 0; i < 6; ++i) assert(near(buf[i], float(i + 1)));
    std::cout << "[PASS] input unchanged after out-of-place ops\n\n";
}

// Base buffer is 2x3 row-major, transposed view is 3x2 with strides {1, 3}.
void test_matscl_transposed_stride() {
    std::cout << "=== test_matscl_transposed_stride ===\n";
    float buf[6] = {1, 2, 3, 4, 5, 6};
    printFlat("buffer", buf, 6);

    TensorView At = makeView(buf, DType::FLOAT32, 3, 2, 1, 3);
    printView("input (transposed view)", At);

    std::cout << "-- ADD 10\n";
    TensorView r = matscl(At, 10.f, false, Matsclop::ADD);

    expectResult(r, {11, 14,
                     12, 15,
                     13, 16}, 3, 2, "ADD transposed (out-of-place)");

    assert(r.strides[0] == 2 && r.strides[1] == 1);
    std::cout << "[PASS] result is contiguous (strides 2,1)\n";

    for (int i = 0; i < 6; ++i) assert(near(buf[i], float(i + 1)));
    std::cout << "[PASS] input buffer untouched\n\n";

    delete[] static_cast<float*>(r.data);
}

void test_matscl_transposed_inplace() {
    std::cout << "=== test_matscl_transposed_inplace ===\n";
    float buf[6] = {1, 2, 3, 4, 5, 6};
    TensorView At = makeView(buf, DType::FLOAT32, 3, 2, 1, 3);
    printFlat("buffer before", buf, 6);
    printView("input (transposed view)", At);

    std::cout << "-- MUL 2 (in-place)\n";
    TensorView r = matscl(At, 2.f, true, Matsclop::MUL);

    printFlat("buffer after ", buf, 6);
    printView("result  ", r);

    assert(r.data == buf);
    assert(r.strides[0] == 1 && r.strides[1] == 3);
    float expected[6] = {2, 4, 6, 8, 10, 12};
    for (int i = 0; i < 6; ++i) assert(near(buf[i], expected[i]));
    std::cout << "[PASS] MUL transposed (in-place)\n\n";
}

void test_matscl_int32_input() {
    std::cout << "=== test_matscl_int32_input ===\n";
    int32_t buf[4] = {1, 2, 3, 4};
    TensorView A = makeView(buf, DType::INT32, 2, 2, 2, 1);
    std::cout << "  input int32 buffer: [1, 2, 3, 4]\n";

    std::cout << "-- ADD 0.5\n";
    TensorView r = matscl(A, 0.5f, false, Matsclop::ADD);
    expectResult(r, {1.5f, 2.5f, 3.5f, 4.5f}, 2, 2, "ADD int32 -> float32");
    delete[] static_cast<float*>(r.data);
}

void test_matscl_sliced_stride() {
    std::cout << "=== test_matscl_sliced_stride ===\n";
    float buf[6] = {1, 2, 3, 4, 5, 6};
    printFlat("buffer", buf, 6);

    TensorView A = makeView(buf + 1, DType::FLOAT32, 2, 2, 3, 1);
    printView("input (sliced view, cols 1..2)", A);

    std::cout << "-- ADD 1\n";
    TensorView r = matscl(A, 1.f, false, Matsclop::ADD);
    expectResult(r, {3, 4, 6, 7}, 2, 2, "ADD sliced view");
    delete[] static_cast<float*>(r.data);
}

void testAllMatOps() {
    test_matscl_ops_contiguous();
    test_matscl_transposed_stride();
    test_matscl_transposed_inplace();
    test_matscl_int32_input();
    test_matscl_sliced_stride();
    std::cout << "All matscl tests passed.\n";
}