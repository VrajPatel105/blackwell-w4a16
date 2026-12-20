// cuBLAS FP16 baseline for the bench: the same C[M,N] = A[M,K] . W[K,N], but with W stored as a plain
// FP16 matrix (2 bytes per weight instead of 0.5). Used only for timing, never for correctness, so the
// weight values do not matter. They are a small constant so the math stays in a normal range.
#pragma once
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

#define CUBLAS_BASE_CHECK(call)                                                          \
    do {                                                                                 \
        cublasStatus_t st_ = (call);                                                     \
        if (st_ != CUBLAS_STATUS_SUCCESS) {                                              \
            fprintf(stderr, "cuBLAS error %d at %s:%d\n", int(st_), __FILE__, __LINE__); \
            exit(1);                                                                     \
        }                                                                                \
    } while (0)

struct CublasBaseline {
    cublasHandle_t handle = nullptr;
    half* W = nullptr;   // [K, N] row-major FP16, fake values
    half* C = nullptr;   // [M, N] row-major FP16 output, scratch
    int   M = 0, N = 0, K = 0;

    void init(int M_, int N_, int K_) {
        M = M_; N = N_; K = K_;
        cudaMalloc(&W, size_t(K) * N * sizeof(half));
        cudaMalloc(&C, size_t(M) * N * sizeof(half));
        cudaMemset(W, 0x2E, size_t(K) * N * sizeof(half));   // 0x2E2E is about 0.09 in FP16
        cudaMemset(C, 0, size_t(M) * N * sizeof(half));
        CUBLAS_BASE_CHECK(cublasCreate(&handle));
        CUBLAS_BASE_CHECK(cublasSetStream(handle, 0));
    }

    // Row-major C[M,N] = A[M,K] . W[K,N] through column-major cuBLAS:
    // C^T[N,M] = W^T[N,K] . A^T[K,M]; a row-major [K,N] buffer read as column-major is W^T with ld = N.
    void run(const half* A) {
        const float alpha = 1.0f, beta = 0.0f;
        CUBLAS_BASE_CHECK(cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                                       N, M, K,
                                       &alpha,
                                       W, CUDA_R_16F, N,
                                       A, CUDA_R_16F, K,
                                       &beta,
                                       C, CUDA_R_16F, N,
                                       CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }

    void destroy() {
        if (handle) cublasDestroy(handle);
        if (W) cudaFree(W);
        if (C) cudaFree(C);
        handle = nullptr; W = C = nullptr;
    }
};
