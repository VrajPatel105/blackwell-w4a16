// Registry for the plain FP16 GEMM kernels (02, 03, 04): C[M,N] = A[M,K] . B[K,N].
// All matrices are FP16 row-major, accumulation is FP32.
// Adding a kernel = one file in src/kernels + one declaration + one registry line.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

using GemmFn = void (*)(const half* A, const half* B, half* C, int M, int N, int K, cudaStream_t s);

void fp16_wmma(const half* A, const half* B, half* C, int M, int N, int K, cudaStream_t s);
void fp16_mma_sync(const half* A, const half* B, half* C, int M, int N, int K, cudaStream_t s);
void fp16_mma_pipelined(const half* A, const half* B, half* C, int M, int N, int K, cudaStream_t s);
struct GemmEntry { int id; const char* name; GemmFn fn; };

inline const GemmEntry GEMM_KERNELS[] = {
    {2, "02_fp16_wmma", fp16_wmma},
    {3, "03_fp16_mma", fp16_mma_sync},
    {4, "04_fp16_mma_pipelined", fp16_mma_pipelined},
};
inline constexpr int NUM_GEMM_KERNELS = sizeof(GEMM_KERNELS) / sizeof(GEMM_KERNELS[0]);
