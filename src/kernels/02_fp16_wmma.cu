#include "gemm_kernels.cuh"

// C[M,N] = A[M,K] . B[K,N], FP16 row-major, FP32 accumulation.

void fp16_wmma(const half* A, const half* B, half* C, int M, int N, int K, cudaStream_t s) {

}