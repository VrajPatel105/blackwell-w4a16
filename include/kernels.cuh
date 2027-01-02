#pragma once
#include <cstddef>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include "w4a16_config.cuh"

struct KernelInputs {
    const uint8_t*   W = nullptr;
    const half*   A = nullptr;
    half*         C = nullptr;
    const half*   scale = nullptr;
    float*        workspace = nullptr;   // scratch for cross-block partial sums, owned by the harness
    int           M = 0;
    int           N = 0;
    int           K = 0;
};

using kernelFn    = void (*)(const KernelInputs& in, cudaStream_t s);
using workspaceFn = size_t (*)(int M, int K, int N);   // bytes of scratch a kernel needs, 0 or nullptr = none

void w4a16_gemv (  const uint8_t*, const half*, half* , const half*, float* workspace, int, int, int, cudaStream_t);
void w4a16_mma(const uint8_t*, const half*, half*, const half*, float* workspace, int, int, int, cudaStream_t);

// for kernel 5 split K 
// how many blocks we want in flight (60 SMs on the RTX 5080 Laptop); tune this
inline constexpr int W4A16_MMA_TARGET_BLOCKS = 240;
inline constexpr int W4A16_MMA_MAX_SPLITS    = 16;

// phases (16 k each) per chunk, rounded up to even because one W load covers 2 phases
inline int w4a16_mma_phases_per_split(int M, int N, int K) {
    const int tiles  = ((M + 63) / 64) * ((N + 63) / 64);
    int splits = (W4A16_MMA_TARGET_BLOCKS + tiles - 1) / tiles;
    if (splits > W4A16_MMA_MAX_SPLITS) splits = W4A16_MMA_MAX_SPLITS;
    const int phases = (K + 15) / 16;
    const int per    = (phases + splits - 1) / splits;
    return per + (per % 2);
}

inline int w4a16_mma_splits(int M, int N, int K) {
    const int per = w4a16_mma_phases_per_split(M, N, K);
    return ((K + 15) / 16 + per - 1) / per;
}

// same argument order as workspaceFn: (M, K, N)
inline size_t w4a16_mma_workspace_bytes(int M, int K, int N) {
    return size_t(w4a16_mma_splits(M, N, K)) * M * N * sizeof(float);
}

inline void run_01(const KernelInputs& in, cudaStream_t s) {
    w4a16_gemv(in.W, in.A, in.C, in.scale, in.workspace, in.M, in.N, in.K, s);
}

inline void run_05(const KernelInputs& in, cudaStream_t s) {
    w4a16_mma(in.W, in.A, in.C, in.scale, in.workspace, in.M, in.N, in.K, s);
}

struct KernelEntry { int id; const char* name; kernelFn fn; workspaceFn workspace_bytes; };

inline const KernelEntry KERNELS[] = {
  {1, "01_w4a16_gemv", run_01, w4a16_gemv_workspace_bytes},
  {5, "05_w4a16_mma",  run_05, w4a16_mma_workspace_bytes}
};

inline constexpr int NUM_KERNELS = sizeof(KERNELS) / sizeof(KERNELS[0]);
