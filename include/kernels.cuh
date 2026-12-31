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
void w4a16_mma(const uint8_t*, const half*, half*, const half*, int, int, int, cudaStream_t);

inline void run_01(const KernelInputs& in, cudaStream_t s) {
    w4a16_gemv(in.W, in.A, in.C, in.scale, in.workspace, in.M, in.N, in.K, s);
}

inline void run_05(const KernelInputs& in, cudaStream_t s) {
    w4a16_mma(in.W, in.A, in.C, in.scale, in.M, in.N, in.K, s);
}

struct KernelEntry { int id; const char* name; kernelFn fn; workspaceFn workspace_bytes; };

inline const KernelEntry KERNELS[] = {
  {1, "01_w4a16_gemv", run_01, w4a16_gemv_workspace_bytes},
  {5, "05_w4a16_mma",  run_05, nullptr}
};

inline constexpr int NUM_KERNELS = sizeof(KERNELS) / sizeof(KERNELS[0]);
