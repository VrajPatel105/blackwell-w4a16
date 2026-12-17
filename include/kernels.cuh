#pragma once
#include <cstdint>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

struct KernelInputs {
    const uint8_t*   W = nullptr;
    const half*   A = nullptr;
    half*         C = nullptr;
    const half*   scale = nullptr;
    int           M = 0;
    int           N = 0;
    int           K = 0;
};

using kernelFn = void (*)(const KernelInputs& in, cudaStream_t s);

void w4a16_gemv (  const uint8_t*, const half*, half* , const half*, int, int, int, cudaStream_t);

inline void run_01(const KernelInputs& in, cudaStream_t s) {
    w4a16_gemv(in.W, in.A, in.C, in.scale, in.M, in.N, in.K, s);
}

struct KernelEntry { int id; const char* name; kernelFn fn; };

inline const KernelEntry KERNELS[] = {
  {1, "01_w4a16_gemv", run_01}
};
inline constexpr int NUM_KERNELS = sizeof(KERNELS) / sizeof(KERNELS[0]);