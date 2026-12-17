#pragma once
#include <cstdint>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

// Everything a kernel can be given, on the device. fp16 kernels read K and V,
// paged kernels read the pools, block table and scales. Unused pointers are null.
struct KernelInputs {
    const half*   q = nullptr;
    const half*   K = nullptr;
    const half*   V = nullptr;
    const int8_t* K_pool = nullptr;
    const int8_t* V_pool = nullptr;
    int*          block_table = nullptr;
    float*        k_scale = nullptr;
    float*        v_scale = nullptr;
    half*         o = nullptr;
    int           num_heads = 0;
    int           seq_len = 0;
};

using kernelFn = void (*)(const KernelInputs& in, cudaStream_t s);

void decode_01_single_block_fp16 (const half*, const half*, const half*, half*,  int, int, cudaStream_t);

inline void run_01(const KernelInputs& in, cudaStream_t s) {
    decode_01_single_block_fp16(in.q, in.K, in.V, in.o, in.num_heads, in.seq_len, s);
}


// paged = true: the kernel runs on fixtures_int8/ instead of fixtures/
struct KernelEntry { int id; const char* name; kernelFn fn; bool paged; };

inline const KernelEntry KERNELS[] = {
  {1, "01_single_block_fp16", run_01, false}
};
inline constexpr int NUM_KERNELS = sizeof(KERNELS) / sizeof(KERNELS[0]);