/*
C[M, N] = A[M, K] . dequant(W[K, N])   on tensor cores
*/

#include "kernels.cuh"
#include "utils.cuh"
#include "w4a16_config.cuh"
#include <cuda_fp16.h>

namespace {

__global__ void w4a16_mma_kernel(const uint8_t* W, const half* A, half* C, const half* scale, int M, int N, int K){

}

} // namespace

void w4a16_mma(const uint8_t* W, const half* A, half* C, const half* scale, int M, int N, int K, cudaStream_t stream){

    const dim3 grid(1); // TODO
    const dim3 block(1); // TODO

    w4a16_mma_kernel<<<grid, block, 0, stream>>>(W, A, C, scale, M, N, K);
    CUDA_CHECK(cudaGetLastError());
}