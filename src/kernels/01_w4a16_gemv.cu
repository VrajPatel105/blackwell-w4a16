#include "kernels.cuh"
#include "utils.cuh"
#include <cuda_fp16.h>

namespace {
    
__global__ void w4a16_gemv_kernel(const uint8_t* W, const half* A, half* C, const half* scale, int M, int N, int K){

}

} // namespace


void w4a16_gemv(const uint8_t* W, const half* A, half* C, const half* scale, int M, int N, int K, cudaStream_t stream){
    
    dim3 grid(num_heads); // just a place holder for now
    dim3 block(NUM_THREADS);
    w4a16_gemv_kernel<<<grid, block, 0>>>(W, A, C, scale, M, N, K);

}