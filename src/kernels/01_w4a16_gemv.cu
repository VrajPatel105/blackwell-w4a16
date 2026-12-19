/*
we are doing this : C[M, N] = A[M, K]  .  dequant(W[K, N])

Please see the file/01_descision.md for why i chose this many blocks

*/

#include "kernels.cuh"
#include "utils.cuh"
#include "w4a16_config.cuh"
#include <cuda_fp16.h>

namespace {

__global__ void w4a16_gemv_kernel(const uint8_t* W, const half* A, half* C, const half* scale, int M, int N, int K){

    // for this kernel, M is 1 therefore: A = [1, K], output is C : [1, N]
    // the tile here is k_tile x 128 
    




}

} // namespace


void w4a16_gemv(const uint8_t* W, const half* A, half* C, const half* scale, float* workspace, int M, int N, int K, cudaStream_t stream){
    
    dim3 grid(); // just a place holder for now
    dim3 block(THREADS);
    w4a16_gemv_kernel<<<grid, block, 0>>>(W, A, C, scale, M, N, K);
    cudaGetLastError();

}