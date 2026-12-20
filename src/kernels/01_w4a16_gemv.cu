/*
we are doing this : C[M, N] = A[M, K]  .  dequant(W[K, N])

Please see the file/01_descision.md for why i chose this many blocks

*/

#include "kernels.cuh"
#include "utils.cuh"
#include "w4a16_config.cuh"
#include <cuda_fp16.h>

namespace {

constexpr int piece_bytes = 16;// 0 .. 31 codes bytes is 16 cuz each of them is int4 which is 0.5 x 32 = 16 bytes.

__global__ void w4a16_gemv_kernel(const uint8_t* W, const half* A, half* C, const half* scale, float* workspace, int M, int N, int K){

    // for this kernel, M is 1 therefore: A = [1, K], output is C : [1, N]
    // the tile here is k_tile x 128 
    // K_TILE = 128, N_TILE = 128, M = 1, K = 4096, N = 4096
    
    const int bx = blockIdx.x;
    const int tx = threadIdx.x;


    int blocks_per_K_slice = N / N_TILE; // 4096 / 128 = 32 blocks per first K slice.. one K slice is rows 0 ... rows 128
    int col_tile_index = bx % blocks_per_K_slice;
    int k_slice_index = bx / blocks_per_K_slice;
    int n0 = col_tile_index * N_TILE; // the first col this block owns
    int b0 = k_slice_index * PIECES_PER_TILE;// band number : the first band this block owns
    
    int tx_col = n0 + (tx % N_TILE);
    int col_band_split = tx / N_TILE; // which half of the col band does this thread own.. from 0 to 127 is upper half (0) and from 128 to 255 is lower half (1)
    int global_band_start_index = b0 + col_band_split * COARSEN;

    int base_byte_offset = global_band_start_index * (N * piece_bytes) + tx_col * piece_bytes; 

    for(size_t band = 0; band < COARSEN; band++){

        // first step is to dequant(W).

        int reg0;

        int start_index = band * (piece_bytes)

    }

    
    




}

} // namespace


void w4a16_gemv(const uint8_t* W, const half* A, half* C, const half* scale, float* workspace, int M, int N, int K, cudaStream_t stream){
    
    const int BLOCKS = ceil_div((N * K), (K_TILE * N_TILE));
    dim3 grid(BLOCKS);
    dim3 block(THREADS);
    const int shmem_bytes = 2 * N_TILE * sizeof(float);
    w4a16_gemv_kernel<<<grid, block, shmem_bytes, 0>>>(W, A, C, scale, workspace, M, N, K);
    cudaGetLastError();

}