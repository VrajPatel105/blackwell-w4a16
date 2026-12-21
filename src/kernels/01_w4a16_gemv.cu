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

__global__ void w4a16_gemv_partial_kernel(const uint8_t* W, const half* A, half* C, const half* scale, float* workspace, int M, int N, int K){

    // for this kernel, M is 1 therefore: A = [1, K], output is C : [1, N]
    // the tile here is k_tile x 128 
    // K_TILE = 128, N_TILE = 128, M = 1, K = 4096, N = 4096

    extern __shared__ float smem_accu[];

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
    int bytes_per_band = N * piece_bytes;

    float accu = 0.0f;

    for(size_t band = 0; band < COARSEN; band++){

        // first step is to dequant(W).

        size_t start_index = base_byte_offset + band * bytes_per_band;

        uint4 values = *reinterpret_cast<const uint4*>( W + start_index ); // this will lload the 16 byte piece into 4 regs inside values

        // now we have those 4 words in values. this is 32 codes.
        size_t A_index = (global_band_start_index + band) * CODES_PER_PIECE;

        // now we unpack

        const uint32_t words[4] = {values.x, values.y, values.z, values.w};

        // load this piece's 32 halves of A: 4 loads of 16 B each
        const uint4* A4 = reinterpret_cast<const uint4*>( A + A_index );
        uint32_t a_words[16];
        #pragma unroll
        for (int c = 0; c < 4; c++) {
            uint4 t = A4[c];
            a_words[4*c + 0] = t.x;  a_words[4*c + 1] = t.y;
            a_words[4*c + 2] = t.z;  a_words[4*c + 3] = t.w;
        }

        #pragma unroll
        for (int w = 0; w < 4; w++) {
            #pragma unroll
            for (int p = 0; p < 4; p++) {

                uint32_t m = (words[w] >> (4 * p)) & 0x000F000F;
                int lo = int(m & 0xFFFF) - 8; // slot p
                int hi = int(m >> 16) - 8; // slot p + 4

                uint32_t a2   = a_words[4*w + p]; // two halves: A[k] and A[k+1]
                float    a_lo = __half2float(__ushort_as_half(a2 & 0xFFFF)); // A[k]
                float    a_hi = __half2float(__ushort_as_half(a2 >> 16)); // A[k+1]
                accu += float(lo) * a_lo + float(hi) * a_hi;
            }
        }
    }

    int scale_index = (global_band_start_index/4) * N + tx_col;

    accu = accu * __half2float(scale[scale_index]);

    // now write the accu to smem.. this accu is one register per thread. and we want one accu as a local max sum for that col.
    int flag = tx / N_TILE; // this tells if we are on the upper or lower half of thread. splitting thread from 0 .. 127 and from 128 to 255.
    int smem_index = flag * N_TILE + (tx % N_TILE);

    smem_accu[smem_index] = accu;

    __syncthreads();
    
    // now add the thread's accu and it's partner's thread accu from the smem and write it to hbm. since only 128 threads are required, we have this if condition.
    if(tx < N_TILE){
        size_t workspace_index = bx * N_TILE + tx;
        workspace[workspace_index] = smem_accu[tx] + smem_accu[tx + N_TILE];

    }

}

__global__ void w4a16_gemv_reduce_kernel(half* C, float* workspace, int M, int N, int K){

    // C is [1, 4096] and workspace is [32, 4096].
    // update : after ncu, it turns out that this kernel is taking 5us which is way more comparatively cuz this is only moving about 512 kib at 100gb/s .. 
    // and the loop is what made it slow, so i will instead load all of the mem in smem then do the add.

    extern __shared__ float smem[];

    const int bx = blockIdx.x;
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    int col = bx * REDUCE_COLS + tx;
    int num_slices = K / K_TILE; // how many rows.
    const int COARSEN_REDUCE = ceil_div(num_slices, REDUCE_ROWS);

    float accu = 0.0f;
    for(size_t i = 0; i < COARSEN_REDUCE; i++){

        int row = ty * COARSEN_REDUCE + i;
        if(row < num_slices){
            accu += workspace[row * N + col];
        }

    }

    // write the accu's total to smem

    int smem_index = ty * REDUCE_COLS + tx;
    smem[smem_index] = accu;

    __syncthreads();

    // finally now take all the values from smem and convert them and write it back to C
    // here if we have slices 32, then smem is 8 x 32.

    // only need 32 threads... so ty==0 will give us the threads tx = 0...31
    if(ty == 0){

        float final_accu = 0.0f;
        for(size_t row = 0; row < REDUCE_ROWS; row++){

            int index = row * REDUCE_COLS + tx;
            final_accu += smem[index];

        }
        C[col] = __float2half(final_accu);

    }

}

} // namespace


void w4a16_gemv(const uint8_t* W, const half* A, half* C, const half* scale, float* workspace, int M, int N, int K, cudaStream_t stream){
    
    const int PARTIAL_KERNEL_BLOCKS = ceil_div((N * K), (K_TILE * N_TILE));
    const int REDUCE_KERNEL_BLOCKS = ceil_div(N, REDUCE_COLS);
    dim3 partial_kernel_grid(PARTIAL_KERNEL_BLOCKS);
    dim3 reduce_kernel_grid(REDUCE_KERNEL_BLOCKS);
    dim3 block_partial(THREADS);
    dim3 block_reduce(REDUCE_COLS, REDUCE_ROWS);
    const int shmem_bytes_partial = 2 * N_TILE * sizeof(float);
    const int shmem_bytes_reduce = REDUCE_ROWS * REDUCE_COLS * sizeof(float);
    w4a16_gemv_partial_kernel<<<partial_kernel_grid, block_partial, shmem_bytes_partial, stream>>>(W, A, C, scale, workspace, M, N, K);
    w4a16_gemv_reduce_kernel<<<reduce_kernel_grid, block_reduce, shmem_bytes_reduce, stream>>>(C, workspace, M, N, K); // passing M N K just in case
    cudaGetLastError();

}


// output : 
// this is for block size = 128 x 128
// case            kernel                  check  max_abs_err          ms       GB/s   % ceiling   cuBLAS ms   speedup
// 4096x4096_1     01_w4a16_gemv           PASS      1.56e-03     0.02397      361.6       47.20     0.05827     2.43x
// 4096x1024_1     01_w4a16_gemv           PASS      1.52e-03     0.01402      155.0       20.24     0.02330     1.66x
// 4096x14336_1    01_w4a16_gemv           PASS      1.89e-03     0.05482      553.0       72.18     0.16848     3.07x
// 14336x4096_1    01_w4a16_gemv           PASS      2.19e-03     0.05907      513.2       66.98     0.17274     2.92x


// this is for block size = 256 x 128 (didnt see much diff)
// case            kernel                  check  max_abs_err          ms       GB/s   % ceiling   cuBLAS ms   speedup
// 4096x4096_1     01_w4a16_gemv           PASS      1.56e-03     0.02416      358.7       46.80     0.05798     2.40x
// 4096x1024_1     01_w4a16_gemv           PASS      1.52e-03     0.01603      135.5       17.68     0.02333     1.46x
// 4096x14336_1    01_w4a16_gemv           PASS      1.89e-03     0.05552      546.0       71.23     0.16816     3.03x
// 14336x4096_1    01_w4a16_gemv           PASS      2.19e-03     0.05642      537.3       70.10     0.17387     3.08x