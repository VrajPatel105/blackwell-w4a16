#include "gemm_kernels.cuh"
#include "utils.cuh"
#include <mma.h>
using namespace nvcuda;

// C[M,N] = A[M,K] . B[K,N], FP16 row-major, FP32 accumulation.

namespace{

constexpr int BLOCK_M = 64;
constexpr int BLOCK_N = 64;
constexpr int BLOCK_K = 16;
constexpr int NUM_THREADS_PER_WARP = 32;
constexpr int WARP_TILE_SIZE = 32; // will need this to be a multiple of 16 for tensor cores to work.
constexpr int NUM_THREADS = ( (BLOCK_M / WARP_TILE_SIZE) * (BLOCK_N / WARP_TILE_SIZE) ) * NUM_THREADS_PER_WARP; // ((64/32) * (64/32)) * 32 = (2+2) * 32 = 4 * 32 = 128 threads.
constexpr int NUM_ELE_PER_FLOAT4 = 8; // float4 reads 16 bytes and we have fp16 so 8 elements
constexpr int MMA_TILE_SIZE = 16;

// this below vars are on tile level
// below, 8 is just the num of elements a float4 can read for fp16 dtype
constexpr int THREAD_PER_ROW_A = BLOCK_K / NUM_ELE_PER_FLOAT4; // this means how many threads do we have per row .. A shared tile is 64 x 16 and we are using float4, so one thread will read 16 bytes of fp16 which is 8 nums. and since it's 16 BLOCK_K, we will need 2 tthread per row 
constexpr int THREAD_PER_ROW_B = BLOCK_N / NUM_ELE_PER_FLOAT4; // B size is 16 x 64

constexpr int A_VEC_PASSES = (BLOCK_M * THREAD_PER_ROW_A) / NUM_THREADS;
constexpr int B_VEC_PASSES = (BLOCK_K * THREAD_PER_ROW_B) / NUM_THREADS;

// constants for wmma
constexpr int WARPS_PER_ROW = BLOCK_N / WARP_TILE_SIZE;
constexpr int MMA_PER_ROW = WARP_TILE_SIZE / MMA_TILE_SIZE;


static_assert((BLOCK_M * THREAD_PER_ROW_A) % NUM_THREADS == 0, "A tile must split evenly across threads");
static_assert((BLOCK_K * THREAD_PER_ROW_B) % NUM_THREADS == 0, "B tile must split evenly across threads");
static_assert(BLOCK_M % WARP_TILE_SIZE == 0, "BLOCK_M tile must be a multiple of warp tile");
static_assert(BLOCK_N % WARP_TILE_SIZE == 0, "BLOCK_N tile must be a multiple of warp tile");
static_assert(WARP_TILE_SIZE % 16 == 0, "Warp tile must be a multiple of 16 for our tensor cores to work!");
static_assert(BLOCK_K == MMA_TILE_SIZE, "BLOCK_K should be divisible with mma tile size");
static_assert(NUM_THREADS < 1024, "number of threads must be less than the limit! 1024")

__global__ void fp16_wmma_kernel(size_t M, size_t N, size_t  K, const half* __restrict__ A, const half* __restrict__ B, half* __restrict__ C){
    
    const int bx = blockIdx.x;
    const int by = blockIdx.y;
    const int tx = threadIdx.x;
    int warp_id = tx / NUM_THREADS_PER_WARP;
    int warp_tile_col = WARP_TILE_SIZE * (warp_id % WARPS_PER_ROW);
    int warp_tile_row = WARP_TILE_SIZE * (warp_id / WARPS_PER_ROW);


    __shared__ __align__(16) half shared_mem_A[BLOCK_M][BLOCK_K];
    __shared__ __align__(16) half shared_mem_B[BLOCK_K][BLOCK_N];
    
    wmma::fragment<wmma::accumulator, MMA_TILE_SIZE, MMA_TILE_SIZE, MMA_TILE_SIZE, float> acc [MMA_PER_ROW][MMA_PER_ROW];
    // fill the acc array with 0
    for(int i = 0; i < MMA_PER_ROW; i++){
        for(int j = 0; j < MMA_PER_ROW; j++){
            wmma::fill_fragment(acc[i][j], 0.0f);
        }
    }

    for(int ph = 0; ph < ceil_div(K, BLOCK_K); ph++){

        for(int pass = 0; pass < A_VEC_PASSES; pass++){
            
            const int A_view_ty = pass * (NUM_THREADS / THREAD_PER_ROW_A) +  (tx / THREAD_PER_ROW_A);
            const int A_view_tx = tx % THREAD_PER_ROW_A;

            size_t A_global_row = by * BLOCK_M + A_view_ty;
            size_t A_global_col = ph * BLOCK_K + A_view_tx * NUM_ELE_PER_FLOAT4;

            float4 a_vec = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            
            if((A_global_row < M) && (A_global_col < K)){
                a_vec = *reinterpret_cast<const float4*>(&A[A_global_row * K + A_global_col]);
            }

            *reinterpret_cast<float4*>(&shared_mem_A[A_view_ty][A_view_tx * NUM_ELE_PER_FLOAT4]) = a_vec;

        } // A pass loop

        for(int pass = 0; pass < B_VEC_PASSES; pass++){

            const int B_view_ty = pass * (NUM_THREADS / THREAD_PER_ROW_B) + (tx / THREAD_PER_ROW_B);
            const int B_view_tx = tx % THREAD_PER_ROW_B;

            size_t B_global_row = ph * BLOCK_K + B_view_ty;
            size_t B_global_col = bx * BLOCK_N + B_view_tx * NUM_ELE_PER_FLOAT4;

            float4 b_vec = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

            if((B_global_row < K) && (B_global_col < N)){
                b_vec = *reinterpret_cast<const float4*>(&B[B_global_row * N + B_global_col]);
            }

            *reinterpret_cast<float4*>(&shared_mem_B[B_view_ty][B_view_tx * NUM_ELE_PER_FLOAT4]) = b_vec;
        } // B pass loop

        __syncthreads();

        // now the compute loop

        // for reference, if we take BLOCK_M = BLOCK_N = 64, BLOCK_K = 16 and WARP_TILE_SIZE = 32, 
        // smem_A is 64x16 and smem_B is 16x64
        // we can finally now use wmma where one warp will take over the C TILE (WARP_TILE_SIZE x WARP_TILE_SIZE) = 32x32

        // copy this warp's 2 A pieces : shared mem -> registers
        wmma::fragment<wmma::matrix_a, MMA_TILE_SIZE, MMA_TILE_SIZE, MMA_TILE_SIZE, half, wmma::row_major> a_frag[MMA_PER_ROW];

        for(int i = 0; i < MMA_PER_ROW; i++){
            wmma::load_matrix_sync(a_frag[i], &shared_mem_A[warp_tile_row + i * MMA_TILE_SIZE][0], BLOCK_K);
        }

        // copy this warp's 2 B pieces : shared mem -> registers
        wmma::fragment<wmma::matrix_b, MMA_TILE_SIZE, MMA_TILE_SIZE, MMA_TILE_SIZE, half, wmma::row_major> b_frag[MMA_PER_ROW];

        for(int i = 0; i < MMA_PER_ROW; i++){
            wmma::load_matrix_sync(b_frag[i], &shared_mem_B[0][warp_tile_col + i * MMA_TILE_SIZE], BLOCK_N);
        }

        // multiply every A piece with every B piece and add into it's total
        for(int i = 0; i < MMA_PER_ROW; i++){
            for(int j = 0; j < MMA_PER_ROW; j++){
                wmma::mma_sync(acc[i][j], a_frag[i], b_frag[j], acc[i][j]);
            }
        }

        __syncthreads();

    } // phase loop

} // kernel


} // namespace



void fp16_wmma(const half* A, const half* B, half* C, int M, int N, int K, cudaStream_t stream) {

    const dim3 block(NUM_THREADS);
    const dim3 grid(ceil_div(N, BLOCK_N), ceil_div(M, BLOCK_M));
    fp16_wmma_kernel<<<grid, block, 0, stream>>>(M, N, K, A, B, C);
    CUDA_CHECK(cudaGetLastError());
    
}