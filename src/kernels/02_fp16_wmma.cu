#include "gemm_kernels.cuh"
#include "utils.cuh"
#include <mma.h>
#include <cstdio>
#include <cstdlib>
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

// for C loop
constexpr int C_PASSES = (BLOCK_M * BLOCK_N) / NUM_THREADS;
constexpr int ROWS_PER_PASS = NUM_THREADS / BLOCK_M;

// constants for wmma
constexpr int WARPS_PER_ROW = BLOCK_N / WARP_TILE_SIZE;
constexpr int MMA_PER_ROW = WARP_TILE_SIZE / MMA_TILE_SIZE;
constexpr int SMEM_B_STRIDE = BLOCK_N + 8;   // 8 unused halves per row, so rows start on different banks 

static_assert((BLOCK_M * THREAD_PER_ROW_A) % NUM_THREADS == 0, "A tile must split evenly across threads");
static_assert((BLOCK_K * THREAD_PER_ROW_B) % NUM_THREADS == 0, "B tile must split evenly across threads");
static_assert(BLOCK_M % WARP_TILE_SIZE == 0, "BLOCK_M tile must be a multiple of warp tile");
static_assert(BLOCK_N % WARP_TILE_SIZE == 0, "BLOCK_N tile must be a multiple of warp tile");
static_assert(WARP_TILE_SIZE % 16 == 0, "Warp tile must be a multiple of 16 for our tensor cores to work!");
static_assert(BLOCK_K == MMA_TILE_SIZE, "BLOCK_K should be divisible with mma tile size");
static_assert(NUM_THREADS < 1024, "number of threads must be less than the limit! 1024");
static_assert(BLOCK_K == MMA_TILE_SIZE, "BLOCK_K must equal the mma tile size: compute does one mma step along K per phase");
static_assert(NUM_THREADS <= 1024, "a block can have at most 1024 threads");
static_assert((BLOCK_M * BLOCK_N) % NUM_THREADS == 0, "C tile must split evenly across threads");

__global__ void fp16_wmma_kernel(size_t M, size_t N, size_t  K, const half* __restrict__ A, const half* __restrict__ B, half* __restrict__ C){
    
    const int bx = blockIdx.x;
    const int by = blockIdx.y;
    const int tx = threadIdx.x;
    int warp_id = tx / NUM_THREADS_PER_WARP;
    int warp_tile_col = WARP_TILE_SIZE * (warp_id % WARPS_PER_ROW);
    int warp_tile_row = WARP_TILE_SIZE * (warp_id / WARPS_PER_ROW);


    __shared__ __align__(16) half shared_mem_A[BLOCK_M][BLOCK_K];
    __shared__ __align__(16) half shared_mem_B[BLOCK_K][SMEM_B_STRIDE];
    __shared__ __align__(16) float shared_mem_C[BLOCK_M][BLOCK_N];
    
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
            wmma::load_matrix_sync(b_frag[i], &shared_mem_B[0][warp_tile_col + i * MMA_TILE_SIZE], SMEM_B_STRIDE);
        }

        // multiply every A piece with every B piece and add into it's total
        for(int i = 0; i < MMA_PER_ROW; i++){
            for(int j = 0; j < MMA_PER_ROW; j++){
                wmma::mma_sync(acc[i][j], a_frag[i], b_frag[j], acc[i][j]);
            }
        }

        __syncthreads();
        
    } // phase loop

    // acc is finished: put this warp's 4 tiles into shared memory
    for(int i = 0; i < MMA_PER_ROW; i++){
        for(int j = 0; j < MMA_PER_ROW; j++){
            wmma::store_matrix_sync(&shared_mem_C[warp_tile_row + i * MMA_TILE_SIZE][warp_tile_col + j * MMA_TILE_SIZE],
                                    acc[i][j], BLOCK_N, wmma::mem_row_major);
        }
    }

    __syncthreads(); 

    // now finally write the shared_mem_C to C , smem_c shape is 64x64
    for(int pass = 0; pass < C_PASSES; pass++){
        
        const int row = pass * ROWS_PER_PASS + (tx / BLOCK_N);
        const int col = tx % BLOCK_N;
        size_t global_row = by * BLOCK_M + row;
        size_t global_col = bx * BLOCK_N + col;
        
        if(global_row < M && global_col < N){
            C[global_row * N + global_col] = __float2half(shared_mem_C[row][col]);
        }

    }
    

} // kernel


} // namespace



void fp16_wmma(const half* A, const half* B, half* C, int M, int N, int K, cudaStream_t stream) {

    if(M % MMA_TILE_SIZE != 0 || N % MMA_TILE_SIZE != 0 || K % MMA_TILE_SIZE != 0){
        fprintf(stderr, "fp16_wmma: M, N and K must be multiples of %d (got M=%d N=%d K=%d)\n", MMA_TILE_SIZE, M, N, K);
        exit(EXIT_FAILURE);
    }
    const dim3 block(NUM_THREADS);
    const dim3 grid(ceil_div(N, BLOCK_N), ceil_div(M, BLOCK_M));
    fp16_wmma_kernel<<<grid, block, 0, stream>>>(M, N, K, A, B, C);
    CUDA_CHECK(cudaGetLastError());
    
}

// output 
// (venv) vraj@Vraj:/mnt/c/dev/projects/blackwell-w4a16$ ./build/gemm_fp16 2 --case 64x64x64
// ./build/gemm_fp16 2
// ./build/gemm_fp16 2 --decode
// 64x64x64           02_fp16_wmma    PASS   max_err=0.00348663  nan=0
// 64x64x16           02_fp16_wmma    PASS   max_err=0.00140142  nan=0
// 1024x1024x1024     02_fp16_wmma    PASS   max_err=0.0156784  nan=0
// 1008x784x528       02_fp16_wmma    PASS   max_err=0.0142097  nan=0
// 2048x2048x2048     02_fp16_wmma    PASS   max_err=0.0310669  nan=0
// 4096x4096x4096     02_fp16_wmma    PASS   max_err=0.0318985  nan=0
// 16x4096x4096       02_fp16_wmma    PASS   max_err=0.0311584  nan=0
// 128x4096x4096      02_fp16_wmma    PASS   max_err=0.0316391  nan=0
// 16x1024x4096       02_fp16_wmma    PASS   max_err=0.0309296  nan=0
// 128x1024x4096      02_fp16_wmma    PASS   max_err=0.0315704  nan=0
// 16x14336x4096      02_fp16_wmma    PASS   max_err=0.0314178  nan=0
// 128x14336x4096     02_fp16_wmma    PASS   max_err=0.031662  nan=0
// 16x4096x14336      02_fp16_wmma    PASS   max_err=0.0640869  nan=0
// 128x4096x14336     02_fp16_wmma    PASS   max_err=0.0650177  nan=0

// bench output 
// v) vraj@Vraj:/mnt/c/dev/projects/blackwell-w4a16$ ./build/gemm_fp16 2 --bench
// ./build/gemm_fp16 2 --bench --decode
// MxNxK              kernel          check    max_err         ms   TFLOP/s   % peak  cuBLAS TF   % cuBLAS
// 64x64x16           02_fp16_wmma    PASS    1.40e-03     0.0045      0.03      0.0       0.03      100.0
// 1024x1024x1024     02_fp16_wmma    PASS    1.57e-02     0.0968     22.19     25.6      58.20       38.1
// 1008x784x528       02_fp16_wmma    PASS    1.42e-02     0.0329     25.34     29.2      48.93       51.8
// 2048x2048x2048     02_fp16_wmma    PASS    3.11e-02     0.4731     36.31     41.8      71.14       51.0
// 4096x4096x4096     02_fp16_wmma    PASS    3.19e-02     3.1994     42.96     49.5      76.59       56.1
// MxNxK              kernel          check    max_err         ms   TFLOP/s   % peak  cuBLAS TF   % cuBLAS
// 16x4096x4096       02_fp16_wmma    PASS    3.12e-02     0.1719      3.12      3.6       9.59       32.6
// 128x4096x4096      02_fp16_wmma    PASS    3.16e-02     0.1810     23.73     27.3      60.92       39.0
// 16x1024x4096       02_fp16_wmma    PASS    3.09e-02     0.1522      0.88      1.0       7.88       11.2
// 128x1024x4096      02_fp16_wmma    PASS    3.16e-02     0.1604      6.69      7.7      39.38       17.0
// 16x14336x4096      02_fp16_wmma    PASS    3.14e-02     0.2401      7.83      9.0      12.67       61.7
// 128x14336x4096     02_fp16_wmma    PASS    3.17e-02     0.4592     32.74     37.7      67.33       48.6
// 16x4096x14336      02_fp16_wmma    PASS    6.41e-02     0.5775      3.25      3.7      10.28       31.6
// 128x4096x14336     02_fp16_wmma    PASS    6.50e-02     0.5905     25.46     29.3      67.56       37.7


// found out via ncu that the B smem was going into the same bank. so i optimized that.
// shared load bank conflict went from 19.4 to 5.9 
// for resutls, see the ncu-results/02-results/
//output
// MxNxK              kernel          check    max_err         ms   TFLOP/s   % peak  cuBLAS TF   % cuBLAS
// 64x64x16           02_fp16_wmma    PASS    1.40e-03     0.0048      0.03      0.0       0.03       98.0
// 1024x1024x1024     02_fp16_wmma    PASS    1.57e-02     0.0868     24.73     28.5      58.25       42.4
// 1008x784x528       02_fp16_wmma    PASS    1.42e-02     0.0308     27.08     31.2      48.84       55.5
// 2048x2048x2048     02_fp16_wmma    PASS    3.11e-02     0.3857     44.54     51.3      70.43       63.2
// 4096x4096x4096     02_fp16_wmma    PASS    3.19e-02     2.6595     51.68     59.5      75.46       68.5