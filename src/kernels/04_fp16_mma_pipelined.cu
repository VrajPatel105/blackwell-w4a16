#include "gemm_kernels.cuh"
#include "utils.cuh"
#include <cstdio>
#include <cstdlib>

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


constexpr int WARPS_PER_ROW = BLOCK_N / WARP_TILE_SIZE;
constexpr int SMEM_A_STRIDE = BLOCK_K + 8; // unused halves for smem A to avoid bank conflict for smemA too. 
constexpr int SMEM_B_STRIDE = BLOCK_N + 8;   // 8 unused halves per row, so rows start on different banks 

// for pipeline
constexpr int NUM_STAGES = 2;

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

// wrapper for ldmatrix
__device__ inline void ldmatrix_x4(const void* addr, uint32_t (&r)[4]) {
    uint32_t a = (uint32_t)__cvta_generic_to_shared(addr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(a));
}

// ldmatrix wrapper for smemB since we want it to be transposed
__device__ inline void ldmatrix_x4_trans(const void* addr, uint32_t (&r)[4]) {
    uint32_t a = (uint32_t)__cvta_generic_to_shared(addr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(a));
}

__device__ inline void mma_16x8x16(float (&c)[4], const uint32_t (&a)[4],
                                   uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// one 16-byte copy, global -> shared
__device__ inline void cp_async_16(void* smem_dst, const void* gmem_src, uint32_t src_bytes) {
    uint32_t dst = (uint32_t)__cvta_generic_to_shared(smem_dst);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(dst), "l"(gmem_src), "r"(src_bytes));
}

__device__ inline void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n");
}

// N = how many of the newest groups may still be in flight
template <int N>
__device__ inline void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

__device__ inline void load_slice(
    size_t M, size_t N, size_t K,
    const half* __restrict__ A, const half* __restrict__ B,
    int slice,
    half (*smem_A)[SMEM_A_STRIDE], // one A tile (one stage)
    half (*smem_B)[SMEM_B_STRIDE]) // one B tile (one stage)
{
    const int tx = threadIdx.x;
    const int bx = blockIdx.x;
    const int by = blockIdx.y;

    for(int pass = 0; pass < A_VEC_PASSES; pass++){
    
    const int A_view_ty = pass * (NUM_THREADS / THREAD_PER_ROW_A) +  (tx / THREAD_PER_ROW_A);
    const int A_view_tx = tx % THREAD_PER_ROW_A;

    size_t A_global_row = by * BLOCK_M + A_view_ty;
    size_t A_global_col = slice * BLOCK_K + A_view_tx * NUM_ELE_PER_FLOAT4;

    uint32_t src_bytes = (A_global_row < M && A_global_col < K) ? 16 : 0; 

    cp_async_16(&smem_A[A_view_ty][A_view_tx * NUM_ELE_PER_FLOAT4], &A[A_global_row * K + A_global_col], src_bytes);

} // A pass loop

for(int pass = 0; pass < B_VEC_PASSES; pass++){

    const int B_view_ty = pass * (NUM_THREADS / THREAD_PER_ROW_B) + (tx / THREAD_PER_ROW_B);
    const int B_view_tx = tx % THREAD_PER_ROW_B;

    size_t B_global_row = slice * BLOCK_K + B_view_ty;
    size_t B_global_col = bx * BLOCK_N + B_view_tx * NUM_ELE_PER_FLOAT4;

    uint32_t src_bytes = (B_global_row < K && B_global_col < N) ? 16 : 0; 
    
    cp_async_16(&smem_B[B_view_ty][B_view_tx * NUM_ELE_PER_FLOAT4], &B[B_global_row * N + B_global_col], src_bytes);


} // B pass loop
    
}

__global__ void fp16_mma_pipelined_kernel(size_t M, size_t N, size_t  K, const half* __restrict__ A, const half* __restrict__ B, half* __restrict__ C){
    
    const int bx = blockIdx.x;
    const int by = blockIdx.y;
    const int tx = threadIdx.x;
    int warp_id = tx / NUM_THREADS_PER_WARP;
    int warp_tile_col = WARP_TILE_SIZE * (warp_id % WARPS_PER_ROW);
    int warp_tile_row = WARP_TILE_SIZE * (warp_id / WARPS_PER_ROW);
    const int lane = tx % 32;  // for mma

    // add a new stage dim as well. 
    __shared__ __align__(16) half shared_mem_A[NUM_STAGES][BLOCK_M][SMEM_A_STRIDE];
    __shared__ __align__(16) half shared_mem_B[NUM_STAGES][BLOCK_K][SMEM_B_STRIDE];


    float acc[2][4][4] = {}; // for mma registers

    // load the 0th slice since this will need to be loaded prior.
    load_slice(M, N, K, A, B, 0, shared_mem_A[0], shared_mem_B[0]);
    cp_async_commit();

    for(int ph = 0; ph < ceil_div(K, BLOCK_K); ph++){

        const int current_stage = ph % 2;
        const int fill_stage = 1 - current_stage;

        // loading a and b slice.
        load_slice(M, N, K, A, B, ph + 1, shared_mem_A[fill_stage], shared_mem_B[fill_stage]);

        cp_async_commit();

        cp_async_wait<1>();

        __syncthreads();

        // now the compute loop

        // for reference, if we take BLOCK_M = BLOCK_N = 64, BLOCK_K = 16 and WARP_TILE_SIZE = 32, 
        // smem_A is 64x16 and smem_B is 16x64

        // for mma, our first step is to get the mem from smem_A to registeres using ldmatrix

        uint32_t a_regs[2][4];     // [which piece][which register]

        for(int piece = 0; piece < 2; piece++){

            int start_row = warp_tile_row + piece * 16;
            int row = start_row + lane % 16; 
            int k = lane / 16 * 8;
            ldmatrix_x4(&shared_mem_A[current_stage][row][k], a_regs[piece]);
        
        }

        uint32_t b_regs[2][4];     // [which piece][which register]

        // now loading from smem_b where B's shape is 16 x 64

        for(int piece = 0; piece < 2; piece++){

            int start_col = warp_tile_col + piece * 16;
            int col = start_col + lane / 16 * 8;
            int row = lane % 16;
            ldmatrix_x4_trans(&shared_mem_B[current_stage][row][col], b_regs[piece]);

        }

        // the mma 
        for (int i = 0; i < 2; ++i) {
            for (int j = 0; j < 4; ++j) {
                const int piece = j / 2;
                const int reg = j % 2 * 2;
                mma_16x8x16(acc[i][j], a_regs[i], b_regs[piece][reg], b_regs[piece][reg+1]);
            }
        }

        __syncthreads();
        
    } // phase loop

    // write back from mma to C
    for(int i = 0; i < 2; i++){
        for(int j = 0; j < 4; j++){
            // there are 4 floats for it's 8 pieces. 
            const int r = lane / 4;
            const int c = lane % 4 * 2;
            
            
            for(int f = 0; f < 4; f++){

                // now will add dynamic indexing for each of those 4 floats.

                const size_t row = by * BLOCK_M + warp_tile_row + (i * 16) + r + f / 2 * 8;
                const size_t col = bx * BLOCK_N + warp_tile_col + (j * 8) + c + f % 2;

                if(row < M && col < N){
                    C[row * N + col] = __float2half(acc[i][j][f]);
                }
            }

        }
    }
        
    __syncthreads(); 


} // kernel


} // namespace



void fp16_mma_pipelined(const half* A, const half* B, half* C, int M, int N, int K, cudaStream_t stream) {

    if(M % MMA_TILE_SIZE != 0 || N % MMA_TILE_SIZE != 0 || K % MMA_TILE_SIZE != 0){
        fprintf(stderr, "fp16_wmma: M, N and K must be multiples of %d (got M=%d N=%d K=%d)\n", MMA_TILE_SIZE, M, N, K);
        exit(EXIT_FAILURE);
    }
    const dim3 block(NUM_THREADS);
    const dim3 grid(ceil_div(N, BLOCK_N), ceil_div(M, BLOCK_M));
    fp16_mma_pipelined_kernel<<<grid, block, 0, stream>>>(M, N, K, A, B, C);
    CUDA_CHECK(cudaGetLastError());
    
}

// output 

// with cp_async_wait<1> this iss what is gonna hide our timeline
// MxNxK              kernel          check    max_err         ms   TFLOP/s   % peak  cuBLAS TF   % cuBLAS
// 64x64x16           04_fp16_mma_pipelined  PASS    1.40e-03     0.0059      0.02      0.0       0.02      115.3
// 1024x1024x1024     04_fp16_mma_pipelined  PASS    1.57e-02     0.0548     39.20     45.2      54.38       72.1
// 1008x784x528       04_fp16_mma_pipelined  PASS    1.42e-02     0.0324     25.77     29.7      39.82       64.7
// 2048x2048x2048     04_fp16_mma_pipelined  PASS    3.11e-02     0.3029     56.71     65.3      70.37       80.6
// 4096x4096x4096     04_fp16_mma_pipelined  PASS    3.19e-02     2.2250     61.77     71.2      76.59       80.7

// with cp_async_wait<0>
// MxNxK              kernel          check    max_err         ms   TFLOP/s   % peak  cuBLAS TF   % cuBLAS
// 64x64x16           04_fp16_mma_pipelined  PASS    1.40e-03     0.0073      0.02      0.0       0.02       93.0
// 1024x1024x1024     04_fp16_mma_pipelined  PASS    1.57e-02     0.0630     34.07     39.2      54.34       62.7
// 1008x784x528       04_fp16_mma_pipelined  PASS    1.42e-02     0.0365     22.86     26.3      40.37       56.6
// 2048x2048x2048     04_fp16_mma_pipelined  PASS    3.11e-02     0.3192     53.83     62.0      70.34       76.5
// 4096x4096x4096     04_fp16_mma_pipelined  PASS    3.19e-02     2.3047     59.63     68.7      76.32       78.1