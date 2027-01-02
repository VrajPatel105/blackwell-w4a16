/*
C[M, N] = A[M, K] . dequant(W[K, N])   on tensor cores
*/

#include "kernels.cuh"
#include "utils.cuh"
#include "w4a16_config.cuh"
#include <cuda_fp16.h>

namespace{

constexpr int BLOCK_M = 64;
constexpr int BLOCK_N = 64;
constexpr int BLOCK_K = 16;
constexpr int NUM_THREADS_PER_WARP = 32;
constexpr int WARP_TILE_SIZE = 32; // will need this to be a multiple of 16 for tensor cores to work.
constexpr int NUM_THREADS = ( (BLOCK_M / WARP_TILE_SIZE) * (BLOCK_N / WARP_TILE_SIZE) ) * NUM_THREADS_PER_WARP; // ((64/32) * (64/32)) * 32 = (2+2) * 32 = 4 * 32 = 128 threads.
constexpr int THREAD_PER_ROW_W = BLOCK_N;   // 64 cols / 1 col per copy
constexpr int MMA_TILE_SIZE = 16;

// this below vars are on tile level

constexpr int NUM_ELE_PER_FLOAT4 = 8;
constexpr int THREAD_PER_ROW_A = BLOCK_K / NUM_ELE_PER_FLOAT4; // this means how many threads do we have per row .. A shared tile is 64 x 16 and we are using float4, so one thread will read 16 bytes of fp16 which is 8 nums. and since it's 16 BLOCK_K, we will need 2 tthread per row 

constexpr int A_VEC_PASSES = (BLOCK_M * THREAD_PER_ROW_A) / NUM_THREADS;


constexpr int WARPS_PER_ROW = BLOCK_N / WARP_TILE_SIZE;
constexpr int SMEM_A_STRIDE = BLOCK_K + 8; // unused halves for smem A to avoid bank conflict for smemA too. 
constexpr int SMEM_W_STRIDE = BLOCK_N + 8;   // 8 unused halves per row, so rows start on different banks 

// for pipeline
constexpr int NUM_STAGES = 2;

static_assert((BLOCK_M * THREAD_PER_ROW_A) % NUM_THREADS == 0, "A tile must split evenly across threads");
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

__device__ inline void load_slice_A(
    size_t M, size_t N, size_t K,
    const half* __restrict__ A,
    int slice,
    half (*smem_A)[SMEM_A_STRIDE]) // one A tile (one stage)
{
    const int tx = threadIdx.x;
    const int by = blockIdx.y;

    for(int pass = 0; pass < A_VEC_PASSES; pass++){
    
    const int A_view_ty = pass * (NUM_THREADS / THREAD_PER_ROW_A) +  (tx / THREAD_PER_ROW_A);
    const int A_view_tx = tx % THREAD_PER_ROW_A;

    size_t A_global_row = by * BLOCK_M + A_view_ty;
    size_t A_global_col = slice * BLOCK_K + A_view_tx * NUM_ELE_PER_FLOAT4;

    uint32_t src_bytes = (A_global_row < M && A_global_col < K) ? 16 : 0; 

    cp_async_16(&smem_A[A_view_ty][A_view_tx * NUM_ELE_PER_FLOAT4], &A[A_global_row * K + A_global_col], src_bytes);

} // A pass loop
    
}

__device__ inline void load_slice_W(
    const uint8_t* __restrict__ W,
    size_t N, size_t K,
    int slice,
    uint32_t (*smem_W_codes)[4]
)
{

    const int tx = threadIdx.x;
    const int bx = blockIdx.x;

    if (tx < THREAD_PER_ROW_W) {
        const size_t W_global_row = slice;
        const size_t W_global_col = bx * BLOCK_N + tx;

        const size_t offset = 16 * (W_global_row * N + W_global_col);
        const uint32_t src_bytes = (W_global_row * 32 < K && W_global_col < N) ? 16 : 0;

        cp_async_16(&smem_W_codes[tx][0], W + offset, src_bytes);
    }

}

__global__ void w4a16_mma_kernel(const uint8_t* W, const half* A, float* partial, const half* scale, int M, int N, int K, int phases_per_split){
    
    const int bx = blockIdx.x;
    const int by = blockIdx.y;
    const int split = blockIdx.z;     // which chunk of K this block owns
    const int tx = threadIdx.x;

    const int total_phases = ceil_div(K, BLOCK_K);
    const int ph_start = split * phases_per_split;   // always even
    const int ph_end = min(ph_start + phases_per_split, total_phases);
    int warp_id = tx / NUM_THREADS_PER_WARP;
    int warp_tile_col = WARP_TILE_SIZE * (warp_id % WARPS_PER_ROW);
    int warp_tile_row = WARP_TILE_SIZE * (warp_id / WARPS_PER_ROW);
    const int lane = tx % 32;  // for mma

    // add a new stage dim as well. 
    __shared__ __align__(16) half shared_mem_A[NUM_STAGES][BLOCK_M][SMEM_A_STRIDE]; // 64x16
    __shared__ __align__(16) half shared_mem_W[NUM_STAGES][BLOCK_K][SMEM_W_STRIDE]; // 16x64 dequanted vals live in this 
    __shared__ __align__(16) uint32_t shared_mem_W_codes[NUM_STAGES][BLOCK_N][4]; // [stage][col][word].. buffer for keeping the int4 vals and converting these vals to half later.

    float acc[2][4][4] = {}; // for mma registers

    // prologue: first A slice and first W load of this chunk
    load_slice_A(M, N, K, A, ph_start, shared_mem_A[0]);
    load_slice_W(W, N, K, ph_start / 2, shared_mem_W_codes[0]);
    cp_async_commit();

    // ph is the global phase (used for addresses), step counts from 0 (used for stages)
    for(int ph = ph_start; ph < ph_end; ph++){

        const int step = ph - ph_start;
        const int current_stage = step % 2;
        const int fill_stage = 1 - current_stage;

        load_slice_A(M, N, K, A, ph + 1, shared_mem_A[fill_stage]);
        // W is loaded 32 k at a time, so only on even phases
        if (step % 2 == 0) {
            const int w_fill_stage = 1 - (step / 2) % 2;
            load_slice_W(W, N, K, ph / 2 + 1, shared_mem_W_codes[w_fill_stage]);
        }

        cp_async_commit();

        cp_async_wait<1>();

        __syncthreads();

        // dequant part

        const int stage = (step / 2) % 2;
        const int row = tx / 64;
        const int col = tx % 64;
        const int word_idx = (ph % 2) * 2 + row;

        const uint32_t word = shared_mem_W_codes[stage][col][word_idx];
        // for the scales
        const int g = (ph * BLOCK_K) / 128; // which 128-k group
        const int n = bx * BLOCK_N + col; // column in the whole W
        const float s = __half2float(scale[g * N + n]);
        
        #pragma unroll
        for (int p = 0; p < 4; p++) {

            uint32_t m = (word >> (4 * p)) & 0x000F000F;
            int lo = int(m & 0xFFFF) - 8; // slot p
            int hi = int(m >> 16) - 8; // slot p + 4

            const int k_lo = row * 8 + p * 2;
            const int k_hi = k_lo + 1;

            shared_mem_W[current_stage][k_lo][col] = __float2half(lo * s);
            shared_mem_W[current_stage][k_hi][col] = __float2half(hi * s);

        }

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
        // will have the dequant step here. 

        for(int piece = 0; piece < 2; piece++){

            int start_col = warp_tile_col + piece * 16;
            int col = start_col + lane / 16 * 8;
            int row = lane % 16;
            ldmatrix_x4_trans(&shared_mem_W[current_stage][row][col], b_regs[piece]);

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

    cp_async_wait<0>();   // nothing left in flight when the block exits

    // write this chunk's FP32 partial sums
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
                    partial[(size_t(split) * M + row) * N + col] = acc[i][j][f];
                }
            }

        }
    }
        
    __syncthreads(); 


} // kernel

// add the partial sums of all chunks: one thread per element of C
__global__ void w4a16_mma_reduce_kernel(const float* __restrict__ partial, half* __restrict__ C, int M, int N, int splits){
    const size_t total = size_t(M) * N;
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    float sum = 0.0f;
    for (int s = 0; s < splits; s++) sum += partial[s * total + idx];
    C[idx] = __float2half(sum);
}


} // namespace


void w4a16_mma(const uint8_t* W, const half* A, half* C, const half* scale, float* workspace, int M, int N, int K, cudaStream_t stream){

    const int phases = w4a16_mma_phases_per_split(M, N, K);
    const int splits = w4a16_mma_splits(M, N, K);

    const dim3 block(NUM_THREADS);
    const dim3 grid(ceil_div(N, BLOCK_N), ceil_div(M, BLOCK_M), splits);

    w4a16_mma_kernel<<<grid, block, 0, stream>>>(W, A, workspace, scale, M, N, K, phases);
    CUDA_CHECK(cudaGetLastError());

    constexpr int REDUCE_THREADS = 256;
    const int reduce_blocks = int((size_t(M) * N + REDUCE_THREADS - 1) / REDUCE_THREADS);
    w4a16_mma_reduce_kernel<<<reduce_blocks, REDUCE_THREADS, 0, stream>>>(workspace, C, M, N, splits);
    CUDA_CHECK(cudaGetLastError());
}