#pragma once
// Compile-time tile shape of kernel 01 (4-bit GEMV, M = 1).

#include <utils.cuh>
#include <cstddef>

#ifndef W4A16_K_TILE
#define W4A16_K_TILE 128    // K rows covered by one block
#endif
#ifndef W4A16_N_TILE
#define W4A16_N_TILE 128    // columns covered by one block
#endif
#ifndef W4A16_THREADS
#define W4A16_THREADS 256   // threads per block
#endif

constexpr int K_TILE  = W4A16_K_TILE;
constexpr int N_TILE  = W4A16_N_TILE;
constexpr int THREADS = W4A16_THREADS;

constexpr int CODES_PER_PIECE  = 32; // one 16-byte piece = 32 codes of one column
constexpr int PIECES_PER_TILE  = K_TILE / CODES_PER_PIECE; // pieces of one column inside a block
constexpr int THREADS_PER_COL  = THREADS / N_TILE; // threads sharing one column
constexpr int COARSEN          = PIECES_PER_TILE / THREADS_PER_COL; // pieces handled by one thread
constexpr int REDUCE_COLS      = 32;   // columns one reduce block owns (threadIdx.x range)
constexpr int REDUCE_ROWS      = 8;    // slice workers per column (threadIdx.y range)

static_assert(K_TILE % CODES_PER_PIECE == 0, "K_TILE must be a multiple of 32");
static_assert(THREADS % N_TILE == 0, "THREADS must be a multiple of N_TILE");
static_assert(PIECES_PER_TILE % THREADS_PER_COL == 0, "pieces per column must divide evenly among its threads");

// Scratch for cross-block partial sums: one FP32 value per (K-slice, output element).
// I encoutered this same issue in last attention decode project, which is why this time theres a seperate scratchpad
// outside the timed region, and that hands it to the launcher.
inline size_t w4a16_gemv_workspace_bytes(int M, int K, int N) {
    return size_t(ceil_div(K, K_TILE)) * size_t(M) * size_t(ceil_div(N, N_TILE) * N_TILE) * sizeof(float);
}
