# blackwell-w4a16

A matrix multiply in CUDA C++ with 4-bit weights and FP16 activations (W4A16), written from scratch for LLM decode.

## Plan

1. 4-bit GEMV for a single token, on CUDA cores (done)
2. FP16 GEMM on tensor cores: WMMA, then mma.sync, then a pipelined version (done)
3. 4-bit weights on tensor cores, for batch sizes 1 to 128 (done)
4. Nsight Compute profiling and a write-up

Every kernel is checked for correctness before it is timed: the 4-bit kernels against a PyTorch reference, the FP16 kernels against cuBLAS in FP32. Speed is compared with cuBLAS FP16. Marlin does not run on the RTX 5080, so that comparison will be done on a rented H100. Runs on an RTX 5080 Laptop.

## Stage 1: 4-bit GEMV (M = 1)

Two kernels. The partial kernel gives each block a 128-row slice of K for 128 columns and writes FP32 partial sums. The reduce kernel adds the slices into C. Each thread loads a 16-byte piece, which is 32 codes of one column.

Weights are INT4 with one FP16 scale per group of 128 rows. Output is checked against the reference with atol = rtol = 2e-3; removing the zero-point from the dequant makes the check fail.

Timings use a ceiling of 765 GB/s (device-to-device copy) and flush L2 before every launch. The baseline is cuBLAS FP16 on the same shape. Graph replay times the same kernels without CPU launch cost.

| K x N | time | % of ceiling | vs cuBLAS | graph replay | % of ceiling |
|---|---|---|---|---|---|
| 4096 x 4096 | 23.5 us | 48.2% | 2.6x | 15.6 us | 72.4% |
| 4096 x 1024 | 13.9 us | 20.5% | 1.7x | 4.9 us | 58.6% |
| 4096 x 14336 | 52.9 us | 75.0% | 3.1x | 50.3 us | 78.7% |
| 14336 x 4096 | 54.8 us | 72.4% | 3.2x | 50.8 us | 78.0% |

The two small shapes are launch-bound: on 4096 x 1024, 9 of the 13.9 us is launch overhead. At 4096 x 4096 the partial kernel takes 14.2 us and the reduce kernel 0.9 us, and the partial kernel runs at about 80% of the ceiling in Nsight Compute. Graph replay times on the two large shapes varied by about 10% between runs on this laptop.

Reproduce: `./build/w4a16 --bench --graph --ceiling 765`

## Stage 2: FP16 GEMM on tensor cores

FP16 inputs and output with FP32 accumulation. Each block computes a 64 x 64 tile of C with four warps, 16 steps of K at a time. The tensor core peak for this setup is 86.8 TFLOP/s, measured with a register-only loop.

4096 x 4096 x 4096:

| kernel | TFLOP/s | % of peak | % of cuBLAS |
|---|---|---|---|
| 02 WMMA | 43.0 | 49.5% | 56.1% |
| 02 WMMA, padded shared memory | 51.7 | 59.5% | 68.5% |
| 03 ldmatrix + mma.sync | 59.9 | 68.9% | 78.4% |
| 04 cp.async, two stages | 61.7 | 71.0% | 81.1% |

The 02 rows were measured in an earlier session than the 03 and 04 rows.

In the first version every row of the B tile was exactly 128 bytes, so all 16 rows of a piece started on the same shared memory bank. Adding 8 unused values per row spreads them out. Nsight Compute shows shared load conflicts dropping from 19.4-way to 5.9-way. The main stall in kernel 02 is then global memory latency.

Kernel 03 loads the fragments with ldmatrix, issues mma.sync directly, and each thread writes its own results to C.

Kernel 04 copies global memory straight into shared memory with cp.async and keeps two buffers for A and B, so the next slice of K is in flight while the current one is being multiplied. With the same instructions but waiting for both slices before computing, it runs at about the speed of kernel 03, so the gain comes from the overlap.

Decode shapes (M x N x K), in TFLOP/s:

| shape | 03 | 04 | speedup | 04 % of cuBLAS |
|---|---|---|---|---|
| 16 x 4096 x 4096 | 3.55 | 5.73 | 1.61x | 61.9% |
| 128 x 4096 x 4096 | 26.29 | 36.26 | 1.38x | 62.6% |
| 16 x 1024 x 4096 | 0.94 | 1.65 | 1.75x | 26.5% |
| 128 x 1024 x 4096 | 7.20 | 12.55 | 1.74x | 37.1% |
| 16 x 14336 x 4096 | 8.67 | 9.61 | 1.11x | 77.0% |
| 128 x 14336 x 4096 | 38.06 | 39.92 | 1.05x | 61.1% |
| 16 x 4096 x 14336 | 3.78 | 6.45 | 1.71x | 64.2% |
| 128 x 4096 x 14336 | 28.83 | 38.85 | 1.35x | 58.3% |

The gain depends on how much other work there is to hide the wait. At 16 x 1024 x 4096 the grid is 16 blocks, one per busy SM, and Nsight Compute shows DRAM throughput at 12.8%. At 128 x 14336 x 4096 the grid is 448 blocks, several per SM, and DRAM throughput is 63.9%. The likely reason for the small gain there is that other blocks on the same SM already fill the wait.

Reproduce: `./build/gemm_fp16 4 --bench` and `./build/gemm_fp16 4 --bench --decode`

## Stage 3: W4A16 on tensor cores

Kernel 05 computes C = A * dequant(W), where A is FP16 [M, K], W is INT4 [K, N] and M is 1 to 128. It takes the shared memory pipeline from kernel 04 and the weight format from kernel 01.

Each block computes a 64 x 64 tile of C, 16 steps of K at a time. A is loaded 16 values of K at a time. W is loaded 32 values of K at a time, as 4-bit codes, so one load covers two steps. The codes are dequantized to FP16 inside the kernel, into a second shared memory buffer, and `mma.sync` reads from there.

### Splitting K

In the first version one block walked all of K for its tile. The output was correct, but on most shapes it ran at 0.2x to 0.65x of cuBLAS. At 16 x 1024 x 4096 (M x N x K) the grid was only 16 blocks, and Nsight Compute showed DRAM throughput at 2.4%. The kernel was waiting on W and had very little of it in flight.

Now several blocks share a tile and each one takes a part of K. They write FP32 partial sums, and a reduce kernel adds them into C. The number of parts is chosen to give about 240 blocks, with at most 16 parts.

M = 1, with K x N for the shape:

| K x N | one block per tile | split K | gain |
|---|---|---|---|
| 4096 x 4096 | 104.1 us | 54.8 us | 1.90x |
| 4096 x 1024 | 91.6 us | 21.9 us | 4.18x |
| 4096 x 14336 | 153.3 us | 149.0 us | 1.03x |
| 14336 x 4096 | 328.9 us | 169.4 us | 1.94x |

4096 x 14336 already had enough blocks, so it barely changed.

### Against cuBLAS FP16

Speed of kernel 05 relative to cuBLAS FP16 on the same shape. Above 1 means kernel 05 is faster.

| M | 4096 x 4096 | 4096 x 1024 | 4096 x 14336 | 14336 x 4096 |
|---|---|---|---|---|
| 1 | 1.06x | 1.06x | 1.12x | 1.01x |
| 2 | 1.05x | 1.42x | 1.01x | 1.07x |
| 4 | 1.04x | 1.42x | 1.00x | 1.07x |
| 8 | 1.03x | 0.96x | 1.00x | 1.08x |
| 16 | 1.06x | 0.96x | 0.97x | 1.08x |
| 17 | 0.84x | 1.13x | 0.97x | 0.84x |
| 32 | 0.81x | 0.81x | 0.92x | 0.97x |
| 64 | 1.19x | 0.85x | 0.83x | 1.02x |
| 128 | 0.68x | 0.84x | 0.69x | 0.63x |

For most batch sizes up to 16 it is about level with cuBLAS, while reading weights that are a quarter of the size. It is clearly slower at M = 128. There the output needs two rows of blocks and each row reads W again. I have not profiled this case yet.

### Kernel 01 is still faster at M = 1

| K x N | kernel 01 | kernel 05 |
|---|---|---|
| 4096 x 4096 | 23.2 us | 54.8 us |
| 4096 x 1024 | 13.8 us | 21.9 us |
| 4096 x 14336 | 53.0 us | 149.0 us |
| 14336 x 4096 | 54.5 us | 169.4 us |

Kernel 01 was run again for this comparison (`results/01_bench.txt`). For a single token, the CUDA core kernel is the better choice on this GPU.

All 36 cases pass the check against the reference. Full results are in `results/05_bench.txt` (before splitting K) and `results/05_bench_split.txt`.

Reproduce: `./build/w4a16 5` and `./build/w4a16 5 --bench --ceiling 765`