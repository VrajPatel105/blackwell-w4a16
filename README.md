# blackwell-w4a16

A matrix multiply in CUDA C++ with 4-bit weights and FP16 activations (W4A16), written from scratch for LLM decode.

## Plan

1. 4-bit GEMV for a single token, on CUDA cores (done)
2. FP16 GEMM on tensor cores: WMMA (done), then mma.sync, then a pipelined version
3. 4-bit weights on tensor cores, for batch sizes 1 to 128
4. Nsight Compute profiling and a write-up

Every kernel is checked for correctness before it is timed: the 4-bit kernels against a PyTorch reference, the FP16 kernels against cuBLAS in FP32. Speed is compared with cuBLAS FP16. Marlin does not run on the RTX 5080, so that comparison is done on a rented H100. Runs on an RTX 5080 Laptop.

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

In the first version every row of the B tile was exactly 128 bytes, so all 16 rows of a piece started on the same shared memory bank. Adding 8 unused values per row spreads them out. Nsight Compute shows shared load conflicts dropping from 19.4-way to 5.9-way. The main stall is now global memory latency.

Reproduce: `./build/gemm_fp16 2 --bench`