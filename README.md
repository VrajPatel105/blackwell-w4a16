# blackwell-w4a16

A matrix multiply in CUDA C++ with 4-bit weights and FP16 activations (W4A16), written from scratch for LLM decode.

## My main plan

1. 4-bit GEMV for a single token, on CUDA cores
2. FP16 GEMM on tensor cores: WMMA, then mma.sync, then a pipelined version
3. 4-bit weights on tensor cores, for batch sizes 1 to 128
4. Nsight Compute profiling and a write-up

Each kernel is checked against a PyTorch reference before it is timed, then compared with cuBLAS FP16 and Marlin. Runs on an RTX 5080 Laptop.
