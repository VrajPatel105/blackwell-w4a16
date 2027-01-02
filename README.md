# blackwell-w4a16

Matrix multiply kernels in CUDA C++ for LLM decode: 4-bit weights, FP16 activations (W4A16). Written without kernel libraries, checked against a reference, and measured against cuBLAS and [Marlin](https://github.com/IST-DASLab/marlin).

## Results on an A100 80GB

Single token (M = 1). Shapes are K x N, taken from the linear layers of Llama-3-8B.

| K x N | kernel 01 (mine) | Marlin | cuBLAS FP16 | kernel 05 (mine) |
|---|---|---|---|---|
| 4096 x 4096 | 22.5 us | 19.5 us | 42.0 us | 58.4 us |
| 4096 x 1024 | 15.4 us | 23.6 us | 19.5 us | 25.6 us |
| 4096 x 14336 | 46.1 us | 30.7 us | 99.3 us | 144.4 us |
| 14336 x 4096 | 48.1 us | 31.7 us | 99.3 us | 177.2 us |

- Kernel 01, a 4-bit GEMV on CUDA cores, is 1.3x to 2.2x faster than cuBLAS. Against Marlin it is faster on the small shape, within 16% on 4096 x 4096, and about 1.5x slower on the two large shapes.
- Kernel 05, the batched tensor core version, is not competitive yet. It is slower than cuBLAS on the A100, and Marlin is 3x to 6x faster at M = 1 on the three larger shapes.

![Speedup over cuBLAS across batch sizes](images/a100_speedup.png)

Marlin and my kernels are timed by different scripts (graph replay from Python, direct launches from C++). Their cuBLAS times agree within a few percent on large shapes and differ by about 2 us on the small one, in Marlin's favor. Marlin is timed on random packed weights and its output is not checked here.

## Kernels

| kernel | what it does |
|---|---|
| 01 | 4-bit GEMV on CUDA cores, M = 1 |
| 02 | FP16 GEMM with WMMA |
| 03 | FP16 GEMM with `ldmatrix` and `mma.sync` |
| 04 | kernel 03 with a two-stage `cp.async` pipeline |
| 05 | W4A16 GEMM on tensor cores, M = 1 to 128, split along K |

I had AI help with kernel 05, including the split-K step.

## RTX 5080 Laptop

Development machine. Marlin does not run on it.

W4A16 at M = 1:

| K x N | kernel 01 | kernel 05 | cuBLAS FP16 |
|---|---|---|---|
| 4096 x 4096 | 23.2 us | 54.8 us | 58.5 us |
| 4096 x 1024 | 13.8 us | 21.9 us | 23.2 us |
| 4096 x 14336 | 53.0 us | 149.0 us | 166.4 us |
| 14336 x 4096 | 54.5 us | 169.4 us | 171.2 us |

FP16 GEMM at 4096 x 4096 x 4096:

| kernel | TFLOP/s | % of cuBLAS |
|---|---|---|
| 02 WMMA | 43.0 | 56% |
| 02 WMMA, padded shared memory | 51.7 | 69% |
| 03 `ldmatrix` + `mma.sync` | 59.9 | 78% |
| 04 `cp.async`, two stages | 61.7 | 81% |

The 02 rows are from an earlier session than 03 and 04.

## What the profiler showed

- Padding the B tile in shared memory cut load bank conflicts from 19.4-way to 5.9-way (kernel 02).
- Overlapping loads with math gains the most when there are few blocks per SM (kernel 04).
- Kernel 05 first used one block per output tile and left the GPU mostly idle. Splitting K across blocks made it up to 4.2x faster on the laptop.
- The split count was tuned on the laptop. Raising the target from 240 to 960 blocks on the A100 takes 14336 x 4096 from 177 us to 126 us. The tables above use 240.

## Correctness

Every kernel is checked before it is timed: W4A16 against a PyTorch reference (atol = rtol = 2e-3), FP16 against cuBLAS in FP32. Kernel 05 passes all 36 cases on both GPUs. Kernel 01 supports M = 1 only.

## Reproduce

Needs the CUDA toolkit, CMake 3.24 or newer, and PyTorch to generate the test data. Marlin must be installed for the Marlin rows.

```bash
RUN_BASELINES=1 bash scripts/run_bench.sh a100 "NVIDIA A100 80GB" 80
```

The last argument is the GPU architecture (`80` for A100, `120` for RTX 5080). Raw numbers are in `results/`.