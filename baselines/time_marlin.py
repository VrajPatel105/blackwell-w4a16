"""Baselines for the W4A16 project: cuBLAS FP16 (torch.matmul) and Marlin.
"""
import os
import statistics
import sys

import torch

SHAPES = [(4096, 4096), (4096, 1024), (4096, 14336), (14336, 4096)]   # (K, N)
MS = [1, 2, 4, 8, 16, 32, 64, 128]
GROUP = 128
WARMUP, ITERS = 20, 200

dev = torch.device("cuda:0")


def log(*a):
    print(*a, file=sys.stderr, flush=True)


props = torch.cuda.get_device_properties(0)
l2 = getattr(props, "L2_cache_size", 0)
flush_bytes = max(2 * l2, 64 * 2**20)
flush = torch.empty(flush_bytes, dtype=torch.uint8, device=dev)
log(f"gpu: {props.name}   L2 flush buffer: {flush_bytes / 2**20:.0f} MiB (L2 reported: {l2 / 2**20:.0f} MiB)")

start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)


def median_ms(launch):
    times = []
    for i in range(WARMUP + ITERS):
        flush.zero_()
        start.record()
        launch()
        end.record()
        torch.cuda.synchronize()
        if i >= WARMUP:
            times.append(start.elapsed_time(end))
    return statistics.median(times)


def time_call(fn, label):
    # warm up on a side stream, then capture one call into a graph
    try:
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(3):
                fn()
        torch.cuda.current_stream().wait_stream(side)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            fn()
        return median_ms(graph.replay)
    except Exception as e:  # capture can fail for kernels that do things graphs forbid
        log(f"  {label}: graph capture failed ({e}), timing the plain call (includes Python launch overhead)")
        torch.cuda.synchronize()
        return median_ms(fn)


marlin = None
if os.environ.get("SKIP_MARLIN"):
    log("SKIP_MARLIN is set; only cuBLAS FP16 rows will be written")
else:
    try:
        import marlin
    except Exception as e:
        marlin = None
        log(f"marlin not importable ({e}); only cuBLAS FP16 rows will be written")

print("name,case,K,N,M,ms,gb_per_s")

for K, N in SHAPES:
    W16 = torch.randn((K, N), dtype=torch.half, device=dev)
    if marlin is not None:
        # random bits are fine for timing; shape matches Marlin's packed buffer (see Layer.__init__)
        B = torch.randint(-2**31, 2**31, (K // 16, N * 16 // 8), dtype=torch.int32, device=dev)
        S = torch.ones((K // GROUP, N), dtype=torch.half, device=dev)
        workspace = torch.zeros(N // 128 * 16, dtype=torch.int32, device=dev)

    for M in MS:
        case = f"{K}x{N}_{M}"
        A = torch.randn((M, K), dtype=torch.half, device=dev)
        C = torch.zeros((M, N), dtype=torch.half, device=dev)
        act_bytes = 2 * M * K + 2 * M * N

        ms = time_call(lambda: torch.matmul(A, W16, out=C), "cublas")
        gb = (2 * K * N + act_bytes) / (ms / 1e3) / 1e9
        print(f"cublas_fp16,{case},{K},{N},{M},{ms:.6f},{gb:.1f}", flush=True)
        log(f"{case}: cublas_fp16 {ms:.4f} ms")

        if marlin is not None:
            try:
                ms = time_call(lambda: marlin.mul(A, B, C, S, workspace, -1, -1, -1), "marlin")
            except Exception as e:
                log(f"{case}: marlin failed ({e}), skipping marlin rows from here on")
                marlin = None
                continue
            gb = (K * N // 2 + 2 * (K // GROUP) * N + act_bytes) / (ms / 1e3) / 1e9
            print(f"marlin,{case},{K},{N},{M},{ms:.6f},{gb:.1f}", flush=True)
            log(f"{case}: marlin {ms:.4f} ms")

    del W16
    torch.cuda.empty_cache()