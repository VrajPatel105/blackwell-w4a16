"""Writes every fixture the harness reads.

Layout (K x N is the weight shape, M the number of rows of A):
    fixtures/<K>x<N>/W.bin          packed weights, uint8, K*N/2 bytes   (shared by every M of this shape)
    fixtures/<K>x<N>/scales.bin     fp16 [K/128, N], row major
    fixtures/<K>x<N>_<M>/A.bin          fp16 [M, K], row major
    fixtures/<K>x<N>_<M>/expected.bin   float32 [M, N], row major
    fixtures/<K>x<N>_<M>/meta.txt       key=value lines, written LAST: a case folder with a meta.txt is complete
"""
import sys
from pathlib import Path

import torch

from oracle.pack import pack
from oracle.quantize import quantize
from oracle.reference import reference

GROUP_SIZE = 128
SHAPES = [(4096, 4096), (4096, 1024), (4096, 14336), (14336, 4096)]   # (K, N): Llama-3-8B linear layers
MS = [1, 2, 4, 8, 16, 32, 64, 128, 17]                                # 17 is the odd M for correctness
W_STD = 0.02                                                          # roughly the size of real LLM weights
OUT = Path("fixtures")


def write_bin(path, tensor):
    tensor.contiguous().numpy().tofile(path)


def shape_done(K, N):
    return (OUT / f"{K}x{N}" / "W.bin").exists() and all(
        (OUT / f"{K}x{N}_{M}" / "meta.txt").exists() for M in MS)


def make_shape(K, N):
    if shape_done(K, N):
        print(f"{K}x{N}: already complete, skipping", flush=True)
        return

    shape_dir = OUT / f"{K}x{N}"
    shape_dir.mkdir(parents=True, exist_ok=True)

    g = torch.Generator().manual_seed(K * 1_000_003 + N)
    W = (W_STD * torch.randn(K, N, generator=g)).half()

    print(f"{K}x{N}: quantizing ...", flush=True)
    codes, scales = quantize(W, GROUP_SIZE)
    print(f"{K}x{N}: packing ...", flush=True)
    packed = pack(codes)

    assert packed.dtype == torch.uint8 and packed.numel() == K * N // 2, "pack output has the wrong size"
    assert scales.dtype == torch.float16 and tuple(scales.shape) == (K // GROUP_SIZE, N), "scales have the wrong shape"
    write_bin(shape_dir / "W.bin", packed)
    write_bin(shape_dir / "scales.bin", scales)

    for M in MS:
        case_dir = OUT / f"{K}x{N}_{M}"
        case_dir.mkdir(parents=True, exist_ok=True)

        gc = torch.Generator().manual_seed(K * 1_000_003 + N * 1_009 + M)
        A = torch.randn(M, K, generator=gc).half()
        expected = reference(A, codes, scales, GROUP_SIZE)

        write_bin(case_dir / "A.bin", A)
        write_bin(case_dir / "expected.bin", expected)
        (case_dir / "meta.txt").write_text(
            f"K={K}\nN={N}\nM={M}\ngroup_size={GROUP_SIZE}\nweights={K}x{N}\n")   # last: marks the case complete
        print(f"{K}x{N}_{M}: done", flush=True)


if __name__ == "__main__":
    shapes = SHAPES
    if len(sys.argv) > 1:
        shapes = [tuple(int(v) for v in a.split("x")) for a in sys.argv[1:]]
    for K, N in shapes:
        make_shape(K, N)
    print("fixtures complete")