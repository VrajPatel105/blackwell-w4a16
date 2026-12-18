"""Reference C for the W4A16 contract: C = A . dequant(W), computed the plain way."""
import torch


def dequantize(codes, scales, group_size=128):
    """codes [K, N] (0..15), scales [K/group_size, N] fp16 -> float32 weights [K, N].
    Uses the fp16 scales, the same ones the kernel will see."""
    s = scales.float().repeat_interleave(group_size, dim=0)   # one scale per row of its group
    return (codes.float() - 8) * s


def reference(A, codes, scales, group_size=128):
    """A [M, K] fp16 -> expected C [M, N] float32.
    Every weight is dequantized, then multiplied with everything in float32 (no group-sum shortcut).
    The result stays float32: the kernel rounds to fp16 on its own, and the harness tolerance covers that."""
    assert A.dtype == torch.float16 and A.shape[1] == codes.shape[0], "A must be fp16 [M, K]"
    W_hat = dequantize(codes, scales, group_size)             # float32 [K, N]
    return A.float() @ W_hat                                  # float32 [M, N], on the CPU