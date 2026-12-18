# i had claude write the test files

"""Plain-PyTorch check of oracle.quantize. Run from the repo root:  python -m oracle.test_quantize"""
import torch

from oracle.quantize import quantize

GS = 128


def expand(scales):
    # [K/GS, N] -> [K, N]: every scale repeated over the GS rows of its group
    return scales.float().repeat_interleave(GS, dim=0)


def check(W, name):
    codes, scales = quantize(W, GS)

    assert codes.shape == W.shape, f"{name}: codes shape {tuple(codes.shape)}"
    assert scales.shape == (W.shape[0] // GS, W.shape[1]), f"{name}: scales shape {tuple(scales.shape)}"
    assert scales.dtype == torch.float16, f"{name}: scales must be fp16"
    assert codes.min() >= 0 and codes.max() <= 15, f"{name}: a code is outside 0..15"

    s = expand(scales)                       # the fp16 scales the kernel will see
    W_hat = (codes.float() - 8) * s          # dequantize exactly like the contract
    err = (W_hat - W.float()).abs()

    # A normally rounded weight is off by at most half a step (plus a hair for the fp16 scale).
    # Code 15 can be a clamped +8, which is off by up to about one full step.
    bound = torch.where(codes == 15, 1.02 * s, 0.51 * s)
    bad = err > bound
    assert not bad.any(), f"{name}: {int(bad.sum())} weights outside the bound, worst err/scale = {(err / s).max():.3f}"
    print(f"{name}: ok   worst err/scale = {(err / s).max():.3f}")


if __name__ == "__main__":
    torch.manual_seed(0)
    K, N = 256, 4                            # two groups per column

    check(torch.randn(K, N).half(), "random")

    Z = torch.randn(K, N).half()
    Z[:, 0] = 0
    check(Z, "zero column")

    P = (0.1 * torch.randn(K, N)).half()
    P[5, 1] = 3.0
    check(P, "one big positive weight")

    Ng = (0.1 * torch.randn(K, N)).half()
    Ng[200, 1] = -3.0
    check(Ng, "one big negative weight")

    print("all quantize checks passed")